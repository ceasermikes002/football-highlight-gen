use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use chrono::Local;
use serde_json::Value;

use crate::db::Database;
use crate::models::WorkerLogEvent;

pub const DEFAULT_GEMINI_MODEL: &str = "gemini-3.8-flash";
pub const FALLBACK_GEMINI_MODEL: &str = "gemini-3.6-flash";

/// Resolved filesystem paths for the local Python ML worker and app data workspace.
#[derive(Debug, Clone)]
pub struct WorkerPaths {
    pub workspace_root: PathBuf,
    pub python_bin: PathBuf,
    pub worker_script: PathBuf,
    pub yolo_weights: PathBuf,
    pub data_dir: PathBuf,
}

impl WorkerPaths {
    /// Discover the ML worker relative to the current repo (dev) or configured env override.
    pub fn discover(data_dir: PathBuf) -> Self {
        let workspace_root = std::env::var("TOUCHLINE_WORKSPACE_ROOT")
            .map(PathBuf::from)
            .ok()
            .filter(|p| p.join("ml/worker.py").exists())
            .or_else(|| {
                let cwd = std::env::current_dir().ok()?;
                if cwd.join("ml/worker.py").exists() {
                    Some(cwd)
                } else if cwd.parent().map(|p| p.join("ml/worker.py").exists()).unwrap_or(false) {
                    cwd.parent().map(Path::to_path_buf)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| {
                // Fall back to compile-time manifest parent during `cargo tauri dev`.
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."))
            });

        let python_bin = workspace_root.join("ml/.venv/bin/python");
        let worker_script = workspace_root.join("ml/worker.py");
        let yolo_weights = workspace_root.join("outputs/bench/models/yolo11s.pt");

        Self {
            workspace_root,
            python_bin,
            worker_script,
            yolo_weights,
            data_dir,
        }
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.data_dir.join("logs")
    }

    pub fn session_log_path(&self) -> PathBuf {
        self.logs_dir().join("session.log")
    }

    pub fn is_worker_ready(&self) -> bool {
        self.python_bin.exists() && self.worker_script.exists()
    }

    pub fn is_yolo_ready(&self) -> bool {
        self.yolo_weights.exists()
    }

    /// Resolve Gemini API key in priority order: app DB -> env var -> local `ml/.env`.
    pub fn resolve_gemini_api_key(&self, db: &Database) -> Option<String> {
        if let Ok(Some(val)) = db.get_kv("gemini_api_key") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        if let Ok(val) = std::env::var("GEMINI_API_KEY") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        let dotenv_path = self.workspace_root.join("ml/.env");
        if let Ok(content) = std::fs::read_to_string(dotenv_path) {
            for line in content.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = trimmed.split_once('=') {
                    if k.trim() == "GEMINI_API_KEY" {
                        let cleaned = v.trim().trim_matches('"').trim_matches('\'');
                        if !cleaned.is_empty() {
                            return Some(cleaned.to_string());
                        }
                    }
                }
            }
        }
        None
    }
}

/// Thread-safe append-only file logger writing both a per-job `.log` file and `logs/session.log`.
#[derive(Clone)]
pub struct JobLogSink {
    run_file: PathBuf,
    session_file: PathBuf,
    lock: Arc<Mutex<()>>,
}

impl JobLogSink {
    pub fn create(paths: &WorkerPaths, stage: &str) -> Self {
        let dir = paths.logs_dir();
        let _ = fs::create_dir_all(&dir);
        let stamp = Local::now().format("%Y%m%d_%H%M%S");
        let safe_stage: String = stage
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let run_file = dir.join(format!("{stamp}_{safe_stage}.log"));
        let session_file = paths.session_log_path();
        Self {
            run_file,
            session_file,
            lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn write_line(&self, stage: &str, level: &str, message: &str) -> WorkerLogEvent {
        let timestamp = Local::now().format("%H:%M:%S").to_string();
        let formatted = format!("[{timestamp}] [{stage}] [{level}] {message}\n");
        if let Ok(_guard) = self.lock.lock() {
            // Mirror every diagnostic line live to the terminal stderr so running
            // `./backend/target/debug/touchline` streams full scan/Re-ID/tagging logs.
            eprint!("{formatted}");
            let _ = std::io::stderr().flush();
            for target in [&self.run_file, &self.session_file] {
                if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(target) {
                    let _ = fh.write_all(formatted.as_bytes());
                }
            }
        }
        WorkerLogEvent {
            timestamp,
            stage: stage.to_string(),
            level: level.to_string(),
            message: message.to_string(),
        }
    }

    pub fn run_file_path(&self) -> &Path {
        &self.run_file
    }
}

/// Read the last `max_lines` lines from `logs/session.log` for the in-app Debug Log viewer.
pub fn read_recent_session_logs(paths: &WorkerPaths, max_lines: usize) -> Vec<String> {
    let path = paths.session_log_path();
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let lines: Vec<String> = content.lines().map(ToString::to_string).collect();
    if lines.len() <= max_lines {
        lines
    } else {
        lines[lines.len() - max_lines..].to_vec()
    }
}

/// Tracks at most one active long-running ML worker child so the UI can stop it cleanly.
#[derive(Default)]
pub struct ActiveChild {
    pid: Mutex<Option<u32>>,
}

impl ActiveChild {
    pub fn set(&self, pid: u32) -> Result<(), String> {
        let mut guard = self.pid.lock().map_err(|e| format!("child lock: {e}"))?;
        if guard.is_some() {
            return Err("Another analysis task is already running. Stop it before starting a new one.".into());
        }
        *guard = Some(pid);
        Ok(())
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.pid.lock() {
            *guard = None;
        }
    }

    pub fn cancel(&self) -> Result<bool, String> {
        let pid_opt = {
            let mut guard = self.pid.lock().map_err(|e| format!("child lock: {e}"))?;
            guard.take()
        };
        if let Some(pid) = pid_opt {
            // Send SIGTERM via POSIX kill so Python cleans up cleanly on macOS.
            let _ = Command::new("kill").arg("-TERM").arg(pid.to_string()).status();
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// Run a short synchronous worker subcommand (`inspect` or `detect-frame`) and return its final JSON object.
pub fn run_worker_sync(paths: &WorkerPaths, args: &[String]) -> Result<Value, String> {
    if !paths.is_worker_ready() {
        return Err(format!(
            "Local ML worker not found at {}. Run uv sync in ml/ first.",
            paths.python_bin.display()
        ));
    }

    let stage = args.first().map(String::as_str).unwrap_or("sync");
    let sink = JobLogSink::create(paths, stage);
    sink.write_line(stage, "info", &format!("Command: worker.py {}", args.join(" ")));

    let output = Command::new(&paths.python_bin)
        .arg(&paths.worker_script)
        .args(args)
        .current_dir(&paths.workspace_root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("spawn worker failed: {e}"))?;

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    for line in stderr_str.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.contains("xFormers is not available") {
            sink.write_line(stage, "stderr", trimmed);
        }
    }

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let mut last_event: Option<Value> = None;
    for line in stdout_str.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if val.get("type").and_then(Value::as_str) == Some("error") {
                let msg = val
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("Worker returned an error");
                sink.write_line(stage, "error", msg);
                return Err(msg.to_string());
            }
            last_event = Some(val);
        }
    }

    if !output.status.success() {
        let err_msg = format!(
            "ML worker failed (exit {:?}): {}",
            output.status.code(),
            stderr_str.lines().last().unwrap_or("unknown error")
        );
        sink.write_line(stage, "error", &err_msg);
        return Err(err_msg);
    }

    let res = last_event.ok_or_else(|| "ML worker exited without producing a JSON result.".to_string())?;
    sink.write_line(stage, "info", &format!("Completed {stage} (log: {})", sink.run_file_path().display()));
    Ok(res)
}

/// Spawn a streaming worker subcommand, persisting all stderr & structured logs and streaming events.
pub fn run_worker_streaming<F, L>(
    paths: &WorkerPaths,
    active_child: &Arc<ActiveChild>,
    args: &[String],
    extra_env: &[(&str, String)],
    mut on_event: F,
    on_log: L,
) -> Result<Option<Value>, String>
where
    F: FnMut(&Value),
    L: Fn(WorkerLogEvent) + Send + Sync + 'static,
{
    if !paths.is_worker_ready() {
        return Err(format!(
            "Local ML worker not found at {}.",
            paths.python_bin.display()
        ));
    }

    let stage = args.first().map(String::as_str).unwrap_or("worker").to_string();
    let sink = JobLogSink::create(paths, &stage);
    let on_log = Arc::new(on_log);

    let start_ev = sink.write_line(
        &stage,
        "info",
        &format!(
            "Launching worker.py {} (log file: {})",
            args.join(" "),
            sink.run_file_path().display()
        ),
    );
    on_log(start_ev);

    let mut cmd = Command::new(&paths.python_bin);
    cmd.arg(&paths.worker_script)
        .args(args)
        .current_dir(&paths.workspace_root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    for (k, v) in extra_env {
        cmd.env(k, v);
    }

    let mut child: Child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch ML worker: {e}"))?;

    if let Err(err) = active_child.set(child.id()) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "worker stdout unavailable".to_string())?;
    let stderr = child.stderr.take();

    // Stream and persist every stderr diagnostic line so nothing is ever lost.
    let stderr_sink = sink.clone();
    let stderr_stage = stage.clone();
    let stderr_cb = Arc::clone(&on_log);
    let stderr_handle = std::thread::spawn(move || {
        let mut tail = String::new();
        if let Some(err_stream) = stderr {
            for line in BufReader::new(err_stream).lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.contains("xFormers is not available") || trimmed.starts_with("warnings.warn(") {
                    continue;
                }
                // Avoid double-emitting lines that worker.py already sent as structured NDJSON `log` events.
                let already_structured = trimmed.starts_with(&format!("[{stderr_stage}]["));
                if !already_structured {
                    let level = if trimmed.contains("Traceback") || trimmed.contains("Error") {
                        "error"
                    } else if trimmed.contains("Dropped") || trimmed.contains("WARN") {
                        "warn"
                    } else {
                        "detail"
                    };
                    let ev = stderr_sink.write_line(&stderr_stage, level, trimmed);
                    stderr_cb(ev);
                }
                tail = trimmed.to_string();
            }
        }
        tail
    });

    let mut final_done: Option<Value> = None;
    let mut worker_error: Option<String> = None;

    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            match val.get("type").and_then(Value::as_str) {
                Some("log") => {
                    let lvl = val.get("level").and_then(Value::as_str).unwrap_or("info");
                    let msg = val.get("message").and_then(Value::as_str).unwrap_or("");
                    let ev = sink.write_line(&stage, lvl, msg);
                    on_log(ev);
                }
                Some("done") => {
                    final_done = Some(val.clone());
                    let ev = sink.write_line(&stage, "info", "Worker reported done.");
                    on_log(ev);
                }
                Some("error") => {
                    let msg = val
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("ML worker error")
                        .to_string();
                    let ev = sink.write_line(&stage, "error", &msg);
                    on_log(ev);
                    worker_error = Some(msg);
                }
                _ => {}
            }
            on_event(&val);
        }
    }

    let status = child.wait().map_err(|e| format!("wait worker: {e}"))?;
    active_child.clear();
    let stderr_tail = stderr_handle.join().unwrap_or_default();

    let exit_ev = sink.write_line(
        &stage,
        if status.success() { "info" } else { "error" },
        &format!("Process exited with status {:?} (full log: {})", status.code(), sink.run_file_path().display()),
    );
    on_log(exit_ev);

    if let Some(msg) = worker_error {
        return Err(msg);
    }
    if !status.success() {
        return Err(if stderr_tail.is_empty() {
            "Analysis stopped before completion.".to_string()
        } else {
            stderr_tail
        });
    }

    Ok(final_done)
}
