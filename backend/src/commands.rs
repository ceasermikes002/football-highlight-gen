use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, State};
use uuid::Uuid;

use crate::db::Database;
use crate::models::{
    AddEnrollClickInput, AppSettings, DetectedBox, EnrollClick, FrameDetections, HighlightWindow,
    JobProgressEvent, MatchRecord, PlayerProfile, WindowClassifiedEvent,
};
use crate::worker::{
    read_recent_session_logs, run_worker_streaming, run_worker_sync, ActiveChild, WorkerPaths,
    DEFAULT_GEMINI_MODEL, FALLBACK_GEMINI_MODEL,
};

pub struct AppState {
    pub db: Arc<Database>,
    pub paths: WorkerPaths,
    pub active_child: Arc<ActiveChild>,
}

fn build_settings(state: &AppState) -> AppSettings {
    AppSettings {
        gemini_api_key_configured: state.paths.resolve_gemini_api_key(&state.db).is_some(),
        gemini_model: DEFAULT_GEMINI_MODEL.to_string(),
        fallback_model: FALLBACK_GEMINI_MODEL.to_string(),
        ml_python_path: state.paths.python_bin.display().to_string(),
        ml_worker_ready: state.paths.is_worker_ready(),
        yolo_weights_ready: state.paths.is_yolo_ready(),
        logs_dir: state.paths.logs_dir().display().to_string(),
    }
}

#[tauri::command]
pub fn get_recent_logs(state: State<'_, AppState>, max_lines: Option<usize>) -> Result<Vec<String>, String> {
    Ok(read_recent_session_logs(&state.paths, max_lines.unwrap_or(400)))
}

#[tauri::command]
pub fn clear_logs(state: State<'_, AppState>) -> Result<(), String> {
    let path = state.paths.session_log_path();
    if path.exists() {
        std::fs::write(&path, "").map_err(|e| format!("clear session log: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
pub fn open_logs_folder(
    state: State<'_, AppState>,
    match_id: Option<String>,
    player_id: Option<String>,
) -> Result<String, String> {
    let target = match (match_id, player_id) {
        (Some(mid), Some(pid)) => {
            let p_dir = state
                .paths
                .data_dir
                .join("matches")
                .join(mid)
                .join("players")
                .join(pid);
            if p_dir.exists() {
                p_dir
            } else {
                state.paths.logs_dir()
            }
        }
        _ => state.paths.logs_dir(),
    };
    std::fs::create_dir_all(&target).map_err(|e| format!("create logs dir: {e}"))?;
    std::process::Command::new("open")
        .arg(&target)
        .spawn()
        .map_err(|e| format!("open Finder failed: {e}"))?;
    Ok(target.display().to_string())
}

#[tauri::command]
pub fn get_app_settings(state: State<'_, AppState>) -> Result<AppSettings, String> {
    Ok(build_settings(&state))
}

#[tauri::command]
pub fn save_gemini_api_key(state: State<'_, AppState>, api_key: String) -> Result<AppSettings, String> {
    let trimmed = api_key.trim();
    if trimmed.is_empty() {
        return Err("API key cannot be empty.".into());
    }
    state.db.set_kv("gemini_api_key", trimmed)?;
    Ok(build_settings(&state))
}

#[tauri::command]
pub fn list_matches(state: State<'_, AppState>) -> Result<Vec<MatchRecord>, String> {
    state.db.list_matches()
}

#[tauri::command]
pub fn import_match(
    state: State<'_, AppState>,
    video_path: String,
    title: Option<String>,
) -> Result<MatchRecord, String> {
    let path = PathBuf::from(&video_path);
    if !path.exists() {
        return Err(format!("Video file does not exist: {video_path}"));
    }

    let info = run_worker_sync(
        &state.paths,
        &["inspect".into(), "--video".into(), video_path.clone()],
    )?;

    let duration_sec = info.get("duration_sec").and_then(Value::as_f64).unwrap_or(0.0);
    let width = info.get("width").and_then(Value::as_i64).unwrap_or(1920) as i32;
    let height = info.get("height").and_then(Value::as_i64).unwrap_or(1080) as i32;
    let fps = info.get("fps").and_then(Value::as_f64).unwrap_or(30.0);

    let resolved_title = title
        .filter(|t| !t.trim().is_empty())
        .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(ToString::to_string))
        .unwrap_or_else(|| "Untitled match".to_string());

    state
        .db
        .insert_match(&resolved_title, &video_path, duration_sec, width, height, fps)
}

#[tauri::command]
pub fn delete_match(state: State<'_, AppState>, match_id: String) -> Result<(), String> {
    state.db.delete_match(&match_id)
}

#[tauri::command]
pub fn list_players(state: State<'_, AppState>, match_id: String) -> Result<Vec<PlayerProfile>, String> {
    state.db.list_players(&match_id)
}

#[tauri::command]
pub fn create_player(
    state: State<'_, AppState>,
    match_id: String,
    label: String,
) -> Result<PlayerProfile, String> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return Err("Player label cannot be empty.".into());
    }
    state.db.create_player(&match_id, trimmed)
}

#[tauri::command]
pub fn list_enroll_clicks(
    state: State<'_, AppState>,
    player_id: String,
) -> Result<Vec<EnrollClick>, String> {
    state.db.list_enroll_clicks(&player_id)
}

#[tauri::command]
pub fn add_enroll_click(
    state: State<'_, AppState>,
    input: AddEnrollClickInput,
) -> Result<EnrollClick, String> {
    state.db.add_enroll_click(input)
}

#[tauri::command]
pub fn update_segment_range(
    state: State<'_, AppState>,
    player_id: String,
    segment_id: String,
    segment_start_sec: f64,
    segment_end_sec: f64,
) -> Result<(), String> {
    state
        .db
        .update_segment_range(&player_id, &segment_id, segment_start_sec, segment_end_sec)
}

#[tauri::command]
pub fn delete_enroll_click(state: State<'_, AppState>, click_id: String) -> Result<(), String> {
    state.db.delete_enroll_click(&click_id)
}

#[tauri::command]
pub fn detect_players_at_frame(
    state: State<'_, AppState>,
    match_id: String,
    timestamp_sec: f64,
) -> Result<FrameDetections, String> {
    let m = state.db.get_match(&match_id)?;
    let result = run_worker_sync(
        &state.paths,
        &[
            "detect-frame".into(),
            "--video".into(),
            m.video_path,
            "--ts".into(),
            format!("{timestamp_sec:.3}"),
        ],
    )?;

    let ts = result
        .get("timestamp_sec")
        .and_then(Value::as_f64)
        .unwrap_or(timestamp_sec);
    let width = result.get("width").and_then(Value::as_i64).unwrap_or(m.width as i64) as i32;
    let height = result.get("height").and_then(Value::as_i64).unwrap_or(m.height as i64) as i32;
    let boxes: Vec<DetectedBox> = result
        .get("boxes")
        .and_then(|b| serde_json::from_value(b.clone()).ok())
        .unwrap_or_default();

    Ok(FrameDetections {
        timestamp_sec: ts,
        width,
        height,
        boxes,
    })
}

#[tauri::command]
pub fn cancel_active_job(state: State<'_, AppState>) -> Result<bool, String> {
    state.active_child.cancel()
}

#[tauri::command]
pub fn start_index_match(
    app: AppHandle,
    state: State<'_, AppState>,
    match_id: String,
) -> Result<String, String> {
    let m = state.db.get_match(&match_id)?;
    let job_id = Uuid::new_v4().to_string();
    let cache_path = state
        .paths
        .data_dir
        .join("matches")
        .join(&match_id)
        .join("pass1_cache.pkl");

    state.db.update_match_index(&match_id, "indexing", None)?;

    let db = Arc::clone(&state.db);
    let paths = state.paths.clone();
    let active_child = Arc::clone(&state.active_child);
    let job_id_bg = job_id.clone();

    std::thread::spawn(move || {
        let _ = app.emit(
            "job:progress",
            JobProgressEvent {
                job_id: job_id_bg.clone(),
                match_id: match_id.clone(),
                player_id: None,
                stage: "index".into(),
                pct: 0.0,
                message: "Starting match scan...".into(),
                fps: None,
                eta_sec: None,
                status: "running".into(),
            },
        );

        let args = vec![
            "index".into(),
            "--video".into(),
            m.video_path,
            "--cache".into(),
            cache_path.display().to_string(),
            "--sample-fps".into(),
            "10".into(),
            "--batch-size".into(),
            "8".into(),
        ];

        let app_log = app.clone();
        let outcome = run_worker_streaming(
            &paths,
            &active_child,
            &args,
            &[],
            |ev| {
                if ev.get("type").and_then(Value::as_str) == Some("progress") {
                    let pct = ev.get("pct").and_then(Value::as_f64).unwrap_or(0.0);
                    let fps = ev.get("fps").and_then(Value::as_f64);
                    let eta_sec = ev.get("eta_sec").and_then(Value::as_f64);
                    let msg = ev
                        .get("message")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "Scanning players and ball...".to_string());
                    let _ = app.emit(
                        "job:progress",
                        JobProgressEvent {
                            job_id: job_id_bg.clone(),
                            match_id: match_id.clone(),
                            player_id: None,
                            stage: "index".into(),
                            pct,
                            message: msg,
                            fps,
                            eta_sec,
                            status: "running".into(),
                        },
                    );
                }
            },
            move |log_ev| {
                let _ = app_log.emit("worker:log", log_ev);
            },
        );

        match outcome {
            Ok(Some(done)) => {
                let resolved_cache = done
                    .get("cache_path")
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .unwrap_or_else(|| cache_path.display().to_string());
                let _ = db.update_match_index(&match_id, "indexed", Some(&resolved_cache));
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: None,
                        stage: "index".into(),
                        pct: 100.0,
                        message: "Match scan complete. Select yourself on 1 to 3 frames.".into(),
                        fps: None,
                        eta_sec: Some(0.0),
                        status: "done".into(),
                    },
                );
            }
            Ok(None) => {
                let _ = db.update_match_index(&match_id, "error", None);
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: None,
                        stage: "index".into(),
                        pct: 0.0,
                        message: "Match scan finished without a cache file.".into(),
                        fps: None,
                        eta_sec: None,
                        status: "error".into(),
                    },
                );
            }
            Err(err) => {
                let _ = db.update_match_index(&match_id, "not_indexed", None);
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: None,
                        stage: "index".into(),
                        pct: 0.0,
                        message: err,
                        fps: None,
                        eta_sec: None,
                        status: "error".into(),
                    },
                );
            }
        }
    });

    Ok(job_id)
}

#[tauri::command]
pub fn start_match_player(
    app: AppHandle,
    state: State<'_, AppState>,
    player_id: String,
    export_clips: bool,
) -> Result<String, String> {
    let player = state.db.get_player(&player_id)?;
    let m = state.db.get_match(&player.match_id)?;
    let cache_path = m
        .cache_path
        .clone()
        .ok_or_else(|| "Match has not been scanned yet. Run Scan match video first.".to_string())?;
    let clicks = state.db.list_enroll_clicks(&player_id)?;
    if !clicks.iter().any(|c| c.is_positive) {
        return Err("Add at least one 'This is me' click before finding highlights.".into());
    }

    // Group clicks into time-bounded kit segments for ml/worker.py --segments-json.
    let mut grouped: BTreeMap<String, (f64, f64, Vec<Value>, Vec<Value>)> = BTreeMap::new();
    for c in &clicks {
        let entry = grouped
            .entry(c.segment_id.clone())
            .or_insert_with(|| (c.segment_start_sec, c.segment_end_sec, Vec::new(), Vec::new()));
        let click_tuple = json!([c.timestamp_sec, [c.x1, c.y1, c.x2, c.y2]]);
        if c.is_positive {
            entry.2.push(click_tuple);
        } else {
            entry.3.push(click_tuple);
        }
    }
    let segments_json_val: Vec<Value> = grouped
        .into_iter()
        .filter(|(_, (_, _, pos, _))| !pos.is_empty())
        .map(|(seg_id, (start_s, end_s, pos, neg))| {
            json!({
                "segment_id": seg_id,
                "start_sec": start_s,
                "end_sec": end_s,
                "positive_clicks": pos,
                "negative_clicks": neg
            })
        })
        .collect();

    let out_dir = state
        .paths
        .data_dir
        .join("matches")
        .join(&m.id)
        .join("players")
        .join(&player_id);
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("create player out dir: {e}"))?;
    let segs_file = out_dir.join("segments.json");
    std::fs::write(
        &segs_file,
        serde_json::to_string_pretty(&segments_json_val).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write segments.json: {e}"))?;

    let job_id = Uuid::new_v4().to_string();
    let db = Arc::clone(&state.db);
    let paths = state.paths.clone();
    let active_child = Arc::clone(&state.active_child);
    let job_id_bg = job_id.clone();
    let match_id = m.id.clone();

    std::thread::spawn(move || {
        let mut args = vec![
            "match".into(),
            "--video".into(),
            m.video_path,
            "--cache".into(),
            cache_path,
            "--segments-json".into(),
            segs_file.display().to_string(),
            "--out-dir".into(),
            out_dir.display().to_string(),
        ];
        if export_clips {
            args.push("--export-clips".into());
        }

        let app_log = app.clone();
        let outcome = run_worker_streaming(
            &paths,
            &active_child,
            &args,
            &[],
            |ev| {
                if ev.get("type").and_then(Value::as_str) == Some("progress") {
                    let pct = ev.get("pct").and_then(Value::as_f64).unwrap_or(0.0);
                    let msg = ev
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("Matching player across match...")
                        .to_string();
                    let _ = app.emit(
                        "job:progress",
                        JobProgressEvent {
                            job_id: job_id_bg.clone(),
                            match_id: match_id.clone(),
                            player_id: Some(player_id.clone()),
                            stage: "match".into(),
                            pct,
                            message: msg,
                            fps: None,
                            eta_sec: None,
                            status: "running".into(),
                        },
                    );
                }
            },
            move |log_ev| {
                let _ = app_log.emit("worker:log", log_ev);
            },
        );

        match outcome {
            Ok(Some(done)) => {
                let raw_windows = done
                    .get("windows")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut rows: Vec<HighlightWindow> = Vec::with_capacity(raw_windows.len());
                for w in raw_windows {
                    rows.push(HighlightWindow {
                        id: Uuid::new_v4().to_string(),
                        player_id: player_id.clone(),
                        window_index: w.get("index").and_then(Value::as_i64).unwrap_or(0) as i32,
                        segment_id: w
                            .get("segment_id")
                            .and_then(Value::as_str)
                            .unwrap_or("kit_1")
                            .to_string(),
                        start_sec: w.get("start_sec").and_then(Value::as_f64).unwrap_or(0.0),
                        end_sec: w.get("end_sec").and_then(Value::as_f64).unwrap_or(15.0),
                        peak_sec: w.get("peak_sec").and_then(Value::as_f64).unwrap_or(7.5),
                        involvement_frames: w
                            .get("involvement_frames")
                            .and_then(Value::as_i64)
                            .unwrap_or(0) as i32,
                        target_score: w.get("avg_target_score").and_then(Value::as_f64).unwrap_or(0.0),
                        action: "unclassified".to_string(),
                        secondary_actions: Vec::new(),
                        is_highlight: false,
                        needs_review: false,
                        confidence: 0.0,
                        summary: String::new(),
                        clip_path: w.get("clip_path").and_then(Value::as_str).map(ToString::to_string),
                        user_kept: true,
                    });
                }
                let count = rows.len();
                let _ = db.replace_highlight_windows(&player_id, &rows);
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: Some(player_id),
                        stage: "match".into(),
                        pct: 100.0,
                        message: format!("Found {count} candidate 15-second touches."),
                        fps: None,
                        eta_sec: Some(0.0),
                        status: "done".into(),
                    },
                );
            }
            Ok(None) => {
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: Some(player_id),
                        stage: "match".into(),
                        pct: 0.0,
                        message: "Player matching finished without results.".into(),
                        fps: None,
                        eta_sec: None,
                        status: "error".into(),
                    },
                );
            }
            Err(err) => {
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: Some(player_id),
                        stage: "match".into(),
                        pct: 0.0,
                        message: err,
                        fps: None,
                        eta_sec: None,
                        status: "error".into(),
                    },
                );
            }
        }
    });

    Ok(job_id)
}

#[tauri::command]
pub fn start_classify_windows(
    app: AppHandle,
    state: State<'_, AppState>,
    player_id: String,
) -> Result<String, String> {
    let player = state.db.get_player(&player_id)?;
    let api_key = state
        .paths
        .resolve_gemini_api_key(&state.db)
        .ok_or_else(|| "Gemini API key not configured. Add it in Settings first.".to_string())?;
    let clips_dir = state
        .paths
        .data_dir
        .join("matches")
        .join(&player.match_id)
        .join("players")
        .join(&player_id)
        .join("clips");
    if !clips_dir.exists() {
        return Err("No extracted 15-second clips found. Run Find my highlights first.".into());
    }

    let job_id = Uuid::new_v4().to_string();
    let db = Arc::clone(&state.db);
    let paths = state.paths.clone();
    let active_child = Arc::clone(&state.active_child);
    let job_id_bg = job_id.clone();
    let match_id = player.match_id.clone();

    std::thread::spawn(move || {
        let args = vec![
            "classify".into(),
            "--clips-dir".into(),
            clips_dir.display().to_string(),
            "--model".into(),
            DEFAULT_GEMINI_MODEL.into(),
            "--fallback-model".into(),
            FALLBACK_GEMINI_MODEL.into(),
            "--workers".into(),
            "2".into(),
        ];

        let app_log = app.clone();
        let outcome = run_worker_streaming(
            &paths,
            &active_child,
            &args,
            &[("GEMINI_API_KEY", api_key)],
            |ev| match ev.get("type").and_then(Value::as_str) {
                Some("window_classified") => {
                    if let Some(win_idx) = ev.get("window_index").and_then(Value::as_i64) {
                        let action = ev
                            .get("primary_action")
                            .and_then(Value::as_str)
                            .unwrap_or("routine");
                        let sec: Vec<String> = ev
                            .get("secondary_actions")
                            .and_then(|v| serde_json::from_value(v.clone()).ok())
                            .unwrap_or_default();
                        let is_hl = ev.get("is_highlight").and_then(Value::as_bool).unwrap_or(false);
                        let needs_rev = ev.get("needs_review").and_then(Value::as_bool).unwrap_or(false);
                        let conf = ev.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
                        let summary = ev
                            .get("factual_play_by_play")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if let Ok(Some(updated)) = db.update_window_classification(
                            &player_id,
                            win_idx as i32,
                            action,
                            &sec,
                            is_hl,
                            needs_rev,
                            conf,
                            summary,
                        ) {
                            let _ = app.emit(
                                "window:classified",
                                WindowClassifiedEvent {
                                    player_id: player_id.clone(),
                                    window: updated,
                                },
                            );
                        }
                    }
                }
                Some("progress") => {
                    let pct = ev.get("pct").and_then(Value::as_f64).unwrap_or(0.0);
                    let completed = ev.get("completed").and_then(Value::as_i64).unwrap_or(0);
                    let total = ev.get("total").and_then(Value::as_i64).unwrap_or(0);
                    let _ = app.emit(
                        "job:progress",
                        JobProgressEvent {
                            job_id: job_id_bg.clone(),
                            match_id: match_id.clone(),
                            player_id: Some(player_id.clone()),
                            stage: "classify".into(),
                            pct,
                            message: format!("Tagging clips ({completed}/{total})..."),
                            fps: None,
                            eta_sec: None,
                            status: "running".into(),
                        },
                    );
                }
                _ => {}
            },
            move |log_ev| {
                let _ = app_log.emit("worker:log", log_ev);
            },
        );

        match outcome {
            Ok(Some(done)) => {
                let hl = done.get("highlights_found").and_then(Value::as_i64).unwrap_or(0);
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: Some(player_id),
                        stage: "classify".into(),
                        pct: 100.0,
                        message: format!("Tagging complete: {hl} highlights found."),
                        fps: None,
                        eta_sec: Some(0.0),
                        status: "done".into(),
                    },
                );
            }
            Ok(None) | Err(_) => {
                let err_msg = outcome
                    .err()
                    .unwrap_or_else(|| "Action tagging ended unexpectedly.".into());
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: Some(player_id),
                        stage: "classify".into(),
                        pct: 0.0,
                        message: err_msg,
                        fps: None,
                        eta_sec: None,
                        status: "error".into(),
                    },
                );
            }
        }
    });

    Ok(job_id)
}

#[tauri::command]
pub fn list_highlight_windows(
    state: State<'_, AppState>,
    player_id: String,
) -> Result<Vec<HighlightWindow>, String> {
    state.db.list_highlight_windows(&player_id)
}

#[tauri::command]
pub fn update_window_trim(
    state: State<'_, AppState>,
    window_id: String,
    start_sec: f64,
    end_sec: f64,
    user_kept: bool,
) -> Result<HighlightWindow, String> {
    if end_sec <= start_sec {
        return Err("Window end time must be after start time.".into());
    }
    state.db.update_window_trim(&window_id, start_sec, end_sec, user_kept)
}

#[tauri::command]
pub fn start_export_reel(
    app: AppHandle,
    state: State<'_, AppState>,
    match_id: String,
    player_id: String,
    window_ids: Vec<String>,
    out_path: String,
) -> Result<String, String> {
    let m = state.db.get_match(&match_id)?;
    let all_windows = state.db.list_highlight_windows(&player_id)?;
    let selected: Vec<Value> = all_windows
        .into_iter()
        .filter(|w| window_ids.contains(&w.id))
        .map(|w| json!({ "start_sec": w.start_sec, "end_sec": w.end_sec }))
        .collect();
    if selected.is_empty() {
        return Err("No highlight windows selected for export.".into());
    }

    let tmp_spec = state
        .paths
        .data_dir
        .join("matches")
        .join(&match_id)
        .join(format!("export_{}.json", Uuid::new_v4()));
    if let Some(parent) = tmp_spec.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create export dir: {e}"))?;
    }
    std::fs::write(
        &tmp_spec,
        serde_json::to_string(&selected).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write export spec: {e}"))?;

    let job_id = Uuid::new_v4().to_string();
    let paths = state.paths.clone();
    let active_child = Arc::clone(&state.active_child);
    let job_id_bg = job_id.clone();

    std::thread::spawn(move || {
        let args = vec![
            "export-reel".into(),
            "--video".into(),
            m.video_path,
            "--windows-json".into(),
            tmp_spec.display().to_string(),
            "--out".into(),
            out_path.clone(),
        ];

        let app_log = app.clone();
        let outcome = run_worker_streaming(
            &paths,
            &active_child,
            &args,
            &[],
            |ev| {
                if ev.get("type").and_then(Value::as_str) == Some("progress") {
                    let pct = ev.get("pct").and_then(Value::as_f64).unwrap_or(0.0);
                    let _ = app.emit(
                        "job:progress",
                        JobProgressEvent {
                            job_id: job_id_bg.clone(),
                            match_id: match_id.clone(),
                            player_id: Some(player_id.clone()),
                            stage: "export_reel".into(),
                            pct,
                            message: "Rendering highlight reel...".into(),
                            fps: None,
                            eta_sec: None,
                            status: "running".into(),
                        },
                    );
                }
            },
            move |log_ev| {
                let _ = app_log.emit("worker:log", log_ev);
            },
        );

        let _ = std::fs::remove_file(&tmp_spec);

        match outcome {
            Ok(Some(_)) => {
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: Some(player_id),
                        stage: "export_reel".into(),
                        pct: 100.0,
                        message: format!("Highlight reel exported to {out_path}"),
                        fps: None,
                        eta_sec: Some(0.0),
                        status: "done".into(),
                    },
                );
            }
            Ok(None) | Err(_) => {
                let err_msg = outcome
                    .err()
                    .unwrap_or_else(|| "Highlight reel export failed.".into());
                let _ = app.emit(
                    "job:progress",
                    JobProgressEvent {
                        job_id: job_id_bg,
                        match_id,
                        player_id: Some(player_id),
                        stage: "export_reel".into(),
                        pct: 0.0,
                        message: err_msg,
                        fps: None,
                        eta_sec: None,
                        status: "error".into(),
                    },
                );
            }
        }
    });

    Ok(job_id)
}
