use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchRecord {
    pub id: String,
    pub title: String,
    pub video_path: String,
    pub duration_sec: f64,
    pub width: i32,
    pub height: i32,
    pub fps: f64,
    pub index_status: String,
    pub cache_path: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerProfile {
    pub id: String,
    pub match_id: String,
    pub label: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrollClick {
    pub id: String,
    pub player_id: String,
    pub segment_id: String,
    pub segment_start_sec: f64,
    pub segment_end_sec: f64,
    pub timestamp_sec: f64,
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub is_positive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddEnrollClickInput {
    pub player_id: String,
    pub segment_id: String,
    pub segment_start_sec: f64,
    pub segment_end_sec: f64,
    pub timestamp_sec: f64,
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub is_positive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedBox {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub conf: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameDetections {
    pub timestamp_sec: f64,
    pub width: i32,
    pub height: i32,
    pub boxes: Vec<DetectedBox>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighlightWindow {
    pub id: String,
    pub player_id: String,
    pub window_index: i32,
    pub segment_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub peak_sec: f64,
    pub involvement_frames: i32,
    pub target_score: f64,
    pub action: String,
    pub secondary_actions: Vec<String>,
    pub is_highlight: bool,
    pub needs_review: bool,
    pub confidence: f64,
    pub summary: String,
    pub clip_path: Option<String>,
    pub user_kept: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobProgressEvent {
    pub job_id: String,
    pub match_id: String,
    pub player_id: Option<String>,
    pub stage: String,
    pub pct: f64,
    pub message: String,
    pub fps: Option<f64>,
    pub eta_sec: Option<f64>,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowClassifiedEvent {
    pub player_id: String,
    pub window: HighlightWindow,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerLogEvent {
    pub timestamp: String,
    pub stage: String,
    pub level: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSettings {
    pub gemini_api_key_configured: bool,
    pub gemini_model: String,
    pub fallback_model: String,
    pub ml_python_path: String,
    pub ml_worker_ready: bool,
    pub yolo_weights_ready: bool,
    pub logs_dir: String,
}
