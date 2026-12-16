export type IndexStatus = "not_indexed" | "indexing" | "indexed" | "error";

export type ActionLabel =
  | "goal"
  | "assist"
  | "save"
  | "tackle"
  | "dribble"
  | "ball_carry"
  | "pass"
  | "shot_off_target"
  | "routine"
  | "unclassified";

export const HIGHLIGHT_ACTIONS: { key: ActionLabel; label: string; group: string }[] = [
  { key: "goal", label: "Goals", group: "Attacking" },
  { key: "assist", label: "Assists", group: "Attacking" },
  { key: "dribble", label: "Dribbles", group: "Attacking" },
  { key: "ball_carry", label: "Ball carries", group: "Attacking" },
  { key: "pass", label: "Passes", group: "General" },
  { key: "tackle", label: "Tackles", group: "Defending" },
  { key: "save", label: "Saves", group: "Goalkeeping" },
];

export interface MatchRecord {
  id: string;
  title: string;
  video_path: string;
  duration_sec: number;
  width: number;
  height: number;
  fps: number;
  index_status: IndexStatus;
  cache_path: string | null;
  created_at: string;
}

export interface PlayerProfile {
  id: string;
  match_id: string;
  label: string;
  created_at: string;
}

export interface EnrollClick {
  id: string;
  player_id: string;
  segment_id: string;
  segment_start_sec: number;
  segment_end_sec: number;
  timestamp_sec: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  is_positive: boolean;
}

export interface KitSegmentDraft {
  segment_id: string;
  label: string;
  start_sec: number;
  end_sec: number;
}

export interface DetectedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
}

export interface FrameDetections {
  timestamp_sec: number;
  width: number;
  height: number;
  boxes: DetectedBox[];
}

export interface HighlightWindow {
  id: string;
  player_id: string;
  window_index: number;
  segment_id: string;
  start_sec: number;
  end_sec: number;
  peak_sec: number;
  involvement_frames: number;
  target_score: number;
  action: ActionLabel;
  secondary_actions: ActionLabel[];
  is_highlight: boolean;
  needs_review: boolean;
  confidence: number;
  summary: string;
  clip_path: string | null;
  user_kept: boolean;
}

export interface JobProgressEvent {
  job_id: string;
  match_id: string;
  player_id: string | null;
  stage: "index" | "match" | "classify" | "export_reel";
  pct: number;
  message: string;
  fps?: number;
  eta_sec?: number;
  status: "running" | "done" | "error" | "cancelled";
}

export interface WindowClassifiedEvent {
  player_id: string;
  window: HighlightWindow;
}

export interface WorkerLogEvent {
  timestamp: string;
  stage: string;
  level: string;
  message: string;
}

export interface AppSettings {
  gemini_api_key_configured: boolean;
  gemini_model: string;
  fallback_model: string;
  ml_python_path: string;
  ml_worker_ready: boolean;
  yolo_weights_ready: boolean;
  logs_dir: string;
}
