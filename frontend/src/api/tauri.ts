import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { getCurrentWebview, type DragDropEvent } from "@tauri-apps/api/webview";
import { open, save } from "@tauri-apps/plugin-dialog";
import type {
  AppSettings,
  EnrollClick,
  FrameDetections,
  HighlightWindow,
  JobProgressEvent,
  MatchRecord,
  PlayerProfile,
  WindowClassifiedEvent,
  WorkerLogEvent,
} from "../types/models";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function videoPathToSrc(filePath: string): string {
  if (!isTauriRuntime()) {
    return filePath;
  }
  return convertFileSrc(filePath);
}

export async function pickVideoFile(): Promise<string | null> {
  const selected = await open({
    multiple: false,
    title: "Select match recording",
    filters: [
      {
        name: "Match Video",
        extensions: ["mov", "MOV", "mp4", "MP4", "m4v", "mkv"],
      },
    ],
  });
  return typeof selected === "string" ? selected : null;
}

export async function pickExportReelPath(defaultName: string): Promise<string | null> {
  return save({
    title: "Save highlight reel",
    defaultPath: defaultName,
    filters: [{ name: "MP4 Video", extensions: ["mp4"] }],
  });
}

export async function getAppSettings(): Promise<AppSettings> {
  return invoke<AppSettings>("get_app_settings");
}

export async function getRecentLogs(maxLines = 400): Promise<string[]> {
  return invoke<string[]>("get_recent_logs", { maxLines });
}

export async function clearLogs(): Promise<void> {
  return invoke<void>("clear_logs");
}

export async function openLogsFolder(matchId?: string | null, playerId?: string | null): Promise<string> {
  return invoke<string>("open_logs_folder", {
    matchId: matchId ?? null,
    playerId: playerId ?? null,
  });
}

export async function saveGeminiApiKey(apiKey: string): Promise<AppSettings> {
  return invoke<AppSettings>("save_gemini_api_key", { apiKey });
}

export async function listMatches(): Promise<MatchRecord[]> {
  return invoke<MatchRecord[]>("list_matches");
}

export async function importMatch(videoPath: string, title?: string): Promise<MatchRecord> {
  return invoke<MatchRecord>("import_match", { videoPath, title: title ?? null });
}

export async function deleteMatch(matchId: string): Promise<void> {
  return invoke<void>("delete_match", { matchId });
}

export async function listPlayers(matchId: string): Promise<PlayerProfile[]> {
  return invoke<PlayerProfile[]>("list_players", { matchId });
}

export async function createPlayer(matchId: string, label: string): Promise<PlayerProfile> {
  return invoke<PlayerProfile>("create_player", { matchId, label });
}

export async function listEnrollClicks(playerId: string): Promise<EnrollClick[]> {
  return invoke<EnrollClick[]>("list_enroll_clicks", { playerId });
}

export async function addEnrollClick(input: {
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
}): Promise<EnrollClick> {
  return invoke<EnrollClick>("add_enroll_click", { input });
}

export async function updateSegmentRange(
  playerId: string,
  segmentId: string,
  segmentStartSec: number,
  segmentEndSec: number,
): Promise<void> {
  return invoke<void>("update_segment_range", {
    playerId,
    segmentId,
    segmentStartSec,
    segmentEndSec,
  });
}

export async function deleteEnrollClick(clickId: string): Promise<void> {
  return invoke<void>("delete_enroll_click", { clickId });
}

export async function detectPlayersAtFrame(matchId: string, timestampSec: number): Promise<FrameDetections> {
  return invoke<FrameDetections>("detect_players_at_frame", { matchId, timestampSec });
}

export async function startIndexMatch(matchId: string): Promise<string> {
  return invoke<string>("start_index_match", { matchId });
}

export async function startMatchPlayer(playerId: string, exportClips: boolean): Promise<string> {
  return invoke<string>("start_match_player", { playerId, exportClips });
}

export async function startClassifyWindows(playerId: string): Promise<string> {
  return invoke<string>("start_classify_windows", { playerId });
}

export async function cancelActiveJob(): Promise<boolean> {
  return invoke<boolean>("cancel_active_job");
}

export async function listHighlightWindows(playerId: string): Promise<HighlightWindow[]> {
  return invoke<HighlightWindow[]>("list_highlight_windows", { playerId });
}

export async function updateWindowTrim(
  windowId: string,
  startSec: number,
  endSec: number,
  userKept: boolean,
): Promise<HighlightWindow> {
  return invoke<HighlightWindow>("update_window_trim", { windowId, startSec, endSec, userKept });
}

export async function startExportReel(
  matchId: string,
  playerId: string,
  windowIds: string[],
  outPath: string,
): Promise<string> {
  return invoke<string>("start_export_reel", { matchId, playerId, windowIds, outPath });
}

export async function onJobProgress(handler: (event: JobProgressEvent) => void): Promise<UnlistenFn> {
  return listen<JobProgressEvent>("job:progress", (e) => handler(e.payload));
}

export const SUPPORTED_VIDEO_EXTENSIONS = ["mov", "mp4", "m4v", "mkv"] as const;

export function isSupportedVideoPath(filePath: string): boolean {
  const dot = filePath.lastIndexOf(".");
  if (dot < 0) return false;
  const ext = filePath.slice(dot + 1).toLowerCase();
  return (SUPPORTED_VIDEO_EXTENSIONS as readonly string[]).includes(ext);
}

export async function onFileDragDrop(handler: (event: DragDropEvent) => void): Promise<UnlistenFn> {
  return getCurrentWebview().onDragDropEvent((e) => handler(e.payload));
}

export async function onWorkerLog(handler: (event: WorkerLogEvent) => void): Promise<UnlistenFn> {
  return listen<WorkerLogEvent>("worker:log", (e) => handler(e.payload));
}

export async function onWindowClassified(handler: (event: WindowClassifiedEvent) => void): Promise<UnlistenFn> {
  return listen<WindowClassifiedEvent>("window:classified", (e) => handler(e.payload));
}
