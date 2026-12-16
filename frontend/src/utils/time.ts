import type { ActionLabel } from "../types/models";

export function formatMmSs(seconds: number): string {
  const safe = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function formatRange(startSec: number, endSec: number): string {
  return `${formatMmSs(startSec)} - ${formatMmSs(endSec)}`;
}

export function formatActionLabel(action: ActionLabel): string {
  switch (action) {
    case "goal":
      return "Goal";
    case "assist":
      return "Assist";
    case "save":
      return "Save";
    case "tackle":
      return "Tackle";
    case "dribble":
      return "Dribble";
    case "ball_carry":
      return "Ball carry";
    case "pass":
      return "Pass";
    case "shot_off_target":
      return "Shot off target";
    case "routine":
      return "Routine";
    default:
      return "Touch";
  }
}

export function formatEta(seconds?: number): string {
  if (seconds === undefined || seconds <= 0) {
    return "";
  }
  if (seconds < 60) {
    return `${Math.round(seconds)}s left`;
  }
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}m ${secs}s left`;
}
