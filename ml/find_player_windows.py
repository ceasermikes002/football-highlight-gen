"""Two-pass target player lock-on and 15-second ball-involvement window extractor.

Architecture:
  Pass 1 — Single-pass YOLO11s @ 960px (Metal GPU) detects players + ball simultaneously:
           • Ball candidates -> dedicated physics-gated ball tracker (decoupled from player tracker).
           • Players -> camera-motion-compensated TrackletLinker (no 1-frame teleports).
  Pass 2 — Tracklet-level Identity Scoring (DINOv2-Small + auto-discriminative 4-zone color):
           • Coarse torso gate instantly skips non-matching kits (neon bibs, dark tops).
           • DINOv2-Small + lookalike-aware zone weights score sampled unoccluded crops per tracklet.
           • Strict positive-vs-hard-negative margin rejects lookalike teammates even when target
             leaves the frame.
  Pass 3 — Feet-focused ball proximity -> merged 15-second highlight candidate windows + clips.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from ultralytics import YOLO

from bench_ball import (
    BallDetection,
    filter_ball_candidates,
    track_and_interpolate_ball,
)
from reid import (
    ZONE_NAMES,
    DinoV2ReIDEncoder,
    EnrolledTarget,
    KitSegment,
    PersonBox,
    TrackletDecision,
    TrackletLinker,
    _torso_median_luma,
    box_iou,
    build_enrolled_target,
    extract_zone_colors,
    score_and_select_target_tracklets,
    slice_tracklets_to_time_range,
    stitch_segment_tracks,
)

PERSON_CLASS_ID = 0
SPORTS_BALL_CLASS_ID = 32


@dataclass
class HighlightWindow:
    index: int
    start_sec: float
    end_sec: float
    peak_sec: float
    start_mmss: str
    end_mmss: str
    involvement_frames: int
    min_ball_dist_norm: float
    avg_target_score: float
    segment_id: str = "default"
    clip_path: str | None = None


def fmt_mmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


def enroll_target_from_clicks(
    video_path: Path,
    detector: YOLO,
    encoder: DinoV2ReIDEncoder,
    enroll_clicks: list[tuple[float, tuple[int, int, int, int]]],
    imgsz: int,
    device: str,
    not_me_clicks: list[tuple[float, tuple[int, int, int, int]]] | None = None,
) -> EnrolledTarget:
    """Extract target crops from user clicks, auto-mine co-occurring negatives, and include 'Not me' clicks."""
    pos_crops: list[np.ndarray] = []
    neg_crops: list[np.ndarray] = []
    explicit_neg_crops: list[np.ndarray] = []

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for ts, click_box in enroll_clicks:
            container.seek(int(ts * av.time_base), any_frame=False, backward=True)
            for frame in container.decode(stream):
                pts_sec = float(frame.pts * stream.time_base) if frame.pts is not None else ts
                if pts_sec < ts - 0.015:
                    continue
                bgr = frame.to_ndarray(format="bgr24")
                h, w = bgr.shape[:2]
                x1, y1 = max(0, click_box[0]), max(0, click_box[1])
                x2, y2 = min(w, click_box[2]), min(h, click_box[3])
                pos_crops.append(bgr[y1:y2, x1:x2])

                res = detector.predict(
                    bgr, imgsz=imgsz, classes=[PERSON_CLASS_ID], conf=0.35, device=device, verbose=False
                )[0]
                if res.boxes is not None:
                    for raw_b in res.boxes.xyxy.cpu().numpy():
                        bx1, by1, bx2, by2 = (int(v) for v in raw_b)
                        if by2 - by1 < 75:
                            continue
                        if box_iou((x1, y1, x2, y2), (bx1, by1, bx2, by2)) < 0.15:
                            neg_crops.append(bgr[max(0, by1) : min(h, by2), max(0, bx1) : min(w, bx2)])
                break

        for ts, click_box in (not_me_clicks or []):
            container.seek(int(ts * av.time_base), any_frame=False, backward=True)
            for frame in container.decode(stream):
                pts_sec = float(frame.pts * stream.time_base) if frame.pts is not None else ts
                if pts_sec < ts - 0.015:
                    continue
                bgr = frame.to_ndarray(format="bgr24")
                h, w = bgr.shape[:2]
                x1, y1 = max(0, click_box[0]), max(0, click_box[1])
                x2, y2 = min(w, click_box[2]), min(h, click_box[3])
                explicit_neg_crops.append(bgr[y1:y2, x1:x2])
                break

    enrolled = build_enrolled_target(pos_crops, neg_crops, encoder, explicit_neg_crops=explicit_neg_crops)
    weights_str = ", ".join(f"{name}={w:.2f}" for name, w in zip(ZONE_NAMES, enrolled.part_weights))
    print(
        f"Enrolled target: {len(pos_crops)} clicks, {len(neg_crops)} auto-negatives, "
        f"{len(explicit_neg_crops)} 'Not me' clicks ({len(enrolled.lookalike_indices)} lookalikes) | part_weights: {weights_str}"
    )
    return enrolled


def ground_plane_foot_dist(bx: float, by: float, box: PersonBox) -> float:
    """Scale-normalized ground-plane distance between ball (bx, by) and player's feet.

    Weights vertical (depth) mismatch against the player's ground contact line ``y2`` by 2.0x so
    a ball rolling 5 meters behind a foreground player's legs is NOT mistaken for possession.
    """
    h = float(max(box.h, 1))
    dx = max(box.x1 - bx, 0.0, bx - box.x2) / h
    # Allow slight upward offset (ball bouncing at knee/ankle height) while penalizing large depth gaps.
    foot_band_top = box.y2 - 0.30 * h
    dy = max(foot_band_top - by, 0.0, by - (box.y2 + 0.12 * h)) / h
    return math.hypot(dx, 2.0 * dy)


def extract_involvement_windows(
    timestamps: list[float],
    target_boxes: list[PersonBox | None],
    target_scores: list[float],
    tracked_balls: list[tuple[float, float, float, bool] | None],
    all_persons_per_frame: list[list[PersonBox]] | None = None,
    segment_ids_per_frame: list[str] | None = None,
    proximity_ratio: float = 0.65,
    min_burst_frames: int = 3,
    merge_gap_sec: float = 8.0,
    window_sec: float = 15.0,
    video_duration_sec: float = 3600.0,
) -> tuple[list[HighlightWindow], list[int]]:
    """Group frames where target is cleanly on/challenging the ball in ground-plane depth into 15s windows."""
    n = len(timestamps)
    involved_indices: list[int] = []
    frame_dists: dict[int, float] = {}

    for i in range(n):
        pbox = target_boxes[i]
        ball = tracked_balls[i]
        if pbox is None or ball is None:
            continue
        bx, by, _, _ = ball
        dist_norm = ground_plane_foot_dist(bx, by, pbox)
        if dist_norm > proximity_ratio:
            continue

        # Closest-player possession + crossing-occlusion guard:
        # 1. Target must be among the 2 closest players to the ball on the ground plane.
        # 2. If another player heavily overlaps target (crossing occlusion IoU >= 0.35) AND is
        #    closer to the ball, skip this frame so crossing lookalikes don't trigger false clips.
        if all_persons_per_frame is not None and i < len(all_persons_per_frame):
            other_dists: list[float] = []
            crossing_occluded = False
            for other in all_persons_per_frame[i]:
                ov = box_iou((pbox.x1, pbox.y1, pbox.x2, pbox.y2), (other.x1, other.y1, other.x2, other.y2))
                if ov >= 0.70:
                    continue
                od = ground_plane_foot_dist(bx, by, other)
                other_dists.append(od)
                if ov >= 0.35 and od < dist_norm - 0.04:
                    crossing_occluded = True
                    break
            if crossing_occluded:
                continue
            other_dists.sort()
            if len(other_dists) >= 2 and other_dists[1] < dist_norm - 0.05:
                continue
            if other_dists and other_dists[0] < 0.18 and dist_norm > 0.40:
                continue

        involved_indices.append(i)
        frame_dists[i] = dist_norm

    if not involved_indices:
        return [], []

    clusters: list[list[int]] = [[involved_indices[0]]]
    for idx in involved_indices[1:]:
        if timestamps[idx] - timestamps[clusters[-1][-1]] <= merge_gap_sec:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    windows: list[HighlightWindow] = []
    peak_indices: list[int] = []

    for cluster in clusters:
        if len(cluster) < min_burst_frames:
            continue
        peak_idx = min(cluster, key=lambda i: frame_dists[i])
        peak_t = timestamps[peak_idx]
        half_before = window_sec * 0.45
        start_t = max(0.0, peak_t - half_before)
        end_t = min(video_duration_sec, start_t + window_sec)
        start_t = max(0.0, end_t - window_sec)
        seg_id = segment_ids_per_frame[peak_idx] if (segment_ids_per_frame and peak_idx < len(segment_ids_per_frame)) else "default"

        windows.append(
            HighlightWindow(
                index=len(windows) + 1,
                start_sec=round(start_t, 2),
                end_sec=round(end_t, 2),
                peak_sec=round(peak_t, 2),
                start_mmss=fmt_mmss(start_t),
                end_mmss=fmt_mmss(end_t),
                involvement_frames=len(cluster),
                min_ball_dist_norm=round(frame_dists[peak_idx], 3),
                avg_target_score=round(float(np.mean([target_scores[i] for i in cluster])), 3),
                segment_id=seg_id,
            )
        )
        peak_indices.append(peak_idx)

    return windows, peak_indices


def filter_drifted_window_peaks(
    video_path: Path,
    windows: list[HighlightWindow],
    peak_indices: list[int],
    timestamps: list[float],
    target_boxes: list[PersonBox | None],
    enrolled_by_seg: dict[str, EnrolledTarget],
) -> tuple[list[HighlightWindow], list[int]]:
    """Verify the actual pixels at each window's peak frame match the enrolled kit.

    Catches Pass-1 tracklet drift where an accepted target tracklet temporarily hopped onto a
    crossing neon-bib or different-kit player right at the moment the ball was nearby.
    """
    if not windows:
        return [], []

    kept_windows: list[HighlightWindow] = []
    kept_peaks: list[int] = []

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for win, pidx in zip(windows, peak_indices):
            pbox = target_boxes[pidx]
            enr = enrolled_by_seg.get(win.segment_id)
            if pbox is None or enr is None:
                continue

            ts = timestamps[pidx]
            container.seek(int(max(0.0, ts - 0.1) * av.time_base), any_frame=False, backward=True)
            verified = True
            for frame in container.decode(stream):
                pts = float(frame.pts * stream.time_base) if frame.pts is not None else ts
                # Match within half a 30fps frame so fast camera pans don't shift pbox onto the background.
                if pts < ts - 0.015:
                    continue
                bgr = frame.to_ndarray(format="bgr24")
                h, w = bgr.shape[:2]
                crop = bgr[max(0, pbox.y1) : min(h, pbox.y2), max(0, pbox.x1) : min(w, pbox.x2)]
                if crop.size == 0:
                    verified = False
                    break
                zones = extract_zone_colors(crop)
                torso_luma = _torso_median_luma(crop)
                torso_sim = float((enr.pos_zones[:, 1, :] @ zones[1]).max())
                luma_diff = abs(torso_luma - enr.pos_torso_luma)
                # Drop clear kit-color drift outright, or borderline torso matches with a large brightness jump
                # (e.g. dark kit drifting onto a neon bib), without rejecting sunlit crops of the real player.
                if torso_sim < 0.70 or (torso_sim < 0.78 and luma_diff > 65.0):
                    print(
                        f"  [crossing-drift guard] Dropped window {win.start_mmss}-{win.end_mmss} "
                        f"(peak torso_sim={torso_sim:.2f}, luma={torso_luma:.0f} vs target {enr.pos_torso_luma:.0f})"
                    )
                    verified = False
                break

            if verified:
                win.index = len(kept_windows) + 1
                kept_windows.append(win)
                kept_peaks.append(pidx)

    return kept_windows, kept_peaks


def render_lookalike_audit(decisions: list[TrackletDecision], out_path: Path) -> None:
    """Render a thumbnail grid of every kit-matched tracklet: GREEN=accepted, RED=rejected lookalike."""
    if not decisions:
        return

    # Show accepted tracklets first (sorted by margin desc), then rejected lookalikes.
    ordered = sorted(decisions, key=lambda d: (not d.accepted, -d.track_margin))[:24]
    card_w, card_h = 180, 290
    tiles: list[np.ndarray] = []

    for d in ordered:
        card = np.full((card_h, card_w, 3), 24, dtype=np.uint8)
        border_color = (50, 220, 80) if d.accepted else (45, 60, 235)
        if d.rep_crop is not None:
            crop_vis = cv2.resize(d.rep_crop, (112, 224))
            card[8:232, 34:146] = crop_vis
        cv2.rectangle(card, (0, 0), (card_w - 1, card_h - 1), border_color, 4)
        status = "TARGET" if d.accepted else "REJECT"
        cv2.putText(card, f"{status} T#{d.track_id} ({d.n_frames}f)", (8, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.45, border_color, 1, cv2.LINE_AA)
        cv2.putText(
            card,
            f"p+:{d.part_pos:.2f} la:{d.lookalike_sim:.2f} m:{d.track_margin:+.2f}",
            (8, 274),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        tiles.append(card)

    cols = min(6, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    canvas = np.zeros((rows * card_h, cols * card_w, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * card_h : (r + 1) * card_h, c * card_w : (c + 1) * card_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def render_contact_sheet(
    video_path: Path,
    timestamps: list[float],
    peak_indices: list[int],
    windows: list[HighlightWindow],
    target_boxes: list[PersonBox | None],
    tracked_balls: list[tuple[float, float, float, bool] | None],
    out_path: Path,
) -> None:
    """Render a grid showing the locked player + ball at the peak of every extracted 15s window."""
    if not windows:
        return

    tiles: list[np.ndarray] = []
    tile_w, tile_h = 640, 360

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for win, pidx in zip(windows, peak_indices):
            ts = timestamps[pidx]
            container.seek(int(ts * av.time_base), any_frame=False, backward=True)
            for frame in container.decode(stream):
                pts = float(frame.pts * stream.time_base) if frame.pts is not None else ts
                if pts < ts - 0.015:
                    continue
                vis = frame.to_ndarray(format="bgr24")
                pbox = target_boxes[pidx]
                ball = tracked_balls[pidx]
                if pbox is not None:
                    cv2.rectangle(vis, (pbox.x1, pbox.y1), (pbox.x2, pbox.y2), (255, 0, 220), 4)
                    cv2.putText(
                        vis,
                        f"TARGET ({win.avg_target_score:.2f})",
                        (pbox.x1, max(28, pbox.y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (255, 0, 220),
                        3,
                        cv2.LINE_AA,
                    )
                if ball is not None:
                    cv2.circle(vis, (int(ball[0]), int(ball[1])), max(18, int(ball[2] * 1.8)), (0, 255, 80), 4)
                small = cv2.resize(vis, (tile_w, tile_h))
                cv2.rectangle(small, (0, 0), (tile_w, 38), (15, 15, 15), -1)
                seg_tag = f" [{win.segment_id}]" if win.segment_id not in ("full_match", "default") else ""
                cv2.putText(
                    small,
                    f"#{win.index} [{win.start_mmss}-{win.end_mmss}]{seg_tag} hits={win.involvement_frames} d={win.min_ball_dist_norm:.2f}",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                tiles.append(small)
                break

    cols = min(3, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def export_annotated_window_clips(
    video_path: Path,
    windows: list[HighlightWindow],
    timestamps: list[float],
    target_boxes: list[PersonBox | None],
    tracked_balls: list[tuple[float, float, float, bool] | None],
    out_dir: Path,
    max_clips: int = 80,
) -> None:
    """Export annotated 15-second MP4 clips + per-clip zoomed-crop track metadata JSON."""
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    ts_arr = np.array(timestamps, dtype=np.float64)

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        src_fps = float(stream.average_rate) if stream.average_rate else 30.0
        out_fps = 15.0
        step = max(1, int(round(src_fps / out_fps)))

        for win in windows[:max_clips]:
            clip_path = clips_dir / f"window_{win.index:02d}_{win.start_mmss.replace(':', '')}_{win.end_mmss.replace(':', '')}.mp4"
            meta_path = clip_path.with_suffix(".meta.json")
            writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (1280, 720))
            trail: deque[tuple[int, int]] = deque(maxlen=12)
            frame_meta: list[dict[str, Any]] = []

            container.seek(int(max(0.0, win.start_sec - 0.5) * av.time_base), any_frame=False, backward=True)
            idx = 0
            out_idx = 0
            for frame in container.decode(stream):
                pts = float(frame.pts * stream.time_base) if frame.pts is not None else win.start_sec
                if pts < win.start_sec:
                    continue
                if pts > win.end_sec:
                    break
                if idx % step != 0:
                    idx += 1
                    continue
                idx += 1

                vis = frame.to_ndarray(format="bgr24")
                orig_h, orig_w = vis.shape[:2]
                nearest = int(np.argmin(np.abs(ts_arr - pts)))
                pbox: PersonBox | None = None
                ball: tuple[float, float, float, bool] | None = None
                if abs(ts_arr[nearest] - pts) <= 0.15:
                    pbox = target_boxes[nearest]
                    ball = tracked_balls[nearest]
                    if pbox is not None:
                        cv2.rectangle(vis, (pbox.x1, pbox.y1), (pbox.x2, pbox.y2), (255, 0, 220), 3)
                        cv2.ellipse(
                            vis,
                            (int(pbox.cx), pbox.y2),
                            (max(20, pbox.w // 2), max(8, pbox.w // 6)),
                            0,
                            0,
                            360,
                            (255, 0, 220),
                            3,
                        )
                    if ball is not None:
                        trail.append((int(ball[0]), int(ball[1])))
                        cv2.circle(vis, (int(ball[0]), int(ball[1])), max(15, int(ball[2] * 1.7)), (0, 255, 80), 3)
                    elif trail:
                        trail.popleft()

                pts_list = list(trail)
                for j in range(1, len(pts_list)):
                    cv2.line(vis, pts_list[j - 1], pts_list[j], (0, 215, 255), max(1, int(4 * j / len(pts_list))), cv2.LINE_AA)

                cv2.putText(
                    vis,
                    f"Window #{win.index} [{win.start_mmss}-{win.end_mmss}] t={fmt_mmss(pts)}",
                    (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                sx, sy = 1280.0 / orig_w, 720.0 / orig_h
                frame_meta.append(
                    {
                        "f": out_idx,
                        "t": round(pts, 2),
                        "target": [int(pbox.x1 * sx), int(pbox.y1 * sy), int(pbox.x2 * sx), int(pbox.y2 * sy)]
                        if pbox is not None
                        else None,
                        "ball": [int(ball[0] * sx), int(ball[1] * sy)] if ball is not None else None,
                    }
                )
                writer.write(cv2.resize(vis, (1280, 720)))
                out_idx += 1

            writer.release()
            meta_path.write_text(json.dumps({"window": asdict(win), "frames": frame_meta}))
            win.clip_path = str(clip_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tracklet DINOv2 player lock-on + 15s highlight windows.")
    parser.add_argument("video", type=Path, help="Input match video")
    parser.add_argument("--start", type=float, default=0.0, help="Segment start in seconds")
    parser.add_argument("--duration", type=float, default=300.0, help="Segment duration in seconds (0 = full video)")
    parser.add_argument("--sample-fps", type=float, default=10.0, help="Analysis FPS")
    parser.add_argument("--batch-size", type=int, default=8, help="YOLO batch size for Metal GPU throughput")
    parser.add_argument("--max-clips", type=int, default=80, help="Max 15s clips to export")
    parser.add_argument("--model", type=Path, default=Path("outputs/bench/models/yolo11s.pt"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/player_windows_v3"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/player_windows_v3/pass1_cache.pkl"))
    parser.add_argument(
        "--click",
        action="append",
        default=[],
        help="Enrollment click as 'ts:x1,y1,x2,y2' (repeatable). Defaults to white-shirt test player.",
    )
    parser.add_argument(
        "--not-me",
        action="append",
        default=[],
        help="Optional explicit 'Not me' lookalike click as 'ts:x1,y1,x2,y2' (repeatable).",
    )
    parser.add_argument(
        "--segments-json",
        type=Path,
        default=None,
        help="Optional JSON file defining 1+ time-bounded KitSegments for mid-match kit/bib swaps.",
    )
    args = parser.parse_args()

    def _parse_clicks(raw_list: list[str]) -> list[tuple[float, tuple[int, int, int, int]]]:
        parsed: list[tuple[float, tuple[int, int, int, int]]] = []
        for raw in raw_list:
            ts_s, box_s = raw.split(":")
            x1, y1, x2, y2 = (int(v) for v in box_s.split(","))
            parsed.append((float(ts_s), (x1, y1, x2, y2)))
        return parsed

    def _load_segments(path: Path) -> list[KitSegment]:
        raw_segs = json.loads(path.read_text())
        out: list[KitSegment] = []
        for i, item in enumerate(raw_segs):
            pos = [(float(ts), tuple(int(v) for v in box)) for ts, box in item["positive_clicks"]]
            neg = [(float(ts), tuple(int(v) for v in box)) for ts, box in item.get("negative_clicks", [])]
            out.append(
                KitSegment(
                    segment_id=str(item.get("segment_id", f"seg_{i+1}")),
                    start_sec=float(item.get("start_sec", 0.0)),
                    end_sec=float(item.get("end_sec", 1e9)),
                    positive_clicks=pos,  # type: ignore[arg-type]
                    negative_clicks=neg,  # type: ignore[arg-type]
                )
            )
        return out

    detector = YOLO(str(args.model))
    encoder = DinoV2ReIDEncoder(device=args.device)

    if args.segments_json is not None:
        kit_segments = _load_segments(args.segments_json)
    else:
        if args.click:
            enroll_clicks = _parse_clicks(args.click)
        else:
            enroll_clicks = [
                (308.0, (323, 436, 367, 598)),
                (313.3, (755, 293, 910, 708)),
                (322.0, (637, 348, 730, 585)),
            ]
        not_me_clicks = _parse_clicks(args.not_me)
        kit_segments = [
            KitSegment(
                segment_id="full_match",
                start_sec=0.0,
                end_sec=1e9,
                positive_clicks=enroll_clicks,
                negative_clicks=not_me_clicks,
            )
        ]

    enrolled_per_segment: list[tuple[KitSegment, EnrolledTarget]] = []
    for seg in kit_segments:
        enrolled = enroll_target_from_clicks(
            args.video,
            detector,
            encoder,
            seg.positive_clicks,
            args.imgsz,
            args.device,
            not_me_clicks=seg.negative_clicks,
        )
        enrolled_per_segment.append((seg, enrolled))

    t_pass1 = time.perf_counter()
    if args.cache.exists():
        print(f"Loading cached Pass 1 tracklets + ball detections from {args.cache} ...")
        with args.cache.open("rb") as fh:
            cached = pickle.load(fh)
        timestamps = cached["timestamps"]
        per_frame_balls = cached["per_frame_balls"]
        tracklets = cached["tracklets"]
        frame_w = cached["frame_w"]
        video_duration_sec = cached["video_duration_sec"]
        pass1_sec = cached["pass1_sec"]
    else:
        timestamps = []
        per_frame_balls = []
        linker = TrackletLinker(max_lost=5, max_samples_per_track=12)
        video_duration_sec = 0.0
        frame_w = 1920

        idx = 0
        fidx = 0
        end_sec = (args.start + args.duration) if args.duration > 0 else (video_duration_sec + 1.0)
        batch_frames: list[tuple[float, np.ndarray]] = []
        last_log = time.perf_counter()

        def _flush_batch() -> None:
            nonlocal fidx, last_log
            if not batch_frames:
                return
            bgr_list = [b for _, b in batch_frames]
            results = detector.predict(
                bgr_list,
                imgsz=args.imgsz,
                classes=[PERSON_CLASS_ID, SPORTS_BALL_CLASS_ID],
                conf=0.15,
                device=args.device,
                verbose=False,
            )
            for (b_pts, b_bgr), res in zip(batch_frames, results):
                persons: list[PersonBox] = []
                ball_cands: list[BallDetection] = []

                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                    confs = res.boxes.conf.cpu().numpy()

                    ball_cands = filter_ball_candidates(xyxy, cls_ids, confs, SPORTS_BALL_CLASS_ID, 0.15, frame_w, frame_h)

                    for i in range(len(xyxy)):
                        if int(cls_ids[i]) != PERSON_CLASS_ID or float(confs[i]) < 0.35:
                            continue
                        x1, y1, x2, y2 = (int(v) for v in xyxy[i])
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame_w, x2), min(frame_h, y2)
                        if (y2 - y1) < 55 or (x2 - x1) < 16:
                            continue
                        persons.append(PersonBox(x1, y1, x2, y2, float(confs[i])))

                linker.update(fidx, b_bgr, persons)
                timestamps.append(b_pts)
                per_frame_balls.append(ball_cands)
                fidx += 1

            batch_frames.clear()
            now = time.perf_counter()
            if now - last_log >= 15.0 and timestamps:
                elapsed = now - t_pass1
                fps_now = fidx / max(elapsed, 1e-6)
                pct = 100.0 * (timestamps[-1] - args.start) / max(end_sec - args.start, 1.0)
                print(f"  [Pass 1] {pct:5.1f}% | t={fmt_mmss(timestamps[-1])} | {fidx} frames @ {fps_now:.1f} FPS", flush=True)
                last_log = now

        with av.open(str(args.video)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            src_fps = float(stream.average_rate) if stream.average_rate else 30.0
            video_duration_sec = float(container.duration) / av.time_base if container.duration else 3600.0
            frame_w = stream.codec_context.width
            frame_h = stream.codec_context.height
            step = max(1, int(round(src_fps / args.sample_fps))) if args.sample_fps < src_fps else 1
            end_sec = (args.start + args.duration) if args.duration > 0 else (video_duration_sec + 1.0)

            if args.start > 0:
                container.seek(int(args.start * av.time_base), any_frame=False, backward=True)

            for frame in container.decode(stream):
                pts = float(frame.pts * stream.time_base) if frame.pts is not None else (args.start + idx / src_fps)
                if pts < args.start:
                    continue
                if pts > end_sec:
                    break
                if idx % step != 0:
                    idx += 1
                    continue
                idx += 1

                batch_frames.append((pts, frame.to_ndarray(format="bgr24")))
                if len(batch_frames) >= args.batch_size:
                    _flush_batch()

            _flush_batch()

        pass1_sec = time.perf_counter() - t_pass1
        tracklets = linker.finalize()
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        with args.cache.open("wb") as fh:
            pickle.dump(
                {
                    "timestamps": timestamps,
                    "per_frame_balls": per_frame_balls,
                    "tracklets": tracklets,
                    "frame_w": frame_w,
                    "video_duration_sec": video_duration_sec,
                    "pass1_sec": pass1_sec,
                },
                fh,
            )

    t_pass2 = time.perf_counter()
    total_frames = len(timestamps)
    segment_outputs: list[tuple[list[PersonBox | None], list[float]]] = []
    segment_ids_per_frame: list[str] = ["default"] * total_frames
    decisions: list[TrackletDecision] = []

    for seg, enrolled in enrolled_per_segment:
        seg_tracklets = (
            slice_tracklets_to_time_range(tracklets, timestamps, seg.start_sec, seg.end_sec)
            if len(enrolled_per_segment) > 1 or seg.start_sec > 0.0 or seg.end_sec < video_duration_sec
            else tracklets
        )
        seg_boxes, seg_scores, seg_decs = score_and_select_target_tracklets(
            tracklets=seg_tracklets,
            enrolled=enrolled,
            encoder=encoder,
            total_frames=total_frames,
            timestamps=timestamps,
            enroll_clicks=seg.positive_clicks,
            segment_id=seg.segment_id,
            not_me_clicks=seg.negative_clicks,
        )
        segment_outputs.append((seg_boxes, seg_scores))
        decisions.extend(seg_decs)
        for i, b in enumerate(seg_boxes):
            if b is not None:
                segment_ids_per_frame[i] = seg.segment_id

    target_boxes, target_scores = stitch_segment_tracks(total_frames, segment_outputs)
    tracked_balls = track_and_interpolate_ball(per_frame_balls, frame_w=frame_w, max_gap_frames=5)
    pass2_sec = time.perf_counter() - t_pass2

    # Reconstruct per-frame person lists directly from Pass-1 tracklets for closest-player gating.
    all_persons_per_frame: list[list[PersonBox]] = [[] for _ in range(len(timestamps))]
    for tr in tracklets:
        for fidx, pbox in tr.observations:
            if 0 <= fidx < len(timestamps):
                all_persons_per_frame[fidx].append(pbox)

    windows, peak_indices = extract_involvement_windows(
        timestamps=timestamps,
        target_boxes=target_boxes,
        target_scores=target_scores,
        tracked_balls=tracked_balls,
        all_persons_per_frame=all_persons_per_frame,
        segment_ids_per_frame=segment_ids_per_frame,
        proximity_ratio=0.65,
        min_burst_frames=3,
        merge_gap_sec=8.0,
        window_sec=15.0,
        video_duration_sec=video_duration_sec,
    )
    enrolled_by_seg = {seg.segment_id: enr for seg, enr in enrolled_per_segment}
    windows, peak_indices = filter_drifted_window_peaks(
        args.video, windows, peak_indices, timestamps, target_boxes, enrolled_by_seg
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.out_dir / "lookalike_audit.jpg"
    contact_sheet_path = args.out_dir / "contact_sheet.jpg"
    render_lookalike_audit(decisions, audit_path)
    render_contact_sheet(
        args.video, timestamps, peak_indices, windows, target_boxes, tracked_balls, contact_sheet_path
    )
    export_annotated_window_clips(
        args.video, windows, timestamps, target_boxes, tracked_balls, args.out_dir, max_clips=args.max_clips
    )

    n = len(timestamps)
    covered_sec = max(0.1, timestamps[-1] - timestamps[0]) if n > 1 else args.duration
    analysis_sec = pass1_sec + pass2_sec
    target_locked_frames = sum(1 for b in target_boxes if b is not None)
    ball_tracked_frames = sum(1 for b in tracked_balls if b is not None)

    accepted_decs = [d for d in decisions if d.accepted]
    rejected_decs = [d for d in decisions if not d.accepted]

    summary: dict[str, Any] = {
        "segment": {
            "start_sec": args.start,
            "duration_sec": round(covered_sec, 1),
            "frames_analyzed": n,
            "sample_fps": args.sample_fps,
        },
        "performance": {
            "pass1_detect_and_link_sec": round(pass1_sec, 2),
            "pass2_dinov2_reid_sec": round(pass2_sec, 2),
            "analysis_total_sec": round(analysis_sec, 2),
            "end_to_end_fps": round(n / max(analysis_sec, 1e-6), 2),
            "est_35m_min": round(((35 * 60) / covered_sec) * analysis_sec / 60.0, 2),
            "est_90m_min": round(((90 * 60) / covered_sec) * analysis_sec / 60.0, 2),
        },
        "tracklet_audit": {
            "total_tracklets_built": len(tracklets),
            "segments": [
                {
                    "segment_id": seg.segment_id,
                    "start_sec": seg.start_sec,
                    "end_sec": min(seg.end_sec, round(video_duration_sec, 1)),
                    "part_weights": {name: round(float(w), 3) for name, w in zip(ZONE_NAMES, enr.part_weights)},
                }
                for seg, enr in enrolled_per_segment
            ],
            "passed_torso_gate": len(decisions),
            "accepted_target_tracklets": len(accepted_decs),
            "rejected_lookalike_tracklets": len(rejected_decs),
            "audit_image": str(audit_path),
        },
        "tracking_coverage": {
            "target_locked_frames": target_locked_frames,
            "target_locked_pct": round(100.0 * target_locked_frames / max(n, 1), 1),
            "ball_tracked_frames": ball_tracked_frames,
            "ball_tracked_pct": round(100.0 * ball_tracked_frames / max(n, 1), 1),
        },
        "windows_found": len(windows),
        "contact_sheet": str(contact_sheet_path),
        "windows": [asdict(w) for w in windows],
    }

    report_path = args.out_dir / "windows.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
