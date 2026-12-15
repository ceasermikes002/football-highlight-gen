"""Benchmark football-tuned ball detectors, tiling, and trajectory tracking on M2 Pro.

Evaluates raw recall, physics-gated trajectory coverage, longest continuous lock, speed, and
visual accuracy on known check frames where generic COCO yolo11n failed.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from ultralytics import YOLO

# Ground-truth frames (0-indexed within our 15 FPS t=300..345s slice) where we visually confirmed
# a clear ball on the pitch and generic COCO yolo11n missed all three.
CHECK_FRAME_INDICES = (30, 120, 200)


@dataclass
class BallDetection:
    cx: float
    cy: float
    w: float
    h: float
    conf: float

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return (
            int(round(self.cx - self.w / 2)),
            int(round(self.cy - self.h / 2)),
            int(round(self.cx + self.w / 2)),
            int(round(self.cy + self.h / 2)),
        )


@dataclass
class BallBenchResult:
    label: str
    model_path: str
    ball_class_name: str
    imgsz: int
    tiles: str
    conf_thresh: float
    frames_processed: int
    inference_fps: float
    end_to_end_fps: float
    est_35m_min: float
    est_90m_min: float
    raw_detected_frames: int
    raw_detection_rate_pct: float
    tracked_frames: int
    tracked_coverage_pct: float
    longest_lock_frames: int
    longest_lock_sec: float
    median_ball_px: float | None
    avg_conf: float | None
    check_frames_hit: dict[str, bool]
    preview_video: str | None


def resolve_ball_class(model: YOLO) -> tuple[int, str]:
    """Identify which class index corresponds to the football in a given YOLO checkpoint."""
    names: dict[int, str] = model.names  # type: ignore[assignment]
    if len(names) == 1:
        idx = next(iter(names.keys()))
        return int(idx), str(names[idx])

    for idx, name in names.items():
        low = str(name).lower()
        if "ball" in low:
            return int(idx), str(name)

    raise ValueError(f"Could not find a ball class in model names: {names}")


def filter_ball_candidates(
    xyxy: np.ndarray,
    cls_ids: np.ndarray,
    confs: np.ndarray,
    ball_cls_id: int,
    conf_thresh: float,
    frame_w: int,
    frame_h: int,
) -> list[BallDetection]:
    """Keep geometrically plausible football boxes (rejects huge false positives or thin lines)."""
    max_ball_px = frame_w * 0.045  # ~86px at 1080p; a football is typically 10-45px.
    min_ball_px = 4.0
    candidates: list[BallDetection] = []

    for i in range(len(xyxy)):
        if int(cls_ids[i]) != ball_cls_id:
            continue
        conf = float(confs[i])
        if conf < conf_thresh:
            continue
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        w, h = x2 - x1, y2 - y1
        if w < min_ball_px or h < min_ball_px or w > max_ball_px or h > max_ball_px:
            continue
        aspect = max(w / max(h, 1e-3), h / max(w, 1e-3))
        if aspect > 2.2:
            continue
        # Ignore the top sky/fence band above the pitch horizon (top 18% of frame).
        cy = (y1 + y2) / 2.0
        if cy < frame_h * 0.18:
            continue
        candidates.append(BallDetection(cx=(x1 + x2) / 2.0, cy=cy, w=w, h=h, conf=conf))

    candidates.sort(key=lambda d: d.conf, reverse=True)
    return candidates


def compute_tile_boxes(w: int, h: int, grid: str, overlap: float = 0.12) -> list[tuple[int, int, int, int]]:
    """Compute overlapping (x1, y1, x2, y2) crop boxes for tiled small-object inference."""
    if grid == "1x1":
        return [(0, 0, w, h)]
    cols, rows = (int(p) for p in grid.lower().split("x"))
    tile_w = int(math.ceil(w / cols * (1.0 + overlap)))
    tile_h = int(math.ceil(h / rows * (1.0 + overlap)))
    boxes: list[tuple[int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            x1 = 0 if cols == 1 else int(round(c * (w - tile_w) / (cols - 1)))
            y1 = 0 if rows == 1 else int(round(r * (h - tile_h) / (rows - 1)))
            boxes.append((max(0, x1), max(0, y1), min(w, x1 + tile_w), min(h, y1 + tile_h)))
    return boxes


def detect_ball_in_frame(
    model: YOLO,
    bgr: np.ndarray,
    ball_cls_id: int,
    imgsz: int,
    conf_thresh: float,
    tiles: str,
    device: str,
) -> list[BallDetection]:
    """Run full-frame or tiled inference and merge ball detections back into full-frame coords."""
    h, w = bgr.shape[:2]
    tile_boxes = compute_tile_boxes(w, h, tiles)

    if len(tile_boxes) == 1:
        res = model.predict(
            bgr,
            imgsz=imgsz,
            classes=[ball_cls_id],
            conf=conf_thresh,
            device=device,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        return filter_ball_candidates(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
            res.boxes.conf.cpu().numpy(),
            ball_cls_id,
            conf_thresh,
            w,
            h,
        )

    crops = [bgr[y1:y2, x1:x2] for (x1, y1, x2, y2) in tile_boxes]
    results = model.predict(
        crops,
        imgsz=imgsz,
        classes=[ball_cls_id],
        conf=conf_thresh,
        device=device,
        verbose=False,
    )

    merged: list[BallDetection] = []
    for (ox, oy, _, _), res in zip(tile_boxes, results):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        xyxy[:, [0, 2]] += ox
        xyxy[:, [1, 3]] += oy
        merged.extend(
            filter_ball_candidates(
                xyxy,
                res.boxes.cls.cpu().numpy().astype(int),
                res.boxes.conf.cpu().numpy(),
                ball_cls_id,
                conf_thresh,
                w,
                h,
            )
        )

    # Deduplicate overlapping detections from tile borders by simple center-distance NMS.
    deduped: list[BallDetection] = []
    for cand in sorted(merged, key=lambda d: d.conf, reverse=True):
        if all(math.hypot(cand.cx - kept.cx, cand.cy - kept.cy) > 18.0 for kept in deduped):
            deduped.append(cand)
    return deduped


def track_and_interpolate_ball(
    per_frame_candidates: list[list[BallDetection]],
    frame_w: int,
    max_gap_frames: int = 5,
) -> list[tuple[float, float, float, bool] | None]:
    """Physics-gated single-ball tracker with short occlusion interpolation.

    Returns a list aligned with ``per_frame_candidates`` where each item is either
    ``(cx, cy, radius, is_interpolated)`` or ``None``.

    Why gating matters: amateur pitches often have a second ball on an adjacent pitch or a bright
    white boot. Preferring detections consistent with the current ball velocity prevents wild
    jumps while still allowing fast re-acquisition when the camera pans or the ball is kicked hard.
    """
    max_step_px = frame_w * 0.14  # ~270px per frame at 15 FPS covers fast shots + camera pans.
    n = len(per_frame_candidates)
    raw_track: list[BallDetection | None] = [None] * n

    last_pos: tuple[float, float] | None = None
    vel: tuple[float, float] = (0.0, 0.0)
    missed = 0

    for i, cands in enumerate(per_frame_candidates):
        if not cands:
            missed += 1
            if missed > max_gap_frames:
                last_pos = None
                vel = (0.0, 0.0)
            continue

        chosen: BallDetection | None = None
        if last_pos is None:
            # Re-acquire with the highest-confidence candidate.
            chosen = cands[0]
        else:
            pred_x = last_pos[0] + vel[0] * min(missed + 1, 3)
            pred_y = last_pos[1] + vel[1] * min(missed + 1, 3)
            gate = max_step_px * (1.0 + 0.35 * missed)

            # Score candidates by proximity to predicted trajectory + confidence.
            in_gate = [
                (math.hypot(c.cx - pred_x, c.cy - pred_y), c)
                for c in cands
                if math.hypot(c.cx - pred_x, c.cy - pred_y) <= gate
            ]
            if in_gate:
                in_gate.sort(key=lambda pair: pair[0] - 80.0 * pair[1].conf)
                chosen = in_gate[0][1]
            elif cands[0].conf >= 0.45 and missed >= 2:
                # High-confidence re-lock after a rapid camera pan or long kick.
                chosen = cands[0]

        if chosen is not None:
            if last_pos is not None and missed <= 2:
                dt = missed + 1
                new_vx = (chosen.cx - last_pos[0]) / dt
                new_vy = (chosen.cy - last_pos[1]) / dt
                vel = (0.6 * new_vx + 0.4 * vel[0], 0.6 * new_vy + 0.4 * vel[1])
            else:
                vel = (0.0, 0.0)
            last_pos = (chosen.cx, chosen.cy)
            missed = 0
            raw_track[i] = chosen
        else:
            missed += 1

    # Bridge short gaps (<= max_gap_frames) between two confirmed detections via linear interp.
    output: list[tuple[float, float, float, bool] | None] = [
        (d.cx, d.cy, max(d.w, d.h) / 2.0, False) if d is not None else None for d in raw_track
    ]

    last_confirmed_idx: int | None = None
    for i in range(n):
        if raw_track[i] is not None:
            if last_confirmed_idx is not None:
                gap = i - last_confirmed_idx - 1
                if 0 < gap <= max_gap_frames:
                    d0 = raw_track[last_confirmed_idx]
                    d1 = raw_track[i]
                    assert d0 is not None and d1 is not None
                    if math.hypot(d1.cx - d0.cx, d1.cy - d0.cy) <= max_step_px * (gap + 1):
                        for step in range(1, gap + 1):
                            alpha = step / (gap + 1)
                            ix = d0.cx + alpha * (d1.cx - d0.cx)
                            iy = d0.cy + alpha * (d1.cy - d0.cy)
                            ir = (max(d0.w, d0.h) + max(d1.w, d1.h)) / 4.0
                            output[last_confirmed_idx + step] = (ix, iy, ir, True)
            last_confirmed_idx = i

    return output


def longest_true_run(flags: list[bool]) -> int:
    best = cur = 0
    for f in flags:
        if f:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def decode_slice(video_path: Path, start_sec: float, duration_sec: float, sample_fps: float) -> tuple[list[tuple[float, np.ndarray]], float]:
    """Decode the benchmark slice once into memory so every model sees identical frames."""
    frames: list[tuple[float, np.ndarray]] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        src_fps = float(stream.average_rate) if stream.average_rate else 30.0
        step = max(1, int(round(src_fps / sample_fps))) if sample_fps < src_fps else 1
        effective_fps = src_fps / step

        if start_sec > 0:
            container.seek(int(start_sec * av.time_base), any_frame=False, backward=True)

        idx = 0
        end_sec = start_sec + duration_sec
        for frame in container.decode(stream):
            pts_sec = float(frame.pts * stream.time_base) if frame.pts is not None else (start_sec + idx / src_fps)
            if pts_sec < start_sec:
                continue
            if pts_sec > end_sec:
                break
            if idx % step == 0:
                frames.append((pts_sec, frame.to_ndarray(format="bgr24")))
            idx += 1

    return frames, effective_fps


def evaluate_model(
    label: str,
    model_path: Path,
    frames: list[tuple[float, np.ndarray]],
    effective_fps: float,
    imgsz: int,
    tiles: str,
    conf_thresh: float,
    device: str,
    out_dir: Path,
    write_preview: bool,
) -> BallBenchResult:
    """Run one ball detector configuration across pre-decoded frames and collect full metrics."""
    model = YOLO(str(model_path))
    ball_cls_id, ball_cls_name = resolve_ball_class(model)

    # Warmup pass so Metal shader compilation does not skew FPS.
    _ = detect_ball_in_frame(model, frames[0][1], ball_cls_id, imgsz, conf_thresh, tiles, device)

    frame_h, frame_w = frames[0][1].shape[:2]
    per_frame_cands: list[list[BallDetection]] = []
    ball_sizes: list[float] = []
    confs: list[float] = []

    t0 = time.perf_counter()
    for _, bgr in frames:
        cands = detect_ball_in_frame(model, bgr, ball_cls_id, imgsz, conf_thresh, tiles, device)
        per_frame_cands.append(cands)
        if cands:
            top = cands[0]
            ball_sizes.append(max(top.w, top.h))
            confs.append(top.conf)
    inf_sec = time.perf_counter() - t0

    tracked = track_and_interpolate_ball(per_frame_cands, frame_w=frame_w, max_gap_frames=5)
    e2e_sec = time.perf_counter() - t0

    n = len(frames)
    raw_hits = sum(1 for c in per_frame_cands if c)
    tracked_hits = sum(1 for t in tracked if t is not None)
    longest = longest_true_run([t is not None for t in tracked])

    covered_sec = max(0.1, frames[-1][0] - frames[0][0]) if n > 1 else 1.0
    inf_fps = n / max(inf_sec, 1e-6)
    e2e_fps = n / max(e2e_sec, 1e-6)
    est_35m = ((35 * 60) / covered_sec) * inf_sec / 60.0
    est_90m = ((90 * 60) / covered_sec) * inf_sec / 60.0

    check_hits = {
        f"frame_{idx}": (idx < n and tracked[idx] is not None) for idx in CHECK_FRAME_INDICES
    }

    # Save annotated check frames for visual verification.
    checks_dir = out_dir / "check_frames" / label
    checks_dir.mkdir(parents=True, exist_ok=True)
    for idx in CHECK_FRAME_INDICES:
        if idx >= n:
            continue
        pts_sec, bgr = frames[idx]
        vis = bgr.copy()
        for c in per_frame_cands[idx]:
            x1, y1, x2, y2 = c.xyxy
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 215, 255), 2)
            cv2.putText(
                vis,
                f"{c.conf:.2f}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 215, 255),
                2,
                cv2.LINE_AA,
            )
        tr = tracked[idx]
        if tr is not None:
            cx, cy, rad, is_interp = tr
            color = (255, 160, 0) if is_interp else (0, 255, 80)
            cv2.circle(vis, (int(cx), int(cy)), max(16, int(rad * 1.6)), color, 3)
        cv2.putText(
            vis,
            f"{label} | t={pts_sec:.1f}s | raw={len(per_frame_cands[idx])} | tracked={'YES' if tr else 'NO'}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(checks_dir / f"check_{idx}.jpg"), cv2.resize(vis, (1280, 720)))

    preview_path: Path | None = None
    if write_preview:
        preview_path = out_dir / f"preview_ball_{label}.mp4"
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(preview_path), fourcc, effective_fps, (1280, 720))
        trail: deque[tuple[int, int]] = deque(maxlen=12)
        preview_limit = min(n, int(20 * effective_fps))

        for i in range(preview_limit):
            pts_sec, bgr = frames[i]
            vis = bgr.copy()
            tr = tracked[i]
            if tr is not None:
                cx, cy, rad, is_interp = tr
                trail.append((int(cx), int(cy)))
                color = (255, 160, 0) if is_interp else (0, 255, 80)
                cv2.circle(vis, (int(cx), int(cy)), max(16, int(rad * 1.8)), color, 3)
            else:
                if trail:
                    trail.popleft()

            pts = list(trail)
            for j in range(1, len(pts)):
                thickness = max(1, int(4 * j / len(pts)))
                cv2.line(vis, pts[j - 1], pts[j], (0, 215, 255), thickness, cv2.LINE_AA)

            cv2.putText(
                vis,
                f"{label} | t={pts_sec:.1f}s | lock={'INTERP' if (tr and tr[3]) else ('LOCK' if tr else 'LOST')}",
                (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(cv2.resize(vis, (1280, 720)))
        writer.release()

    return BallBenchResult(
        label=label,
        model_path=str(model_path),
        ball_class_name=ball_cls_name,
        imgsz=imgsz,
        tiles=tiles,
        conf_thresh=conf_thresh,
        frames_processed=n,
        inference_fps=round(inf_fps, 2),
        end_to_end_fps=round(e2e_fps, 2),
        est_35m_min=round(est_35m, 2),
        est_90m_min=round(est_90m, 2),
        raw_detected_frames=raw_hits,
        raw_detection_rate_pct=round(100.0 * raw_hits / max(n, 1), 1),
        tracked_frames=tracked_hits,
        tracked_coverage_pct=round(100.0 * tracked_hits / max(n, 1), 1),
        longest_lock_frames=longest,
        longest_lock_sec=round(longest / max(effective_fps, 1e-6), 2),
        median_ball_px=round(statistics.median(ball_sizes), 1) if ball_sizes else None,
        avg_conf=round(statistics.mean(confs), 3) if confs else None,
        check_frames_hit=check_hits,
        preview_video=str(preview_path) if preview_path else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake-off of football ball detectors on M2 Pro.")
    parser.add_argument("video", type=Path, help="Input match video")
    parser.add_argument("--start", type=float, default=300.0, help="Start offset in seconds")
    parser.add_argument("--duration", type=float, default=45.0, help="Slice duration in seconds")
    parser.add_argument("--sample-fps", type=float, default=15.0, help="Sample FPS")
    parser.add_argument("--conf", type=float, default=0.20, help="Ball confidence threshold")
    parser.add_argument("--device", type=str, default="mps", help="Inference device")
    parser.add_argument("--models-dir", type=Path, default=Path("outputs/bench/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ball_bench"))
    args = parser.parse_args()

    print(f"Decoding {args.duration}s slice from {args.video} starting at t={args.start}s ...")
    frames, eff_fps = decode_slice(args.video, args.start, args.duration, args.sample_fps)
    print(f"Decoded {len(frames)} frames at {eff_fps:.2f} FPS.")

    configs: list[tuple[str, str, int, str]] = [
        ("yolo11n_1280", "yolo11n.pt", 1280, "1x1"),
        ("yolo11n_640_2x1", "yolo11n.pt", 640, "2x1"),
        ("yolo11s_960", "yolo11s.pt", 960, "1x1"),
        ("yolo11s_1280", "yolo11s.pt", 1280, "1x1"),
        ("yolo11s_640_2x1", "yolo11s.pt", 640, "2x1"),
        ("yolo11m_1280", "yolo11m.pt", 1280, "1x1"),
    ]

    results: list[dict[str, Any]] = []
    for label, filename, imgsz, tiles in configs:
        model_path = args.models_dir / filename
        if not model_path.exists():
            print(f"[skip] missing {model_path}")
            continue
        print(f"\n>>> Benchmarking {label} ({filename}, imgsz={imgsz}, tiles={tiles}) ...")
        try:
            res = evaluate_model(
                label=label,
                model_path=model_path,
                frames=frames,
                effective_fps=eff_fps,
                imgsz=imgsz,
                tiles=tiles,
                conf_thresh=args.conf,
                device=args.device,
                out_dir=args.out_dir,
                write_preview=True,
            )
            results.append(asdict(res))
            print(json.dumps(asdict(res), indent=2))
        except Exception as exc:
            print(f"  ERROR running {label}: {exc}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "ball_benchmark.json"
    report_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved ball bake-off report to {report_path}")


if __name__ == "__main__":
    main()
