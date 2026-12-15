"""Benchmark player + ball detection and ByteTrack stability on amateur football footage.

Compares Apple Silicon inference backends (PyTorch MPS vs. Core ML FP16) and input resolutions
(e.g. 640 vs. 1280) to measure real FPS, peak RAM, ball detection recall, and track ID churn.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import psutil
from ultralytics import YOLO

# COCO class IDs used by standard Ultralytics pretrained weights.
PERSON_CLASS_ID = 0
SPORTS_BALL_CLASS_ID = 32


@dataclass
class RunMetrics:
    backend: str
    model: str
    imgsz: int
    sample_fps: float
    frames_processed: int
    video_seconds_covered: float
    load_and_export_sec: float
    total_elapsed_sec: float
    inference_only_sec: float
    end_to_end_fps: float
    inference_only_fps: float
    est_35m_minutes: float
    est_90m_minutes: float
    avg_players_per_frame: float
    unique_player_track_ids: int
    ball_detected_frames: int
    ball_detection_rate_pct: float
    median_ball_px: float | None
    peak_rss_mb: float
    preview_video: str | None


def load_model(model_name: str, backend: str, imgsz: int, models_dir: Path) -> tuple[YOLO, str | None, float]:
    """Load or export the requested model for either PyTorch MPS or Core ML FP16.

    Returns ``(model, device_arg, load_elapsed_sec)``. Core ML models manage their own Apple
    Silicon compute device (ANE/GPU/CPU), so ``device_arg`` is ``None`` for Core ML.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    pt_path = models_dir / model_name
    base_model = YOLO(str(pt_path))

    if backend == "mps":
        return base_model, "mps", time.perf_counter() - t0

    if backend == "coreml":
        stem = Path(model_name).stem
        mlpackage_path = models_dir / f"{stem}_imgsz{imgsz}_fp16.mlpackage"
        if not mlpackage_path.exists():
            exported = Path(
                base_model.export(
                    format="coreml",
                    imgsz=imgsz,
                    half=True,
                    nms=True,
                )
            )
            exported.rename(mlpackage_path)
        coreml_model = YOLO(str(mlpackage_path), task="detect")
        return coreml_model, None, time.perf_counter() - t0

    raise ValueError(f"Unsupported backend: {backend}")


def draw_annotations(
    frame: np.ndarray,
    player_boxes: list[tuple[int, int, int, int, int | None, float]],
    ball_boxes: list[tuple[int, int, int, int, float]],
    hud_lines: list[str],
) -> np.ndarray:
    """Render player tracking boxes, ball markers, and a compact diagnostic HUD."""
    annotated = frame.copy()

    for x1, y1, x2, y2, track_id, conf in player_boxes:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 220, 120), 2)
        label = f"#{track_id}" if track_id is not None else f"{conf:.2f}"
        cv2.putText(
            annotated,
            label,
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 220, 120),
            2,
            cv2.LINE_AA,
        )

    for x1, y1, x2, y2, conf in ball_boxes:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        radius = max(12, max(x2 - x1, y2 - y1))
        cv2.circle(annotated, (cx, cy), radius, (0, 215, 255), 3)
        cv2.putText(
            annotated,
            f"BALL {conf:.2f}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )

    # Translucent HUD banner so metrics remain legible over pitch grass or sky.
    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (470, 24 + 26 * len(hud_lines)), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, annotated, 0.35, 0, annotated)
    for idx, line in enumerate(hud_lines):
        cv2.putText(
            annotated,
            line,
            (20, 34 + idx * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    return annotated


def run_benchmark(
    video_path: Path,
    backend: str,
    model_name: str,
    imgsz: int,
    start_sec: float,
    duration_sec: float,
    sample_fps: float,
    conf_player: float,
    conf_ball: float,
    models_dir: Path,
    preview_path: Path | None,
    preview_seconds: float,
) -> RunMetrics:
    """Run one detection + ByteTrack benchmark pass over a slice of the video."""
    model, device_arg, load_sec = load_model(model_name, backend, imgsz, models_dir)
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    # Warm up the runtime with a dummy frame so compile/JIT latency doesn't skew per-frame FPS.
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    predict_kwargs: dict[str, Any] = {
        "imgsz": imgsz,
        "classes": [PERSON_CLASS_ID, SPORTS_BALL_CLASS_ID],
        "conf": min(conf_player, conf_ball),
        "verbose": False,
        "tracker": "bytetrack.yaml",
        "persist": True,
    }
    if device_arg is not None:
        predict_kwargs["device"] = device_arg
    _ = model.track(dummy, **predict_kwargs)

    # Reset tracker state before actual video pass.
    if getattr(model, "predictor", None) is not None and getattr(model.predictor, "trackers", None):
        for tracker in model.predictor.trackers:
            tracker.reset()

    player_counts: list[int] = []
    unique_track_ids: set[int] = set()
    ball_detected_frames = 0
    ball_sizes_px: list[float] = []
    frames_processed = 0
    inference_only_sec = 0.0

    writer: cv2.VideoWriter | None = None
    preview_frame_limit = int(preview_seconds * sample_fps)

    t_total_start = time.perf_counter()

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        src_fps = float(stream.average_rate) if stream.average_rate else 30.0
        step = max(1, int(round(src_fps / sample_fps))) if sample_fps < src_fps else 1
        effective_fps = src_fps / step

        if start_sec > 0:
            container.seek(int(start_sec * av.time_base), any_frame=False, backward=True)

        frame_idx = 0
        end_sec = start_sec + duration_sec
        first_pts_sec: float | None = None
        last_pts_sec: float = start_sec

        for frame in container.decode(stream):
            pts_sec = float(frame.pts * stream.time_base) if frame.pts is not None else (start_sec + frame_idx / src_fps)
            if pts_sec < start_sec:
                continue
            if pts_sec > end_sec:
                break

            if first_pts_sec is None:
                first_pts_sec = pts_sec
            last_pts_sec = pts_sec

            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            bgr = frame.to_ndarray(format="bgr24")

            t_inf = time.perf_counter()
            results = model.track(bgr, **predict_kwargs)
            inference_only_sec += time.perf_counter() - t_inf

            result = results[0]
            boxes = result.boxes
            player_boxes: list[tuple[int, int, int, int, int | None, float]] = []
            ball_boxes: list[tuple[int, int, int, int, float]] = []

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

                for i in range(len(xyxy)):
                    x1, y1, x2, y2 = (int(v) for v in xyxy[i])
                    c = int(cls_ids[i])
                    conf = float(confs[i])
                    if c == PERSON_CLASS_ID and conf >= conf_player:
                        tid = int(ids[i]) if ids is not None else None
                        if tid is not None:
                            unique_track_ids.add(tid)
                        player_boxes.append((x1, y1, x2, y2, tid, conf))
                    elif c == SPORTS_BALL_CLASS_ID and conf >= conf_ball:
                        ball_boxes.append((x1, y1, x2, y2, conf))
                        ball_sizes_px.append(max(x2 - x1, y2 - y1))

            player_counts.append(len(player_boxes))
            if ball_boxes:
                ball_detected_frames += 1

            frames_processed += 1

            if frames_processed % 30 == 0:
                peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

            if preview_path is not None and frames_processed <= preview_frame_limit:
                if writer is None:
                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                    out_h, out_w = bgr.shape[:2]
                    # Cap preview video at 1280px wide to keep disk I/O light during benchmarking.
                    scale = min(1.0, 1280.0 / out_w)
                    pw, ph = int(out_w * scale), int(out_h * scale)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(preview_path), fourcc, effective_fps, (pw, ph))
                annotated = draw_annotations(
                    bgr,
                    player_boxes,
                    ball_boxes,
                    [
                        f"{backend.upper()} | {model_name} @ {imgsz}px | t={pts_sec:.1f}s",
                        f"Players: {len(player_boxes)} (unique IDs: {len(unique_track_ids)}) | Ball: {'YES' if ball_boxes else 'no'}",
                    ],
                )
                if annotated.shape[1] > 1280:
                    scale = 1280.0 / annotated.shape[1]
                    annotated = cv2.resize(
                        annotated,
                        (int(annotated.shape[1] * scale), int(annotated.shape[0] * scale)),
                    )
                writer.write(annotated)

    if writer is not None:
        writer.release()

    total_elapsed_sec = time.perf_counter() - t_total_start
    peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
    covered_sec = max(0.1, (last_pts_sec - first_pts_sec) if first_pts_sec is not None else duration_sec)

    e2e_fps = frames_processed / max(total_elapsed_sec, 1e-6)
    inf_fps = frames_processed / max(inference_only_sec, 1e-6)

    # Scale directly from observed wall-clock speed on the sample slice.
    est_35m_min = ((35 * 60) / covered_sec) * total_elapsed_sec / 60.0
    est_90m_min = ((90 * 60) / covered_sec) * total_elapsed_sec / 60.0

    return RunMetrics(
        backend=backend,
        model=model_name,
        imgsz=imgsz,
        sample_fps=round(effective_fps, 2),
        frames_processed=frames_processed,
        video_seconds_covered=round(covered_sec, 2),
        load_and_export_sec=round(load_sec, 2),
        total_elapsed_sec=round(total_elapsed_sec, 2),
        inference_only_sec=round(inference_only_sec, 2),
        end_to_end_fps=round(e2e_fps, 2),
        inference_only_fps=round(inf_fps, 2),
        est_35m_minutes=round(est_35m_min, 2),
        est_90m_minutes=round(est_90m_min, 2),
        avg_players_per_frame=round(statistics.mean(player_counts), 2) if player_counts else 0.0,
        unique_player_track_ids=len(unique_track_ids),
        ball_detected_frames=ball_detected_frames,
        ball_detection_rate_pct=round(100.0 * ball_detected_frames / max(frames_processed, 1), 1),
        median_ball_px=round(statistics.median(ball_sizes_px), 1) if ball_sizes_px else None,
        peak_rss_mb=round(peak_rss_mb, 1),
        preview_video=str(preview_path) if preview_path and preview_path.exists() else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark player + ball tracking on M2 Pro.")
    parser.add_argument("video", type=Path, help="Path to match video")
    parser.add_argument("--start", type=float, default=180.0, help="Start offset in seconds")
    parser.add_argument("--duration", type=float, default=45.0, help="Benchmark window duration in seconds")
    parser.add_argument("--sample-fps", type=float, default=15.0, help="Target analysis FPS")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Ultralytics weights name")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["mps", "coreml"],
        choices=["mps", "coreml"],
        help="Inference backends to compare",
    )
    parser.add_argument(
        "--imgsz-list",
        nargs="+",
        type=int,
        default=[640, 1280],
        help="Input resolutions to test (e.g. 640 1280)",
    )
    parser.add_argument("--conf-player", type=float, default=0.30, help="Player confidence threshold")
    parser.add_argument("--conf-ball", type=float, default=0.15, help="Ball confidence threshold")
    parser.add_argument("--preview-seconds", type=float, default=15.0, help="Annotated preview length")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/bench"), help="Output directory")
    args = parser.parse_args()

    if not args.video.exists():
        raise SystemExit(f"Video file not found: {args.video}")

    models_dir = args.out_dir / "models"
    results: list[dict[str, Any]] = []

    for imgsz in args.imgsz_list:
        for backend in args.backends:
            preview_path = args.out_dir / f"preview_{backend}_{Path(args.model).stem}_{imgsz}.mp4"
            print(f"\n>>> Running backend={backend} model={args.model} imgsz={imgsz} ...")
            metrics = run_benchmark(
                video_path=args.video,
                backend=backend,
                model_name=args.model,
                imgsz=imgsz,
                start_sec=args.start,
                duration_sec=args.duration,
                sample_fps=args.sample_fps,
                conf_player=args.conf_player,
                conf_ball=args.conf_ball,
                models_dir=models_dir,
                preview_path=preview_path,
                preview_seconds=args.preview_seconds,
            )
            results.append(asdict(metrics))
            print(json.dumps(asdict(metrics), indent=2))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "tracking_benchmark.json"
    report_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full benchmark report to {report_path}")


if __name__ == "__main__":
    main()
