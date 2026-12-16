"""Unified NDJSON ML worker CLI invoked by the Tauri/Rust desktop backend.

Every message written to ``stdout`` is a single JSON object (NDJSON). Diagnostic logs,
warnings, and third-party prints are routed to ``stderr`` so the parent process can parse
progress and results deterministically without port management.

Subcommands:
  - ``inspect``      Probe video metadata (duration, resolution, FPS, codec, file size).
  - ``detect-frame`` Detect player bounding boxes on a single timestamp for click-to-select UI.
  - ``index``        Stage 1a Pass 1: single-pass YOLO11s player+ball tracking -> ``pass1_cache.pkl``.
  - ``match``        Stage 1b Pass 2: multi-segment DINOv2 Re-ID + 15s involvement windows (+ clips).
  - ``classify``     Stage 2: Gemini native-video classification with automatic fallback + guardrails.
  - ``export-reel``  Compile selected 15s highlight windows into a single H.264 MP4 reel via PyAV.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pickle
import re
import shutil
import sys
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from google import genai
from ultralytics import YOLO

# Ensure sibling modules in ml/ import cleanly regardless of caller CWD.
_ML_DIR = Path(__file__).resolve().parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from bench_ball import BallDetection, filter_ball_candidates, track_and_interpolate_ball
from classify_gemini import VerifiedClipResult, _load_local_env, classify_clip_with_gemini
from find_player_windows import (
    PERSON_CLASS_ID,
    SPORTS_BALL_CLASS_ID,
    HighlightWindow,
    enroll_target_from_clicks,
    extract_involvement_windows,
    filter_drifted_window_peaks,
    fmt_mmss,
)
from reid import (
    DinoV2ReIDEncoder,
    EnrolledTarget,
    KitSegment,
    PersonBox,
    TrackletDecision,
    TrackletLinker,
    score_and_select_target_tracklets,
    slice_tracklets_to_time_range,
    stitch_segment_tracks,
)

# Dedicated reference to the real stdout stream so library print() calls redirected to
# stderr can never corrupt the NDJSON stream parsed by the Rust backend.
_NDJSON_STREAM = sys.stdout
DEFAULT_MODEL_PATH = _ML_DIR.parent / "outputs" / "bench" / "models" / "yolo11s.pt"


def emit(event: dict[str, Any]) -> None:
    """Write a single NDJSON event line to stdout and flush immediately."""
    _NDJSON_STREAM.write(json.dumps(event, ensure_ascii=False) + "\n")
    _NDJSON_STREAM.flush()


def log_detail(stage: str, message: str, level: str = "info") -> None:
    """Emit a structured diagnostic log event to both stderr and the NDJSON stream."""
    print(f"[{stage}][{level}] {message}", file=sys.stderr, flush=True)
    emit({"type": "log", "stage": stage, "level": level, "message": message})


def parse_window_index(clip_stem: str) -> int | None:
    """Extract the 1-based window index from a clip stem like ``window_04_0148_0203``."""
    match = re.match(r"^window_(\d+)_", clip_stem)
    return int(match.group(1)) if match else None


def resolve_yolo_model(model_arg: Path | None) -> Path:
    """Resolve YOLO weights path, preferring explicit CLI path then cached local weights."""
    if model_arg is not None and model_arg.exists():
        return model_arg
    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH
    return model_arg if model_arg is not None else Path("yolo11s.pt")


def load_kit_segments(path: Path) -> list[KitSegment]:
    """Load and validate time-bounded ``KitSegment`` definitions from JSON."""
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("segments JSON must contain a non-empty list of kit segments.")

    segments: list[KitSegment] = []
    for idx, item in enumerate(raw_items):
        pos_raw = item.get("positive_clicks", [])
        if not pos_raw:
            raise ValueError(f"Segment {idx} must include at least one positive click.")
        pos = [(float(ts), (int(b[0]), int(b[1]), int(b[2]), int(b[3]))) for ts, b in pos_raw]
        neg = [
            (float(ts), (int(b[0]), int(b[1]), int(b[2]), int(b[3])))
            for ts, b in item.get("negative_clicks", [])
        ]
        segments.append(
            KitSegment(
                segment_id=str(item.get("segment_id") or f"seg_{idx + 1}"),
                start_sec=float(item.get("start_sec", 0.0)),
                end_sec=float(item.get("end_sec", 1e9)),
                positive_clicks=pos,
                negative_clicks=neg,
            )
        )
    return segments


def cmd_inspect(args: argparse.Namespace) -> None:
    """Probe container and primary video stream metadata via PyAV."""
    video_path: Path = args.video
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        duration_sec = float(container.duration) / av.time_base if container.duration else 0.0
        if duration_sec <= 0.0 and stream.duration and stream.time_base:
            duration_sec = float(stream.duration * stream.time_base)
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        codec = stream.codec_context.name or "unknown"
        width = int(stream.codec_context.width)
        height = int(stream.codec_context.height)

    emit(
        {
            "type": "done",
            "stage": "inspect",
            "video_path": str(video_path.resolve()),
            "duration_sec": round(duration_sec, 3),
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "codec": codec,
            "file_size_bytes": video_path.stat().st_size,
        }
    )


def cmd_detect_frame(args: argparse.Namespace) -> None:
    """Detect person bounding boxes at a single timestamp for interactive click-to-select UI."""
    video_path: Path = args.video
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    target_ts = max(0.0, float(args.ts))
    frame_bgr: np.ndarray | None = None
    actual_pts = target_ts

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        container.seek(int(max(0.0, target_ts - 0.1) * av.time_base), any_frame=False, backward=True)
        for frame in container.decode(stream):
            pts = float(frame.pts * stream.time_base) if frame.pts is not None else target_ts
            if pts < target_ts - 0.02:
                continue
            frame_bgr = frame.to_ndarray(format="bgr24")
            actual_pts = pts
            break

    if frame_bgr is None:
        raise RuntimeError(f"Could not decode video frame near {target_ts:.2f}s.")

    h, w = frame_bgr.shape[:2]
    model_path = resolve_yolo_model(args.model)
    with contextlib.redirect_stdout(sys.stderr):
        detector = YOLO(str(model_path))
        res = detector.predict(
            frame_bgr,
            imgsz=args.imgsz,
            classes=[PERSON_CLASS_ID],
            conf=0.25,
            device=args.device,
            verbose=False,
        )[0]

    boxes: list[dict[str, Any]] = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = (int(v) for v in xyxy[i])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if (y2 - y1) < 55 or (x2 - x1) < 16:
                continue
            boxes.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "conf": round(float(confs[i]), 3),
                }
            )

    boxes.sort(key=lambda b: b["x1"])
    emit(
        {
            "type": "done",
            "stage": "detect_frame",
            "timestamp_sec": round(actual_pts, 3),
            "width": w,
            "height": h,
            "boxes": boxes,
        }
    )


def cmd_index(args: argparse.Namespace) -> None:
    """Stage 1a Pass 1: run single-pass YOLO11s player+ball detection and save ``pass1_cache.pkl``."""
    video_path: Path = args.video
    cache_path: Path = args.cache
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    t0 = time.perf_counter()
    model_path = resolve_yolo_model(args.model)
    emit({"type": "progress", "stage": "index", "pct": 0.0, "message": "Loading YOLO11s detector"})
    log_detail(
        "index",
        f"Starting Pass 1 scan: video={video_path.name} model={model_path.name} "
        f"imgsz={args.imgsz} sample_fps={args.sample_fps} batch={args.batch_size} device={args.device}",
    )

    with contextlib.redirect_stdout(sys.stderr):
        detector = YOLO(str(model_path))

    timestamps: list[float] = []
    per_frame_balls: list[list[BallDetection]] = []
    linker = TrackletLinker(max_lost=5, max_samples_per_track=12)

    total_persons_kept = 0
    dropped_small_persons = 0
    dropped_lowconf_persons = 0
    raw_ball_frames = 0
    total_ball_cands = 0

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        src_fps = float(stream.average_rate) if stream.average_rate else 30.0
        video_duration_sec = float(container.duration) / av.time_base if container.duration else 3600.0
        frame_w = int(stream.codec_context.width)
        frame_h = int(stream.codec_context.height)
        step = max(1, int(round(src_fps / args.sample_fps))) if args.sample_fps < src_fps else 1
        est_total_frames = max(1, int(round(video_duration_sec * min(args.sample_fps, src_fps))))
        log_detail(
            "index",
            f"Stream metadata: {frame_w}x{frame_h} @ {src_fps:.2f}fps, duration={video_duration_sec:.1f}s, "
            f"step={step}, est_frames={est_total_frames}",
        )

        idx = 0
        fidx = 0
        batch_frames: list[tuple[float, np.ndarray]] = []
        last_emit = time.perf_counter()
        last_detail_log = time.perf_counter()

        def _flush_batch() -> None:
            nonlocal fidx, last_emit, last_detail_log
            nonlocal total_persons_kept, dropped_small_persons, dropped_lowconf_persons
            nonlocal raw_ball_frames, total_ball_cands
            if not batch_frames:
                return
            bgr_list = [b for _, b in batch_frames]
            with contextlib.redirect_stdout(sys.stderr):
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

                    ball_cands = filter_ball_candidates(
                        xyxy, cls_ids, confs, SPORTS_BALL_CLASS_ID, 0.15, frame_w, frame_h
                    )
                    if ball_cands:
                        raw_ball_frames += 1
                        total_ball_cands += len(ball_cands)

                    for i in range(len(xyxy)):
                        if int(cls_ids[i]) != PERSON_CLASS_ID:
                            continue
                        if float(confs[i]) < 0.35:
                            dropped_lowconf_persons += 1
                            continue
                        x1, y1, x2, y2 = (int(v) for v in xyxy[i])
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame_w, x2), min(frame_h, y2)
                        if (y2 - y1) < 55 or (x2 - x1) < 16:
                            dropped_small_persons += 1
                            continue
                        persons.append(PersonBox(x1, y1, x2, y2, float(confs[i])))

                total_persons_kept += len(persons)
                linker.update(fidx, b_bgr, persons)
                timestamps.append(b_pts)
                per_frame_balls.append(ball_cands)
                fidx += 1

            batch_frames.clear()
            now = time.perf_counter()
            if now - last_emit >= 1.5 and timestamps:
                elapsed = max(now - t0, 1e-6)
                fps_now = fidx / elapsed
                pct = min(99.0, 100.0 * timestamps[-1] / max(video_duration_sec, 1.0))
                remaining_frames = max(0, est_total_frames - fidx)
                eta_sec = remaining_frames / max(fps_now, 0.1)
                emit(
                    {
                        "type": "progress",
                        "stage": "index",
                        "pct": round(pct, 1),
                        "frame": fidx,
                        "total_frames": est_total_frames,
                        "fps": round(fps_now, 1),
                        "eta_sec": round(eta_sec, 1),
                    }
                )
                last_emit = now
                if now - last_detail_log >= 10.0:
                    avg_p = total_persons_kept / max(fidx, 1)
                    raw_b_pct = 100.0 * raw_ball_frames / max(fidx, 1)
                    log_detail(
                        "index",
                        f"{pct:5.1f}% | f={fidx}/{est_total_frames} @ {fps_now:.1f}fps | "
                        f"avg_persons={avg_p:.1f} | raw_ball={raw_b_pct:.1f}% | "
                        f"active_tracks={len(linker.active)} finished={len(linker.finished)} | "
                        f"dropped_small={dropped_small_persons} dropped_lowconf={dropped_lowconf_persons}",
                    )
                    last_detail_log = now

        for frame in container.decode(stream):
            pts = float(frame.pts * stream.time_base) if frame.pts is not None else (idx / src_fps)
            if idx % step != 0:
                idx += 1
                continue
            idx += 1
            batch_frames.append((pts, frame.to_ndarray(format="bgr24")))
            if len(batch_frames) >= args.batch_size:
                _flush_batch()

        _flush_batch()

    pass1_sec = time.perf_counter() - t0
    tracklets = linker.finalize()
    tracked_balls = track_and_interpolate_ball(per_frame_balls, frame_w=frame_w, max_gap_frames=5)
    ball_frames = sum(1 for b in tracked_balls if b is not None)
    ball_pct = 100.0 * ball_frames / max(len(timestamps), 1)
    raw_ball_pct = 100.0 * raw_ball_frames / max(len(timestamps), 1)
    track_lens = [len(t.observations) for t in tracklets]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_path.with_suffix(".pkl.tmp")
    with tmp_cache.open("wb") as fh:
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
    tmp_cache.replace(cache_path)
    cache_mb = round(cache_path.stat().st_size / 1e6, 1)

    avg_fps = round(len(timestamps) / max(pass1_sec, 1e-6), 2)
    sustained = sum(1 for n in track_lens if n >= 15)
    short_lt3 = sum(1 for n in track_lens if n < 3)
    log_detail(
        "index",
        f"Scan complete in {pass1_sec:.1f}s ({avg_fps}fps): {len(tracklets)} tracklets "
        f"(sustained>=15f: {sustained}, short<3f: {short_lt3}), "
        f"raw_ball={raw_ball_pct:.1f}% -> tracked_ball={ball_pct:.1f}%, cache={cache_mb}MB",
    )

    emit(
        {
            "type": "done",
            "stage": "index",
            "cache_path": str(cache_path.resolve()),
            "frames": len(timestamps),
            "tracklets": len(tracklets),
            "ball_pct": round(ball_pct, 1),
            "elapsed_sec": round(pass1_sec, 2),
        }
    )


def _export_compact_clips_for_tagging(
    video_path: Path,
    windows: list[HighlightWindow],
    timestamps: list[float],
    target_boxes: list[PersonBox | None],
    tracked_balls: list[tuple[float, float, float, bool] | None],
    out_dir: Path,
    max_clips: int = 80,
) -> None:
    """Write compact H.264 480p @ 10fps clips (~0.6 MB each vs 18 MB mp4v) + sidecar telemetry for Stage 2."""
    clips_dir = out_dir / "clips"
    if clips_dir.exists():
        shutil.rmtree(clips_dir, ignore_errors=True)
    clips_dir.mkdir(parents=True, exist_ok=True)
    ts_arr = np.array(timestamps, dtype=np.float64)

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        src_fps = float(stream.average_rate) if stream.average_rate else 30.0
        out_fps = 10
        step = max(1, int(round(src_fps / out_fps)))
        orig_w, orig_h = stream.codec_context.width, stream.codec_context.height
        out_w = min(orig_w, 854)
        out_w -= out_w % 2
        out_h = int(round(orig_h * (out_w / orig_w)))
        out_h -= out_h % 2
        sx, sy = out_w / orig_w, out_h / orig_h

        for win in windows[:max_clips]:
            clip_path = clips_dir / f"window_{win.index:02d}_{win.start_mmss.replace(':', '')}_{win.end_mmss.replace(':', '')}.mp4"
            meta_path = clip_path.with_suffix(".meta.json")
            trail: deque[tuple[int, int]] = deque(maxlen=10)
            frame_meta: list[dict[str, Any]] = []

            with av.open(str(clip_path), mode="w", format="mp4") as out_c:
                out_stream = out_c.add_stream("libx264", rate=out_fps)
                out_stream.codec_context.width = out_w
                out_stream.codec_context.height = out_h
                out_stream.codec_context.pix_fmt = "yuv420p"
                out_stream.codec_context.options = {"crf": "28", "preset": "veryfast"}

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

                    vis = cv2.resize(frame.to_ndarray(format="bgr24"), (out_w, out_h))
                    nearest = int(np.argmin(np.abs(ts_arr - pts)))
                    pbox: PersonBox | None = None
                    ball: tuple[float, float, float, bool] | None = None
                    if abs(ts_arr[nearest] - pts) <= 0.15:
                        pbox = target_boxes[nearest]
                        ball = tracked_balls[nearest]
                        if pbox is not None:
                            bx1, by1 = int(pbox.x1 * sx), int(pbox.y1 * sy)
                            bx2, by2 = int(pbox.x2 * sx), int(pbox.y2 * sy)
                            bw = max(1, bx2 - bx1)
                            cv2.rectangle(vis, (bx1, by1), (bx2, by2), (255, 0, 220), 2)
                            cv2.ellipse(vis, ((bx1 + bx2) // 2, by2), (max(12, bw // 2), max(5, bw // 6)), 0, 0, 360, (255, 0, 220), 2)
                        if ball is not None:
                            bcx, bcy = int(ball[0] * sx), int(ball[1] * sy)
                            trail.append((bcx, bcy))
                            cv2.circle(vis, (bcx, bcy), max(10, int(ball[2] * sx * 1.7)), (0, 255, 80), 2)
                        elif trail:
                            trail.popleft()

                    pts_list = list(trail)
                    for j in range(1, len(pts_list)):
                        cv2.line(vis, pts_list[j - 1], pts_list[j], (0, 215, 255), max(1, int(3 * j / len(pts_list))), cv2.LINE_AA)

                    cv2.putText(
                        vis,
                        f"Window #{win.index} [{win.start_mmss}-{win.end_mmss}] t={fmt_mmss(pts)}",
                        (14, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    frame_meta.append(
                        {
                            "f": out_idx,
                            "t": round(pts, 2),
                            "target": [int(pbox.x1 * sx), int(pbox.y1 * sy), int(pbox.x2 * sx), int(pbox.y2 * sy)] if pbox is not None else None,
                            "ball": [int(ball[0] * sx), int(ball[1] * sy)] if ball is not None else None,
                        }
                    )
                    av_frame = av.VideoFrame.from_ndarray(vis, format="bgr24").reformat(format="yuv420p")
                    av_frame.pts = None
                    for packet in out_stream.encode(av_frame):
                        out_c.mux(packet)
                    out_idx += 1

                for packet in out_stream.encode():
                    out_c.mux(packet)

            meta_path.write_text(json.dumps({"window": asdict(win), "frames": frame_meta}), encoding="utf-8")
            win.clip_path = str(clip_path)


def cmd_match(args: argparse.Namespace) -> None:
    """Stage 1b Pass 2: multi-segment DINOv2 Re-ID + 15-second involvement window extraction."""
    video_path: Path = args.video
    cache_path: Path = args.cache
    out_dir: Path = args.out_dir
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not cache_path.exists():
        raise FileNotFoundError(f"Pass 1 cache not found: {cache_path}")

    t0 = time.perf_counter()
    kit_segments = load_kit_segments(args.segments_json)
    emit({"type": "progress", "stage": "match", "pct": 10.0, "message": "Loading Re-ID model & Pass 1 cache"})
    log_detail(
        "match",
        f"Starting Pass 2 match: video={video_path.name} segments={len(kit_segments)} "
        f"export_clips={args.export_clips} device={args.device}",
    )

    model_path = resolve_yolo_model(args.model)
    with contextlib.redirect_stdout(sys.stderr):
        detector = YOLO(str(model_path))
        encoder = DinoV2ReIDEncoder(device=args.device)

    with cache_path.open("rb") as fh:
        cached = pickle.load(fh)
    timestamps: list[float] = cached["timestamps"]
    per_frame_balls = cached["per_frame_balls"]
    tracklets = cached["tracklets"]
    frame_w: int = cached["frame_w"]
    video_duration_sec: float = cached["video_duration_sec"]
    log_detail(
        "match",
        f"Loaded Pass 1 cache: {len(timestamps)} frames, {len(tracklets)} tracklets, duration={video_duration_sec:.1f}s",
    )

    enrolled_per_segment: list[tuple[KitSegment, EnrolledTarget]] = []
    click_diagnostics: list[dict[str, Any]] = []
    for i, seg in enumerate(kit_segments):
        emit(
            {
                "type": "progress",
                "stage": "match",
                "pct": round(15.0 + 25.0 * (i / max(len(kit_segments), 1)), 1),
                "message": f"Enrolling player segment {seg.segment_id}",
            }
        )
        for ci_idx, (cts, cbox) in enumerate(seg.positive_clicks, start=1):
            cw, ch = cbox[2] - cbox[0], cbox[3] - cbox[1]
            warn_small = ch < 85 or cw < 30
            click_diagnostics.append(
                {
                    "segment_id": seg.segment_id,
                    "kind": "positive",
                    "timestamp_sec": cts,
                    "box": list(cbox),
                    "width": cw,
                    "height": ch,
                    "low_res_warning": warn_small,
                }
            )
            log_detail(
                "match",
                f"[{seg.segment_id}] Click #{ci_idx} (+): t={cts:.2f}s box={list(cbox)} size={cw}x{ch}px"
                + (" [WARN: small distant crop]" if warn_small else ""),
                level="warn" if warn_small else "info",
            )
        for ni_idx, (nts, nbox) in enumerate(seg.negative_clicks, start=1):
            nw, nh = nbox[2] - nbox[0], nbox[3] - nbox[1]
            click_diagnostics.append(
                {
                    "segment_id": seg.segment_id,
                    "kind": "not_me",
                    "timestamp_sec": nts,
                    "box": list(nbox),
                    "width": nw,
                    "height": nh,
                }
            )
            log_detail("match", f"[{seg.segment_id}] Click #{ni_idx} (Not me): t={nts:.2f}s box={list(nbox)} size={nw}x{nh}px")
        with contextlib.redirect_stdout(sys.stderr):
            enrolled = enroll_target_from_clicks(
                video_path,
                detector,
                encoder,
                seg.positive_clicks,
                args.imgsz,
                args.device,
                not_me_clicks=seg.negative_clicks,
            )
        enrolled_per_segment.append((seg, enrolled))

    total_frames = len(timestamps)
    segment_outputs: list[tuple[list[PersonBox | None], list[float]]] = []
    segment_ids_per_frame: list[str] = ["default"] * total_frames
    decisions: list[TrackletDecision] = []
    segment_debug_reports: list[dict[str, object]] = []

    for i, (seg, enrolled) in enumerate(enrolled_per_segment):
        emit(
            {
                "type": "progress",
                "stage": "match",
                "pct": round(40.0 + 35.0 * (i / max(len(enrolled_per_segment), 1)), 1),
                "message": f"Matching tracklets for {seg.segment_id}",
            }
        )
        seg_tracklets = (
            slice_tracklets_to_time_range(tracklets, timestamps, seg.start_sec, seg.end_sec)
            if len(enrolled_per_segment) > 1 or seg.start_sec > 0.0 or seg.end_sec < video_duration_sec
            else tracklets
        )
        seg_debug: dict[str, object] = {}
        with contextlib.redirect_stdout(sys.stderr):
            seg_boxes, seg_scores, seg_decs = score_and_select_target_tracklets(
                tracklets=seg_tracklets,
                enrolled=enrolled,
                encoder=encoder,
                total_frames=total_frames,
                timestamps=timestamps,
                enroll_clicks=seg.positive_clicks,
                segment_id=seg.segment_id,
                not_me_clicks=seg.negative_clicks,
                debug_stats=seg_debug,
            )
        segment_debug_reports.append(seg_debug)
        funnel = seg_debug.get("funnel", {})
        log_detail(
            "match",
            f"[{seg.segment_id}] Funnel: {funnel} | anchors={seg_debug.get('verified_anchor_track_ids')} "
            f"| not_me_tracks={seg_debug.get('explicit_neg_track_ids')} "
            f"| reasons={seg_debug.get('reason_counts')}",
        )
        segment_outputs.append((seg_boxes, seg_scores))
        decisions.extend(seg_decs)
        for fi, b in enumerate(seg_boxes):
            if b is not None:
                segment_ids_per_frame[fi] = seg.segment_id

    target_boxes, target_scores = stitch_segment_tracks(total_frames, segment_outputs)
    tracked_balls = track_and_interpolate_ball(per_frame_balls, frame_w=frame_w, max_gap_frames=5)
    locked_frames = sum(1 for b in target_boxes if b is not None)
    ball_frames = sum(1 for b in tracked_balls if b is not None)
    log_detail(
        "match",
        f"Coverage: target_locked={locked_frames}/{total_frames} ({100.0 * locked_frames / max(total_frames, 1):.1f}%) "
        f"| ball_tracked={ball_frames}/{total_frames} ({100.0 * ball_frames / max(total_frames, 1):.1f}%)",
    )

    all_persons_per_frame: list[list[PersonBox]] = [[] for _ in range(total_frames)]
    for tr in tracklets:
        for fidx, pbox in tr.observations:
            if 0 <= fidx < total_frames:
                all_persons_per_frame[fidx].append(pbox)

    emit({"type": "progress", "stage": "match", "pct": 78.0, "message": "Extracting 15s involvement windows"})
    with contextlib.redirect_stdout(sys.stderr):
        pre_guard_windows, peak_indices = extract_involvement_windows(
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
            video_path, pre_guard_windows, peak_indices, timestamps, target_boxes, enrolled_by_seg
        )

    kept_peaks_set = {w.peak_sec for w in windows}
    dropped_by_guard = [asdict(w) for w in pre_guard_windows if w.peak_sec not in kept_peaks_set]
    log_detail(
        "match",
        f"Involvement windows: {len(pre_guard_windows)} raw -> {len(windows)} kept "
        f"({len(dropped_by_guard)} dropped by crossing-drift guard)",
    )
    for w in windows:
        log_detail(
            "match",
            f"  Window #{w.index:02d} [{w.start_mmss}-{w.end_mmss}] seg={w.segment_id} "
            f"peak={w.peak_sec:.1f}s hits={w.involvement_frames} d={w.min_ball_dist_norm} score={w.avg_target_score}",
        )

    if args.export_clips and windows:
        emit({"type": "progress", "stage": "match", "pct": 85.0, "message": f"Preparing {len(windows)} compact 15s clips"})
        _export_compact_clips_for_tagging(
            video_path=video_path,
            windows=windows,
            timestamps=timestamps,
            target_boxes=target_boxes,
            tracked_balls=tracked_balls,
            out_dir=out_dir,
            max_clips=args.max_clips,
        )

    windows_payload = [asdict(w) for w in windows]
    elapsed = time.perf_counter() - t0
    log_detail("match", f"Match finished in {elapsed:.1f}s: {len(windows)} windows ready.")

    emit(
        {
            "type": "done",
            "stage": "match",
            "out_dir": str(out_dir.resolve()),
            "clips_dir": str((out_dir / "clips").resolve()),
            "windows_found": len(windows),
            "windows": windows_payload,
            "elapsed_sec": round(elapsed, 2),
        }
    )


def _classify_with_fallback(
    client: genai.Client,
    clip_path: Path,
    primary_model: str,
    fallback_model: str | None,
) -> tuple[VerifiedClipResult, str]:
    """Run Gemini classification on ``primary_model``, falling back cleanly on transient saturation."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            res = classify_clip_with_gemini(client, clip_path, model=primary_model)
        return res, primary_model
    except Exception as exc:
        if not fallback_model or fallback_model == primary_model:
            raise
        err_s = str(exc)
        transient = any(
            tok in err_s for tok in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "timeout", "Timeout", "504")
        )
        if not transient:
            raise
        print(
            f"[classify] {clip_path.stem}: {primary_model} unavailable ({err_s[:80]}), falling back to {fallback_model}",
            file=sys.stderr,
            flush=True,
        )
        with contextlib.redirect_stdout(sys.stderr):
            res = classify_clip_with_gemini(client, clip_path, model=fallback_model)
        return res, fallback_model


def cmd_classify(args: argparse.Namespace) -> None:
    """Stage 2: classify compact 15-second clips via Gemini native video with live NDJSON streaming."""
    clips_dir: Path = args.clips_dir
    clip_paths = sorted(clips_dir.glob("window_*.mp4"))
    if not clip_paths:
        emit(
            {
                "type": "done",
                "stage": "classify",
                "clips_classified": 0,
                "highlights_found": 0,
                "elapsed_sec": 0.0,
            }
        )
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        _load_local_env()
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add your Google AI Studio API key in Settings or ml/.env."
        )

    client = genai.Client(api_key=api_key, http_options={"timeout": 120_000})
    t0 = time.perf_counter()
    results_by_name: dict[str, dict[str, Any]] = {}
    out_json = args.out or (clips_dir.parent / "gemini_classifications.json")
    total = len(clip_paths)
    completed = 0

    emit({"type": "progress", "stage": "classify", "pct": 0.0, "completed": 0, "total": total})
    log_detail(
        "classify",
        f"Starting Stage 2 Gemini tagging: {total} clips | primary={args.model} fallback={args.fallback_model} workers={args.workers}",
    )

    errors_recorded: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {
            pool.submit(_classify_with_fallback, client, p, args.model, args.fallback_model): p
            for p in clip_paths
        }
        for fut in as_completed(future_map):
            clip_p = future_map[fut]
            win_idx = parse_window_index(clip_p.stem)
            completed += 1
            try:
                res, used_model = fut.result()
                payload = asdict(res)
                payload["window_index"] = win_idx
                payload["model_used"] = used_model
                results_by_name[clip_p.name] = payload
                emit({"type": "window_classified", **payload})
                guard_str = f" guardrails={res.guardrails_triggered}" if res.guardrails_triggered else ""
                log_detail(
                    "classify",
                    f"{clip_p.stem} -> {res.primary_action.upper()} (conf={res.confidence:.2f}, "
                    f"model={used_model}, {res.clip_size_mb}MB, {res.elapsed_sec}s, "
                    f"contact={res.target_ball_contact_timestamps}{guard_str}) | {res.factual_play_by_play}",
                )
            except Exception as exc:
                err_entry = {
                    "window_index": win_idx,
                    "window_label": clip_p.stem,
                    "clip_path": str(clip_p),
                    "error": str(exc),
                }
                errors_recorded.append(err_entry)
                log_detail("classify", f"{clip_p.stem} FAILED: {exc}", level="error")
                emit({"type": "window_error", **err_entry})

            emit(
                {
                    "type": "progress",
                    "stage": "classify",
                    "pct": round(100.0 * completed / total, 1),
                    "completed": completed,
                    "total": total,
                }
            )

    ordered = [results_by_name[p.name] for p in clip_paths if p.name in results_by_name]
    elapsed = time.perf_counter() - t0
    highlights = sum(1 for r in ordered if r.get("is_highlight"))
    if args.out is not None:
        args.out.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "fallback_model": args.fallback_model,
                    "clips_classified": len(ordered),
                    "clips_failed": len(errors_recorded),
                    "highlights_found": highlights,
                    "total_elapsed_sec": round(elapsed, 2),
                    "errors": errors_recorded,
                    "results": ordered,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if args.cleanup_clips and clips_dir.exists():
        shutil.rmtree(clips_dir, ignore_errors=True)
    log_detail(
        "classify",
        f"Classification complete in {elapsed:.1f}s: {len(ordered)}/{total} ok, "
        f"{len(errors_recorded)} failed, {highlights} highlights",
        level="warn" if errors_recorded else "info",
    )

    emit(
        {
            "type": "done",
            "stage": "classify",
            "clips_classified": len(ordered),
            "highlights_found": highlights,
            "elapsed_sec": round(elapsed, 2),
        }
    )


def cmd_export_reel(args: argparse.Namespace) -> None:
    """Compile selected highlight windows from the source match video into one H.264 MP4 reel."""
    video_path: Path = args.video
    out_path: Path = args.out
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    raw_windows = json.loads(args.windows_json.read_text(encoding="utf-8"))
    if not isinstance(raw_windows, list) or not raw_windows:
        raise ValueError("windows JSON must contain at least one {start_sec, end_sec} window.")

    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_clips = len(raw_windows)
    total_duration = 0.0

    with av.open(str(video_path)) as in_c:
        in_stream = in_c.streams.video[0]
        in_stream.codec_context.thread_type = "AUTO"
        src_fps = float(in_stream.average_rate) if in_stream.average_rate else 30.0
        out_fps = min(30, max(15, int(round(src_fps))))
        orig_w, orig_h = in_stream.codec_context.width, in_stream.codec_context.height
        out_w = min(orig_w, 1920)
        out_w -= out_w % 2
        out_h = int(round(orig_h * (out_w / orig_w)))
        out_h -= out_h % 2

        with av.open(str(out_path), mode="w", format="mp4") as out_c:
            out_stream = out_c.add_stream("libx264", rate=out_fps)
            out_stream.codec_context.width = out_w
            out_stream.codec_context.height = out_h
            out_stream.codec_context.pix_fmt = "yuv420p"
            out_stream.codec_context.options = {"crf": "20", "preset": "veryfast"}

            for idx, win in enumerate(raw_windows):
                start_sec = max(0.0, float(win["start_sec"]))
                end_sec = max(start_sec + 1.0, float(win["end_sec"]))
                total_duration += end_sec - start_sec

                emit(
                    {
                        "type": "progress",
                        "stage": "export_reel",
                        "pct": round(100.0 * idx / total_clips, 1),
                        "clip_index": idx + 1,
                        "total_clips": total_clips,
                    }
                )

                in_c.seek(int(max(0.0, start_sec - 0.5) * av.time_base), any_frame=False, backward=True)
                for frame in in_c.decode(in_stream):
                    pts = float(frame.pts * in_stream.time_base) if frame.pts is not None else start_sec
                    if pts < start_sec:
                        continue
                    if pts > end_sec:
                        break
                    reformatted = frame.reformat(width=out_w, height=out_h, format="yuv420p")
                    reformatted.pts = None
                    for packet in out_stream.encode(reformatted):
                        out_c.mux(packet)

            for packet in out_stream.encode():
                out_c.mux(packet)

    emit(
        {
            "type": "done",
            "stage": "export_reel",
            "out_path": str(out_path.resolve()),
            "clip_count": total_clips,
            "duration_sec": round(total_duration, 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified NDJSON ML worker for Football Highlight Generator.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Probe match video metadata.")
    p_inspect.add_argument("--video", type=Path, required=True)
    p_inspect.set_defaults(func=cmd_inspect)

    p_df = sub.add_parser("detect-frame", help="Detect players on a single paused frame.")
    p_df.add_argument("--video", type=Path, required=True)
    p_df.add_argument("--ts", type=float, required=True)
    p_df.add_argument("--model", type=Path, default=None)
    p_df.add_argument("--imgsz", type=int, default=960)
    p_df.add_argument("--device", type=str, default="mps")
    p_df.set_defaults(func=cmd_detect_frame)

    p_index = sub.add_parser("index", help="Run Pass 1 detection + tracklet linking and write cache.")
    p_index.add_argument("--video", type=Path, required=True)
    p_index.add_argument("--cache", type=Path, required=True)
    p_index.add_argument("--sample-fps", type=float, default=10.0)
    p_index.add_argument("--batch-size", type=int, default=8)
    p_index.add_argument("--model", type=Path, default=None)
    p_index.add_argument("--imgsz", type=int, default=960)
    p_index.add_argument("--device", type=str, default="mps")
    p_index.set_defaults(func=cmd_index)

    p_match = sub.add_parser("match", help="Run Pass 2 multi-segment DINOv2 Re-ID and extract 15s windows.")
    p_match.add_argument("--video", type=Path, required=True)
    p_match.add_argument("--cache", type=Path, required=True)
    p_match.add_argument("--segments-json", type=Path, required=True)
    p_match.add_argument("--out-dir", type=Path, required=True)
    p_match.add_argument("--export-clips", action="store_true")
    p_match.add_argument("--max-clips", type=int, default=80)
    p_match.add_argument("--model", type=Path, default=None)
    p_match.add_argument("--imgsz", type=int, default=960)
    p_match.add_argument("--device", type=str, default="mps")
    p_match.set_defaults(func=cmd_match)

    p_cls = sub.add_parser("classify", help="Classify 15s clips via Gemini native video.")
    p_cls.add_argument("--clips-dir", type=Path, required=True)
    p_cls.add_argument("--model", type=str, default="gemini-3.8-flash")
    p_cls.add_argument("--fallback-model", type=str, default="gemini-3.6-flash")
    p_cls.add_argument("--workers", type=int, default=2)
    p_cls.add_argument("--out", type=Path, default=None)
    p_cls.add_argument("--cleanup-clips", action="store_true", help="Delete temporary clips dir after tagging.")
    p_cls.set_defaults(func=cmd_classify)

    p_exp = sub.add_parser("export-reel", help="Compile selected highlight windows into one MP4 reel.")
    p_exp.add_argument("--video", type=Path, required=True)
    p_exp.add_argument("--windows-json", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)
    p_exp.set_defaults(func=cmd_export_reel)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        stage = getattr(args, "command", "unknown")
        print(f"[{stage}][error] Unhandled exception: {exc}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        emit({"type": "error", "stage": stage, "message": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()
