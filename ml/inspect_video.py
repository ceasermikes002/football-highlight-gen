"""Inspect amateur football video metadata, extract sample frames, and benchmark decode speed."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import av
import cv2


def probe_video(video_path: Path) -> dict[str, Any]:
    """Read container, video stream, and audio stream metadata via PyAV."""
    with av.open(str(video_path)) as container:
        video_stream = container.streams.video[0]
        audio_streams = list(container.streams.audio)

        duration_sec = (
            float(container.duration) / av.time_base
            if container.duration is not None
            else (
                float(video_stream.duration * video_stream.time_base)
                if video_stream.duration is not None and video_stream.time_base is not None
                else 0.0
            )
        )
        avg_fps = float(video_stream.average_rate) if video_stream.average_rate else 0.0
        est_frames = video_stream.frames or int(round(duration_sec * avg_fps))

        meta: dict[str, Any] = {
            "path": str(video_path),
            "size_mb": round(video_path.stat().st_size / (1024 * 1024), 1),
            "format": container.format.name,
            "duration_sec": round(duration_sec, 2),
            "duration_min": round(duration_sec / 60.0, 2),
            "width": video_stream.width,
            "height": video_stream.height,
            "aspect_ratio": round(video_stream.width / max(video_stream.height, 1), 3),
            "fps": round(avg_fps, 3),
            "estimated_total_frames": est_frames,
            "video_codec": video_stream.codec_context.name,
            "pix_fmt": video_stream.codec_context.pix_fmt,
            "bit_rate_mbps": round((container.bit_rate or 0) / 1_000_000, 2),
            "has_audio": len(audio_streams) > 0,
        }
        if audio_streams:
            a = audio_streams[0]
            meta["audio_codec"] = a.codec_context.name
            meta["audio_sample_rate"] = a.codec_context.sample_rate
        return meta


def extract_sample_frames(
    video_path: Path,
    duration_sec: float,
    output_dir: Path,
    fractions: tuple[float, ...] = (0.15, 0.5, 0.8),
) -> list[str]:
    """Save a few representative full-resolution JPEG frames to inspect camera angle and ball size."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for frac in fractions:
            target_sec = max(1.0, duration_sec * frac)
            container.seek(int(target_sec * av.time_base), any_frame=False, backward=True)
            for frame in container.decode(stream):
                img = frame.to_ndarray(format="bgr24")
                out_path = output_dir / f"frame_{int(target_sec):04d}s.jpg"
                cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                saved.append(str(out_path))
                break

    return saved


def benchmark_pyav_decode(
    video_path: Path,
    start_sec: float,
    num_frames: int,
    resize_width: int | None = None,
) -> dict[str, Any]:
    """Measure PyAV multi-threaded CPU decode + BGR conversion throughput.

    Using ``thread_type = 'AUTO'`` mirrors real-world FFmpeg multi-core decoding on Apple Silicon.
    """
    decoded = 0
    t0 = time.perf_counter()

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"

        if start_sec > 0:
            container.seek(int(start_sec * av.time_base), any_frame=False, backward=True)

        resize_height = (
            int(round(stream.height * (resize_width / stream.width)))
            if resize_width and stream.width > resize_width
            else None
        )

        for frame in container.decode(stream):
            if resize_width and resize_height:
                _ = frame.to_ndarray(width=resize_width, height=resize_height, format="bgr24")
            else:
                _ = frame.to_ndarray(format="bgr24")
            decoded += 1
            if decoded >= num_frames:
                break

    elapsed = time.perf_counter() - t0
    fps = decoded / max(elapsed, 1e-6)
    return {
        "mode": f"pyav_cpu_{resize_width}w" if resize_width else "pyav_cpu_native",
        "frames_decoded": decoded,
        "elapsed_sec": round(elapsed, 3),
        "decode_fps": round(fps, 1),
    }


def benchmark_ffmpeg_videotoolbox(
    video_path: Path,
    start_sec: float,
    seconds: float,
) -> dict[str, Any] | None:
    """If the ffmpeg CLI is installed, benchmark Apple VideoToolbox hardware decode."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            "videotoolbox",
            "-ss",
            str(start_sec),
            "-t",
            str(seconds),
            "-i",
            str(video_path),
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return {"mode": "ffmpeg_videotoolbox", "error": proc.stderr.strip()}

    return {
        "mode": "ffmpeg_videotoolbox_null",
        "seconds_decoded": seconds,
        "elapsed_sec": round(elapsed, 3),
        "realtime_multiplier": round(seconds / max(elapsed, 1e-6), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect video and benchmark decode speed.")
    parser.add_argument("video", type=Path, help="Path to input video file")
    parser.add_argument("--start", type=float, default=60.0, help="Start offset in seconds")
    parser.add_argument("--frames", type=int, default=600, help="Frames to decode per benchmark")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/inspect"),
        help="Directory for sample frames and JSON report",
    )
    args = parser.parse_args()

    if not args.video.exists():
        raise SystemExit(f"Video file not found: {args.video}")

    meta = probe_video(args.video)
    start_sec = min(args.start, max(0.0, meta["duration_sec"] * 0.25))

    sample_frames = extract_sample_frames(
        args.video,
        meta["duration_sec"],
        args.out_dir / "frames",
    )

    decode_benchmarks = [
        benchmark_pyav_decode(args.video, start_sec, args.frames, resize_width=None),
        benchmark_pyav_decode(args.video, start_sec, args.frames, resize_width=1280),
        benchmark_pyav_decode(args.video, start_sec, args.frames, resize_width=640),
    ]

    vt_bench = benchmark_ffmpeg_videotoolbox(args.video, start_sec, seconds=20.0)
    if vt_bench is not None:
        decode_benchmarks.append(vt_bench)

    # Add 90-minute extrapolation at native FPS for each PyAV decode mode.
    fps_src = meta["fps"] or 30.0
    frames_90m = int(90 * 60 * fps_src)
    for b in decode_benchmarks:
        if "decode_fps" in b and b["decode_fps"] > 0:
            b["est_90m_decode_min"] = round((frames_90m / b["decode_fps"]) / 60.0, 2)

    report = {
        "metadata": meta,
        "sample_frames": sample_frames,
        "decode_benchmarks": decode_benchmarks,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "video_inspect.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
