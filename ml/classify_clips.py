"""Stage 2 highlight action classifier using a local OpenAI-compatible VLM server (llama-server).

Key design principles validated against ground-truth amateur match footage:
  1. Full-timeline wide framing (12 frames across the ENTIRE 15s window, never truncated to
     only the tracked-player span) so the VLM always sees the *outcome* of a play—a 40-yard
     pass arriving at a teammate, a shot hitting the back of the net + keeper retrieving the ball,
     or a follow-up tackle after camera pans.
  2. Kinematic ball-telemetry hints computed directly from Stage 1's `.meta.json` (touch duration,
     post-touch ball travel distance) so the VLM distinguishes passes/shots from dribbles.
  3. Multi-action support with football priority (goal > assist > save > tackle > dribble >
     ball_carry > pass > routine), so a solo dribble-and-goal is tagged as ``goal`` + ``dribble``.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import av
import cv2
import psutil
import requests

ALLOWED_ACTIONS = ("goal", "assist", "dribble", "ball_carry", "save", "tackle", "pass", "routine")

SYSTEM_PROMPT = """You are an expert football (soccer) video analyst reviewing 12 chronological frames spanning an ENTIRE 15-second clip from an amateur match.
One target player is marked with a MAGENTA box and oval (when visible in the frame).
The football is marked with a GREEN circle and YELLOW motion trail.

IMPORTANT:
- Watch the ENTIRE 15-second sequence, including what happens AFTER the camera pans away from the MAGENTA player (for example: does the ball fly far to a teammate = PASS? Does the ball go into the goal net / does the goalkeeper reach into the net to pick up the ball = GOAL? Does a teammate score right after the MAGENTA player's pass = ASSIST?).
- Distinguish carefully between:
  * "goal": the MAGENTA player shoots/finishes and the ball enters the goal (look for the ball inside the white goal net or the goalkeeper retrieving the ball from inside the net!).
  * "assist": the MAGENTA player passes/crosses to a teammate who then scores.
  * "save": the MAGENTA player (goalkeeper) blocks, parries, or catches a shot.
  * "tackle": the MAGENTA player defensively challenges/intercepts and wins the ball from an opponent.
  * "dribble": the MAGENTA player keeps the ball close at their feet and beats/evades an opponent (ball stays with them, does NOT immediately fly far away).
  * "ball_carry": the MAGENTA player runs across open pitch carrying the ball without beating a defender.
  * "pass": the MAGENTA player receives/controls and kicks/sends the ball to a teammate (look for a long yellow ball trail flying away to another player).
  * "routine": the MAGENTA player does NOT meaningfully touch/play the ball (only jogs/watches while other players play).
- Action priority when multiple actions happen in the same 15s clip (e.g. a dribble followed by a goal):
  Set "action" to the HIGHEST priority action (goal > assist > save > tackle > dribble > ball_carry > pass > routine), and list any additional actions the MAGENTA player performed in "secondary_actions".

Return ONLY valid JSON matching the schema."""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "highlight_action_v2",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "did_magenta_player_touch_ball": {"type": "boolean"},
                "ball_outcome": {"type": "string"},
                "summary": {"type": "string"},
                "action": {"type": "string", "enum": list(ALLOWED_ACTIONS)},
                "secondary_actions": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(ALLOWED_ACTIONS)},
                },
                "is_highlight": {"type": "boolean"},
                "confidence": {"type": "number"},
            },
            "required": [
                "did_magenta_player_touch_ball",
                "ball_outcome",
                "summary",
                "action",
                "secondary_actions",
                "is_highlight",
                "confidence",
            ],
            "additionalProperties": False,
        },
    },
}


@dataclass
class ClipClassification:
    clip_path: str
    window_label: str
    frames_sent: int
    telemetry_hint: str
    did_magenta_player_touch_ball: bool
    ball_outcome: str
    summary: str
    action: str
    secondary_actions: list[str]
    is_highlight: bool
    confidence: float
    elapsed_sec: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def compute_telemetry_hint(clip_path: Path) -> str:
    """Summarize Stage 1 ball/player kinematics from ``.meta.json`` as a factual hint for the VLM."""
    meta_path = clip_path.with_suffix(".meta.json")
    if not meta_path.exists():
        return "No kinematic telemetry available."
    try:
        data = json.loads(meta_path.read_text())
        frames = data.get("frames", [])
    except Exception:
        return "No kinematic telemetry available."

    if not frames:
        return "No kinematic telemetry available."

    near_frames: list[tuple[int, float, list[int], list[int]]] = []
    for m in frames:
        tb = m.get("target")
        bp = m.get("ball")
        if tb is None or bp is None:
            continue
        th = max(20, tb[3] - tb[1])
        dx = max(tb[0] - bp[0], 0, bp[0] - tb[2]) / th
        dy = max((tb[3] - 0.35 * th) - bp[1], 0, bp[1] - (tb[3] + 0.15 * th)) / th
        if math.hypot(dx, 2.0 * dy) <= 0.70:
            near_frames.append((int(m["f"]), float(m["t"]), tb, bp))

    if not near_frames:
        return "Stage 1 telemetry: target player had minimal direct ball proximity in this clip."

    t_first, t_last = near_frames[0][1], near_frames[-1][1]
    touch_span_sec = max(0.1, t_last - t_first)
    start_px = ((near_frames[0][2][0] + near_frames[0][2][2]) / 2.0, float(near_frames[0][2][3]))
    end_px = ((near_frames[-1][2][0] + near_frames[-1][2][2]) / 2.0, float(near_frames[-1][2][3]))
    player_carry_px = math.hypot(end_px[0] - start_px[0], end_px[1] - start_px[1])

    # Measure maximum ball travel in the 2.5s right after the target's last ball contact.
    last_f = near_frames[-1][0]
    last_ball = near_frames[-1][3]
    max_post_travel_px = 0.0
    for m in frames:
        if last_f < int(m["f"]) <= last_f + 40 and m.get("ball") is not None:
            bp = m["ball"]
            max_post_travel_px = max(max_post_travel_px, math.hypot(bp[0] - last_ball[0], bp[1] - last_ball[1]))

    target_present_end = any(m.get("target") is not None for m in frames[max(0, len(frames) - 35) :])
    pan_note = (
        "Camera panned away from target near the end of the clip (watch the final frames closely for pass reception or goal!)."
        if not target_present_end
        else "Target remained in view through the end of the clip."
    )

    return (
        f"Stage 1 telemetry (1280x720 coords): ball was near target's feet for ~{touch_span_sec:.1f}s "
        f"(t={t_first:.1f}s..{t_last:.1f}s); target moved ~{player_carry_px:.0f}px with ball; "
        f"after last touch the ball traveled ~{max_post_travel_px:.0f}px within 2.5s. {pan_note}"
    )


def sample_clip_frames_b64(
    clip_path: Path,
    num_frames: int = 12,
    max_width: int = 512,
    jpeg_quality: int = 80,
) -> list[tuple[float, str]]:
    """Uniformly sample ``num_frames`` FULL wide-angle frames across the ENTIRE 15-second clip.

    Never truncates or crops out the end of the clip so the VLM always observes pass destinations,
    shots hitting the net, and goalkeeper reactions.
    """
    decoded: list[tuple[float, Any]] = []
    with av.open(str(clip_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        fps = float(stream.average_rate) if stream.average_rate else 15.0
        for idx, frame in enumerate(container.decode(stream)):
            pts = float(frame.pts * stream.time_base) if frame.pts is not None else (idx / fps)
            decoded.append((pts, frame.to_ndarray(format="bgr24")))

    if not decoded:
        raise RuntimeError(f"No video frames decoded from {clip_path}")

    total = len(decoded)
    if total <= num_frames:
        indices = list(range(total))
    else:
        # Cover 3% -> 98% of the full 15s clip so final goal/pass outcomes are always visible.
        indices = [
            int(round((0.03 + 0.95 * (i / max(num_frames - 1, 1))) * (total - 1)))
            for i in range(num_frames)
        ]

    encoded: list[tuple[float, str]] = []
    for idx in indices:
        pts, bgr = decoded[idx]
        h, w = bgr.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            bgr = cv2.resize(bgr, (max_width, int(round(h * scale))))
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            continue
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        encoded.append((pts, b64))

    return encoded


def classify_single_clip(
    session: requests.Session,
    server_url: str,
    clip_path: Path,
    num_frames: int,
    max_width: int,
) -> ClipClassification:
    """Send full-timeline frames + kinematic hint for one 15s clip to the local VLM server."""
    t0 = time.perf_counter()
    frames = sample_clip_frames_b64(clip_path, num_frames=num_frames, max_width=max_width)
    hint = compute_telemetry_hint(clip_path)

    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Review these {len(frames)} chronological full-pitch frames from 15-second clip "
                f"'{clip_path.stem}'.\n{hint}\n"
                "Observe what the MAGENTA-boxed player does AND what happens to the ball through the final frame."
            ),
        }
    ]
    for i, (pts, b64) in enumerate(frames, start=1):
        content.append({"type": "text", "text": f"Frame {i}/{len(frames)} (+{pts:.1f}s):"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    payload = {
        "model": "qwen2.5-vl",
        "temperature": 0.0,
        "max_tokens": 220,
        "response_format": RESPONSE_SCHEMA,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    }

    resp = session.post(f"{server_url.rstrip('/')}/v1/chat/completions", json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()

    raw_text = data["choices"][0]["message"]["content"].strip()
    parsed = json.loads(raw_text)
    usage = data.get("usage", {})
    elapsed = time.perf_counter() - t0

    touched = bool(parsed["did_magenta_player_touch_ball"])
    action = str(parsed["action"]) if touched else "routine"
    secondary = [str(a) for a in parsed.get("secondary_actions", []) if str(a) != action and str(a) != "routine"]
    is_highlight = touched and (action != "routine")

    return ClipClassification(
        clip_path=str(clip_path),
        window_label=clip_path.stem,
        frames_sent=len(frames),
        telemetry_hint=hint,
        did_magenta_player_touch_ball=touched,
        ball_outcome=str(parsed["ball_outcome"]),
        summary=str(parsed["summary"]),
        action=action,
        secondary_actions=secondary if touched else [],
        is_highlight=is_highlight,
        confidence=round(float(parsed["confidence"]), 3),
        elapsed_sec=round(elapsed, 2),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
    )


def start_llama_server(
    server_bin: Path,
    model_path: Path,
    mmproj_path: Path,
    server_url: str,
    ctx_size: int = 8192,
) -> tuple[subprocess.Popen[str], float]:
    """Spawn llama-server with Metal GPU offload and wait until ``/health`` is ready."""
    parsed = urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8081

    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "--mmproj",
        str(mmproj_path),
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        str(ctx_size),
        "--parallel",
        "1",
    ]
    log_path = Path("outputs/stage2/llama_server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w")

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)

    deadline = t0 + 120.0
    health_url = f"http://{host}:{port}/health"
    health_session = requests.Session()
    health_session.trust_env = False
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            log_fh.close()
            out = log_path.read_text(errors="replace")
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{out[-1500:]}")
        try:
            r = health_session.get(health_url, timeout=2)
            if r.status_code == 200:
                return proc, time.perf_counter() - t0
        except requests.RequestException:
            pass
        time.sleep(0.4)

    proc.terminate()
    log_fh.close()
    tail = log_path.read_text(errors="replace")[-1200:]
    raise TimeoutError(f"Timed out waiting for llama-server /health.\nLog tail:\n{tail}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify 15-second football clips via local llama-server VLM.")
    parser.add_argument("clips", nargs="+", type=Path, help="Clip MP4 files or directories containing MP4 clips")
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8081", help="llama-server base URL")
    parser.add_argument("--llama-server", type=Path, default=None, help="Optional path to llama-server binary to manage")
    parser.add_argument("--model", type=Path, default=None, help="GGUF model path (required with --llama-server)")
    parser.add_argument("--mmproj", type=Path, default=None, help="GGUF mmproj path (required with --llama-server)")
    parser.add_argument("--num-frames", type=int, default=12, help="Chronological frames sampled across full 15s clip")
    parser.add_argument("--max-width", type=int, default=512, help="Frame width sent to vision encoder")
    parser.add_argument("--out", type=Path, default=Path("outputs/stage2/classifications.json"))
    args = parser.parse_args()

    clip_paths: list[Path] = []
    for p in args.clips:
        if p.is_dir():
            clip_paths.extend(sorted(p.glob("*.mp4")))
        elif p.exists():
            clip_paths.append(p)

    if not clip_paths:
        raise SystemExit("No .mp4 clips found to classify.")

    server_proc: subprocess.Popen[str] | None = None
    startup_sec: float | None = None
    peak_server_rss_mb: float | None = None

    try:
        if args.llama_server is not None:
            if args.model is None or args.mmproj is None:
                raise SystemExit("--model and --mmproj are required when using --llama-server")
            print(f"Starting llama-server ({args.model.name} on Metal GPU) ...", flush=True)
            server_proc, startup_sec = start_llama_server(
                args.llama_server, args.model, args.mmproj, args.server_url
            )
            print(f"llama-server ready in {startup_sec:.2f}s!", flush=True)

        results: list[dict[str, Any]] = []
        t_all = time.perf_counter()
        ps_server = psutil.Process(server_proc.pid) if server_proc is not None else None

        with requests.Session() as session:
            session.trust_env = False
            for clip_path in clip_paths:
                print(f"\n>>> Classifying {clip_path.name} ({args.num_frames} frames @ {args.max_width}w) ...", flush=True)
                res = classify_single_clip(session, args.server_url, clip_path, args.num_frames, args.max_width)
                results.append(asdict(res))
                if ps_server is not None and ps_server.is_running():
                    rss_mb = ps_server.memory_info().rss / (1024 * 1024)
                    peak_server_rss_mb = max(peak_server_rss_mb or 0.0, rss_mb)
                print(json.dumps(asdict(res), indent=2), flush=True)

        total_sec = time.perf_counter() - t_all
        avg_sec = total_sec / max(len(results), 1)
        report = {
            "server_url": args.server_url,
            "model": args.model.name if args.model else "external",
            "startup_sec": round(startup_sec, 2) if startup_sec is not None else None,
            "peak_server_rss_mb": round(peak_server_rss_mb, 1) if peak_server_rss_mb is not None else None,
            "num_frames_per_clip": args.num_frames,
            "max_width": args.max_width,
            "clips_classified": len(results),
            "total_elapsed_sec": round(total_sec, 2),
            "avg_sec_per_clip": round(avg_sec, 2),
            "est_50_clips_min": round((50 * avg_sec) / 60.0, 2),
            "results": results,
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\nSaved Stage 2 report to {args.out}")
        print(
            f"Summary: {len(results)} clips in {total_sec:.1f}s ({avg_sec:.2f}s/clip -> ~{report['est_50_clips_min']} min for 50 clips) "
            f"| peak llama-server RAM: {report['peak_server_rss_mb']} MB"
        )
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()
            print("Shut down llama-server cleanly (RAM released).")


if __name__ == "__main__":
    main()
