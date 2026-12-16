"""Stage 2 native-video highlight classifier powered by Gemini 3.8 Flash (Option A).

Sends ONLY the compact 15-second Stage 1 candidate MP4 clips (never the full match recording)
to Gemini 3.8 Flash using the modern Interactions API with ``store=False`` (zero server-side
retention), strict Pydantic structured output, required timestamped visual evidence, and
deterministic anti-hallucination post-validation rules.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import av
from google import genai
from pydantic import BaseModel, Field

from classify_clips import compute_telemetry_hint

ActionLabel = Literal[
    "goal",
    "assist",
    "save",
    "tackle",
    "dribble",
    "ball_carry",
    "pass",
    "shot_off_target",
    "routine",
]

HIGHLIGHT_ACTIONS = frozenset({"goal", "assist", "save", "tackle", "dribble", "ball_carry", "pass"})

SYSTEM_PROMPT = """You are a strict, evidence-based football (soccer) video analyst reviewing a 15-second amateur match clip.

VISUAL MARKERS IN THE VIDEO:
- The target player is highlighted with a MAGENTA bounding box and MAGENTA oval at their feet (when visible).
- The match ball is highlighted with a GREEN circle and YELLOW trail.
- Note: The MAGENTA box may disappear if the camera pans away from the target player after a pass or shot. Keep watching the ENTIRE 15-second video through the final second to see the outcome!

STRICT ANTI-HALLUCINATION RULES:
1. NEVER attribute another player's action to the MAGENTA player. If a *different* player controls, tackles, dribbles, or shoots the ball while the MAGENTA player merely watches, jogs, or stands nearby, set did_target_physically_touch_ball=false and primary_action="routine".
2. NEVER hallucinate a GOAL:
   - Amateur pitches often have SPARE FOOTBALLS resting stationary inside or behind goals, or other pitches in the background. IGNORE stationary spare balls.
   - Tag "goal" ONLY if you literally see the match ball played by the MAGENTA player cross the goal line into the net, hit the inside of the netting, or the goalkeeper reaching into the net to retrieve it.
   - If the MAGENTA player shoots and it misses wide/over or hits the outside of the net, tag "shot_off_target" (NOT "goal").
3. STRICTLY DISTINGUISH "pass" vs. "dribble" vs. "ball_carry" vs. "tackle":
   - "pass": Target controls/receives the ball and intentionally kicks/lofts/rolls it to a teammate (even if they take 1-3 setup touches first without beating a defender).
   - "dribble": Target actively uses close footwork, feints, or turns to BEAT or EVADE a closing opponent in close quarters. You MUST identify the defender beaten in opponent_beaten_evidence.
   - "ball_carry": Target runs/drives forward across open pitch with the ball at their feet for significant distance WITHOUT beating a defender one-on-one.
   - "tackle": Target is DEFENDING (opponent has the ball) and wins/dispossesses or cleanly blocks/intercepts the ball from that opponent.
   - "save": Target (acting as goalkeeper) blocks, parries, or catches an opponent's shot on goal.
   - "assist": Target delivers the final pass/cross that directly leads to a teammate scoring a verified goal in the clip.
   - "routine": Target does not physically touch/challenge the ball, or only casually walks/resets a dead ball.
4. ACTION PRIORITY when multiple actions occur in the same 15-second clip (e.g., target dribbles past a defender and then scores):
   - Set primary_action to the HIGHEST priority action:
     goal > assist > save > tackle > dribble > ball_carry > pass > shot_off_target > routine
   - List any additional distinct actions the target performed in secondary_actions.
5. CITE EXACT CLIP TIMESTAMPS (e.g., "4.5s-6.0s", "10.2s") for every claim. If you are unsure or didn't clearly see it, say so and lower confidence—NEVER invent events."""


class ClipAnalysis(BaseModel):
    """Evidence-first structured schema so the model verifies facts before picking an action tag."""

    target_visible_timestamps: str = Field(
        description="Clip-relative time range(s) when the MAGENTA-boxed target player is visible (e.g. '0.5s-9.2s'), or 'none'."
    )
    target_ball_contact_timestamps: str = Field(
        description="Exact clip-relative second(s) when the MAGENTA player physically touches/kicks/tackles the match ball, or 'none'."
    )
    did_target_physically_touch_ball: bool = Field(
        description="True ONLY if the MAGENTA-boxed player unmistakably makes physical contact with or directly challenges the match ball."
    )
    ball_went_into_net_evidence: str = Field(
        description="Exact timestamped visual proof that the active match ball entered the goal net (ignoring stationary spare balls), or 'no goal seen'."
    )
    opponent_beaten_evidence: str = Field(
        description="For dribble or tackle ONLY: timestamp and description of the specific opponent beaten or dispossessed; otherwise 'none'."
    )
    factual_play_by_play: str = Field(
        description="1-2 concise, strictly factual sentences describing what the MAGENTA player did and the outcome of the ball."
    )
    primary_action: ActionLabel = Field(
        description="Highest-priority action performed by the MAGENTA player."
    )
    secondary_actions: list[ActionLabel] = Field(
        default_factory=list,
        description="Any additional distinct actions performed by the MAGENTA player in this 15s clip (excluding primary_action and routine).",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Calibrated confidence from 0.0 to 1.0 based strictly on visual clarity.",
    )


@dataclass
class VerifiedClipResult:
    clip_path: str
    window_label: str
    clip_size_mb: float
    primary_action: str
    secondary_actions: list[str]
    is_highlight: bool
    needs_review: bool
    confidence: float
    did_target_physically_touch_ball: bool
    target_ball_contact_timestamps: str
    ball_went_into_net_evidence: str
    opponent_beaten_evidence: str
    factual_play_by_play: str
    guardrails_triggered: list[str]
    elapsed_sec: float


def compress_clip_for_upload(
    clip_path: Path,
    max_mb: float = 12.0,
    target_width: int = 854,
    target_fps: int = 10,
) -> bytes:
    """Return compact H.264 480p MP4 bytes (~0.7-1.1 MB per 15s clip) for crisp, fast upload."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        with av.open(str(clip_path)) as in_c, av.open(tmp.name, mode="w", format="mp4") as out_c:
            in_stream = in_c.streams.video[0]
            in_stream.codec_context.thread_type = "AUTO"
            src_fps = float(in_stream.average_rate) if in_stream.average_rate else 15.0
            step = max(1, int(round(src_fps / target_fps)))
            eff_fps = max(1, int(round(src_fps / step)))

            orig_w, orig_h = in_stream.codec_context.width, in_stream.codec_context.height
            out_w = min(orig_w, target_width)
            out_w -= out_w % 2
            out_h = int(round(orig_h * (out_w / orig_w)))
            out_h -= out_h % 2

            out_stream = out_c.add_stream("libx264", rate=eff_fps)
            out_stream.codec_context.width = out_w
            out_stream.codec_context.height = out_h
            out_stream.codec_context.pix_fmt = "yuv420p"
            out_stream.codec_context.options = {"crf": "28", "preset": "veryfast"}

            for idx, frame in enumerate(in_c.decode(in_stream)):
                if idx % step != 0:
                    continue
                resized = frame.reformat(width=out_w, height=out_h, format="yuv420p")
                resized.pts = None
                for packet in out_stream.encode(resized):
                    out_c.mux(packet)
            for packet in out_stream.encode():
                out_c.mux(packet)

        compressed = Path(tmp.name).read_bytes()
        if len(compressed) <= max_mb * 1_000_000:
            return compressed
    return clip_path.read_bytes()


def apply_anti_hallucination_guardrails(parsed: ClipAnalysis) -> tuple[str, list[str], bool, bool, list[str]]:
    """Deterministically enforce evidence consistency on top of the model's structured output."""
    triggered: list[str] = []
    primary = parsed.primary_action
    secondary = [a for a in parsed.secondary_actions if a != primary and a != "routine"]

    no_contact = (not parsed.did_target_physically_touch_ball) or (
        parsed.target_ball_contact_timestamps.strip().lower() in ("", "none", "n/a", "unknown")
    )
    if no_contact and primary != "routine":
        triggered.append(f"downgraded_{primary}_no_ball_contact")
        primary = "routine"
        secondary = []

    no_goal_proof = parsed.ball_went_into_net_evidence.strip().lower() in (
        "",
        "none",
        "no goal seen",
        "n/a",
        "no",
        "false",
    )
    if primary == "goal" and no_goal_proof:
        triggered.append("downgraded_goal_missing_net_evidence")
        primary = "shot_off_target"
    if "goal" in secondary and no_goal_proof:
        triggered.append("removed_secondary_goal_missing_net_evidence")
        secondary = [a for a in secondary if a != "goal"]

    no_opponent_proof = parsed.opponent_beaten_evidence.strip().lower() in ("", "none", "n/a", "no")
    if primary == "dribble" and no_opponent_proof:
        triggered.append("downgraded_dribble_no_opponent_beaten")
        primary = "pass" if "pass" in secondary else "ball_carry"
        secondary = [a for a in secondary if a != primary]

    is_highlight = primary in HIGHLIGHT_ACTIONS
    needs_review = parsed.confidence < 0.65 or len(triggered) > 0
    return primary, secondary, is_highlight, needs_review, triggered


def classify_clip_with_gemini(
    client: genai.Client,
    clip_path: Path,
    model: str = "gemini-3.8-flash",
) -> VerifiedClipResult:
    """Classify one 15-second clip natively via Gemini 3.8 Flash Interactions API."""
    t0 = time.perf_counter()
    video_bytes = compress_clip_for_upload(clip_path)
    b64_video = base64.b64encode(video_bytes).decode("ascii")
    hint = compute_telemetry_hint(clip_path)

    user_prompt = (
        f"Analyze this 15-second football clip ({clip_path.stem}).\n"
        f"{hint}\n"
        "Focus strictly on what the MAGENTA-boxed player actually does and verify every claim with clip timestamps."
    )

    interaction = None
    for attempt in range(1, 5):
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=SYSTEM_PROMPT,
                generation_config={"thinking_level": "low", "temperature": 0.0},
                input=[
                    {"type": "text", "text": user_prompt},
                    {"type": "video", "data": b64_video, "mime_type": "video/mp4"},
                ],
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": ClipAnalysis.model_json_schema(),
                },
                store=False,
            )
            break
        except Exception as exc:
            err_s = str(exc)
            retryable = any(code in err_s for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "timeout", "Timeout"))
            if not retryable or attempt >= 4:
                raise
            wait_s = 3 * attempt
            print(f"  [{clip_path.stem}] transient API error (attempt {attempt}/4), retrying in {wait_s}s ...", flush=True)
            time.sleep(wait_s)
    assert interaction is not None

    parsed = ClipAnalysis.model_validate_json(interaction.output_text or "{}")
    primary, secondary, is_highlight, needs_review, triggered = apply_anti_hallucination_guardrails(parsed)
    elapsed = time.perf_counter() - t0

    return VerifiedClipResult(
        clip_path=str(clip_path),
        window_label=clip_path.stem,
        clip_size_mb=round(len(video_bytes) / 1e6, 2),
        primary_action=primary,
        secondary_actions=secondary,
        is_highlight=is_highlight,
        needs_review=needs_review,
        confidence=round(float(parsed.confidence), 3),
        did_target_physically_touch_ball=parsed.did_target_physically_touch_ball,
        target_ball_contact_timestamps=parsed.target_ball_contact_timestamps,
        ball_went_into_net_evidence=parsed.ball_went_into_net_evidence,
        opponent_beaten_evidence=parsed.opponent_beaten_evidence,
        factual_play_by_play=parsed.factual_play_by_play,
        guardrails_triggered=triggered,
        elapsed_sec=round(elapsed, 2),
    )


def _load_local_env() -> None:
    """Load key=value pairs from .env or ml/.env into os.environ without overwriting existing vars."""
    for env_path in (Path(".env"), Path(__file__).resolve().parent / ".env"):
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def main() -> None:
    _load_local_env()
    parser = argparse.ArgumentParser(description="Stage 2 native-video highlight classifier via Gemini 3.8 Flash.")
    parser.add_argument("clips", nargs="+", type=Path, help="15-second MP4 clip files or a directory of clips")
    parser.add_argument("--model", type=str, default="gemini-3.8-flash", help="Gemini model ID")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel API requests")
    parser.add_argument("--out", type=Path, default=Path("outputs/stage2_gemini/classifications.json"))
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is not set. Export it in your shell before running:\n"
            "  export GEMINI_API_KEY='your-key-here'"
        )

    clip_paths: list[Path] = []
    for p in args.clips:
        if p.is_dir():
            clip_paths.extend(sorted(p.glob("*.mp4")))
        elif p.exists():
            clip_paths.append(p)

    if not clip_paths:
        raise SystemExit("No .mp4 clips found to classify.")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": 120_000})
    t_all = time.perf_counter()
    results_by_path: dict[str, dict[str, Any]] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = {pool.submit(classify_clip_with_gemini, client, cp, args.model): cp for cp in clip_paths}
        for fut in as_completed(futures):
            cp = futures[fut]
            res = fut.result()
            results_by_path[str(cp)] = asdict(res)
            print(
                f"[{res.window_label}] {res.primary_action.upper()} (sec={res.secondary_actions}, "
                f"conf={res.confidence:.2f}, {res.elapsed_sec:.1f}s, {res.clip_size_mb}MB) — {res.factual_play_by_play}",
                flush=True,
            )
            # Checkpoint incrementally so completed clips are never lost on a network stall.
            partial = [results_by_path[str(p)] for p in clip_paths if str(p) in results_by_path]
            args.out.write_text(json.dumps({"model": args.model, "results": partial}, indent=2))

    ordered = [results_by_path[str(cp)] for cp in clip_paths]
    total_sec = time.perf_counter() - t_all
    total_mb = sum(r["clip_size_mb"] for r in ordered)

    report = {
        "model": args.model,
        "clips_classified": len(ordered),
        "total_upload_mb": round(total_mb, 2),
        "total_wall_sec": round(total_sec, 2),
        "avg_wall_sec_per_clip": round(total_sec / max(len(ordered), 1), 2),
        "results": ordered,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Gemini Stage 2 report to {args.out} ({len(ordered)} clips, {total_mb:.1f} MB total, {total_sec:.1f}s wall time)")


if __name__ == "__main__":
    main()
