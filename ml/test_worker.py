"""Unit tests for the unified NDJSON ML worker contract."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import worker  # noqa: E402
from classify_gemini import VerifiedClipResult  # noqa: E402


def test_parse_window_index() -> None:
    assert worker.parse_window_index("window_04_0148_0203") == 4
    assert worker.parse_window_index("window_16_1646_1701") == 16
    assert worker.parse_window_index("misc_clip") is None


def test_load_kit_segments_validation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        good_path = Path(tmp) / "segments.json"
        good_path.write_text(
            json.dumps(
                [
                    {
                        "segment_id": "half_1",
                        "start_sec": 0,
                        "end_sec": 900,
                        "positive_clicks": [[120.0, [10, 20, 50, 120]]],
                        "negative_clicks": [[120.0, [200, 20, 240, 120]]],
                    }
                ]
            ),
            encoding="utf-8",
        )
        segs = worker.load_kit_segments(good_path)
        assert len(segs) == 1
        assert segs[0].segment_id == "half_1"
        assert segs[0].positive_clicks == [(120.0, (10, 20, 50, 120))]
        assert segs[0].negative_clicks == [(120.0, (200, 20, 240, 120))]

        bad_path = Path(tmp) / "bad.json"
        bad_path.write_text(json.dumps([{"segment_id": "empty", "positive_clicks": []}]), encoding="utf-8")
        try:
            worker.load_kit_segments(bad_path)
            raise AssertionError("Expected ValueError for empty positive_clicks")
        except ValueError:
            pass


def test_classify_fallback_on_503() -> None:
    fake_result = VerifiedClipResult(
        clip_path="window_01.mp4",
        window_label="window_01",
        clip_size_mb=0.5,
        primary_action="goal",
        secondary_actions=[],
        is_highlight=True,
        needs_review=False,
        confidence=0.95,
        did_target_physically_touch_ball=True,
        target_ball_contact_timestamps="5.0s",
        ball_went_into_net_evidence="6.2s ball crosses line",
        opponent_beaten_evidence="none",
        factual_play_by_play="Target strikes into bottom corner.",
        guardrails_triggered=[],
        elapsed_sec=2.1,
    )
    calls: list[str] = []

    def fake_classify(_client: object, _path: Path, model: str = "gemini-3.8-flash") -> VerifiedClipResult:
        calls.append(model)
        if model == "gemini-3.8-flash":
            raise RuntimeError("503 UNAVAILABLE: model overloaded")
        return fake_result

    with patch.object(worker, "classify_clip_with_gemini", side_effect=fake_classify):
        res, used_model = worker._classify_with_fallback(
            client=object(),  # type: ignore[arg-type]
            clip_path=Path("window_01_0000_0015.mp4"),
            primary_model="gemini-3.8-flash",
            fallback_model="gemini-3.6-flash",
        )
    assert used_model == "gemini-3.6-flash"
    assert calls == ["gemini-3.8-flash", "gemini-3.6-flash"]
    assert res.primary_action == "goal"


def test_inspect_subcommand_emits_valid_ndjson() -> None:
    sample_video = ML_DIR.parent / "samples" / "sat-oct-17.MOV"
    if not sample_video.exists():
        return
    proc = subprocess.run(
        [sys.executable, str(ML_DIR / "worker.py"), "inspect", "--video", str(sample_video)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected 1 NDJSON line, got {lines!r}"
    payload = json.loads(lines[0])
    assert payload["type"] == "done"
    assert payload["stage"] == "inspect"
    assert payload["width"] == 1920
    assert payload["height"] == 1080
    assert payload["duration_sec"] > 2000.0


if __name__ == "__main__":
    test_parse_window_index()
    test_load_kit_segments_validation()
    test_classify_fallback_on_503()
    test_inspect_subcommand_emits_valid_ndjson()
    print("All 4 worker contract unit tests passed.")
