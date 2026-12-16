"""Unit tests for Stage 1 multi-segment kit support and crossing-occlusion guards."""

from __future__ import annotations

import numpy as np

from find_player_windows import extract_involvement_windows
from reid import (
    PersonBox,
    Tracklet,
    _shorts_median_luma,
    _torso_median_luma,
    slice_tracklets_to_time_range,
    stitch_segment_tracks,
)


def test_slice_and_stitch_multi_segment_kit_swap() -> None:
    timestamps = [float(i) for i in range(20)]  # 0s .. 19s
    dummy_crop = np.zeros((224, 112, 3), dtype=np.uint8)
    dummy_zones = np.zeros((4, 28), dtype=np.float32)

    # Tracklet spanning across a kit-swap boundary at t=10s.
    tr = Tracklet(
        track_id=1,
        observations=[(i, PersonBox(100, 100, 160, 260, 0.9)) for i in range(6, 15)],
        samples=[(i, dummy_crop, dummy_zones) for i in (6, 8, 10, 12, 14)],
    )

    seg1 = slice_tracklets_to_time_range([tr], timestamps, 0.0, 9.9)
    seg2 = slice_tracklets_to_time_range([tr], timestamps, 10.0, 20.0)

    assert len(seg1) == 1 and [f for f, _ in seg1[0].observations] == [6, 7, 8, 9]
    assert len(seg2) == 1 and [f for f, _ in seg2[0].observations] == [10, 11, 12, 13, 14]

    b1: list[PersonBox | None] = [None] * 20
    s1 = [0.0] * 20
    for f, box in seg1[0].observations:
        b1[f] = box
        s1[f] = 0.91

    b2: list[PersonBox | None] = [None] * 20
    s2 = [0.0] * 20
    for f, box in seg2[0].observations:
        b2[f] = box
        s2[f] = 0.93

    merged_b, merged_s = stitch_segment_tracks(20, [(b1, s1), (b2, s2)])
    assert all(merged_b[f] is not None for f in range(6, 15))
    assert merged_s[7] == 0.91 and merged_s[12] == 0.93


def test_crossing_occlusion_guard_rejects_crossing_player_on_ball() -> None:
    timestamps = [i * 0.1 for i in range(10)]
    target_box = PersonBox(200, 200, 280, 380, 0.9)  # feet y2=380
    # Crossing teammate overlaps target (IoU > 0.35) and is closer to ball at (295, 395).
    crossing_box = PersonBox(220, 210, 305, 395, 0.9)

    target_boxes: list[PersonBox | None] = [target_box] * 10
    target_scores = [0.9] * 10
    tracked_balls: list[tuple[float, float, float, bool] | None] = [(298.0, 394.0, 12.0, False)] * 10
    all_persons = [[target_box, crossing_box] for _ in range(10)]

    windows, _ = extract_involvement_windows(
        timestamps=timestamps,
        target_boxes=target_boxes,
        target_scores=target_scores,
        tracked_balls=tracked_balls,
        all_persons_per_frame=all_persons,
        proximity_ratio=0.65,
        min_burst_frames=3,
    )
    assert windows == [], f"Expected crossing occlusion to be rejected, got {windows}"


def test_dual_strip_luminance_separates_black_tracksuit_from_white_shorts() -> None:
    black_tracksuit = np.full((200, 100, 3), 25, dtype=np.uint8)
    grey_top_white_shorts = np.full((200, 100, 3), 65, dtype=np.uint8)
    grey_top_white_shorts[100:155, :, :] = 235  # bright white shorts

    assert abs(_torso_median_luma(black_tracksuit) - _torso_median_luma(grey_top_white_shorts)) <= 45
    assert abs(_shorts_median_luma(black_tracksuit) - _shorts_median_luma(grey_top_white_shorts)) > 150


if __name__ == "__main__":
    test_slice_and_stitch_multi_segment_kit_swap()
    test_crossing_occlusion_guard_rejects_crossing_player_on_ball()
    test_dual_strip_luminance_separates_black_tracksuit_from_white_shorts()
    print("All 3 Stage 1 upgrade unit tests passed.")
