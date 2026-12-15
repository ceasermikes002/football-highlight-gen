"""Unit tests for Stage 2 anti-hallucination post-validation guardrails."""

from __future__ import annotations

from classify_gemini import ClipAnalysis, apply_anti_hallucination_guardrails


def test_unverified_goal_downgraded_to_shot_off_target() -> None:
    analysis = ClipAnalysis(
        target_visible_timestamps="1.0s-7.5s",
        target_ball_contact_timestamps="6.0s",
        did_target_physically_touch_ball=True,
        ball_went_into_net_evidence="no goal seen",
        opponent_beaten_evidence="none",
        factual_play_by_play="Target shoots from outside the box toward the goal.",
        primary_action="goal",
        secondary_actions=[],
        confidence=0.82,
    )
    primary, secondary, is_hl, needs_review, triggered = apply_anti_hallucination_guardrails(analysis)
    assert primary == "shot_off_target"
    assert not is_hl
    assert needs_review
    assert "downgraded_goal_missing_net_evidence" in triggered


def test_verified_dribble_and_goal_preserved() -> None:
    analysis = ClipAnalysis(
        target_visible_timestamps="0.0s-9.0s",
        target_ball_contact_timestamps="4.2s-7.5s",
        did_target_physically_touch_ball=True,
        ball_went_into_net_evidence="At 9.8s the ball crosses into the net and at 11.5s the keeper pulls it out.",
        opponent_beaten_evidence="At 5.0s beats the defender in the neon yellow bib on the right.",
        factual_play_by_play="Target beats a defender and finishes low into the net.",
        primary_action="goal",
        secondary_actions=["dribble"],
        confidence=0.94,
    )
    primary, secondary, is_hl, needs_review, triggered = apply_anti_hallucination_guardrails(analysis)
    assert primary == "goal"
    assert secondary == ["dribble"]
    assert is_hl
    assert not needs_review
    assert triggered == []


def test_bystander_no_contact_forced_to_routine() -> None:
    analysis = ClipAnalysis(
        target_visible_timestamps="0.0s-15.0s",
        target_ball_contact_timestamps="none",
        did_target_physically_touch_ball=False,
        ball_went_into_net_evidence="no goal seen",
        opponent_beaten_evidence="none",
        factual_play_by_play="Another player tackles while target watches.",
        primary_action="tackle",
        secondary_actions=[],
        confidence=0.88,
    )
    primary, secondary, is_hl, needs_review, triggered = apply_anti_hallucination_guardrails(analysis)
    assert primary == "routine"
    assert secondary == []
    assert not is_hl
    assert "downgraded_tackle_no_ball_contact" in triggered


def test_dribble_without_opponent_beaten_downgraded() -> None:
    analysis = ClipAnalysis(
        target_visible_timestamps="2.0s-10.0s",
        target_ball_contact_timestamps="5.0s-8.0s",
        did_target_physically_touch_ball=True,
        ball_went_into_net_evidence="no goal seen",
        opponent_beaten_evidence="none",
        factual_play_by_play="Target takes two touches in open space and lofts a long pass.",
        primary_action="dribble",
        secondary_actions=["pass"],
        confidence=0.85,
    )
    primary, secondary, is_hl, needs_review, triggered = apply_anti_hallucination_guardrails(analysis)
    assert primary == "pass"
    assert is_hl
    assert "downgraded_dribble_no_opponent_beaten" in triggered


if __name__ == "__main__":
    test_unverified_goal_downgraded_to_shot_off_target()
    test_verified_dribble_and_goal_preserved()
    test_bystander_no_contact_forced_to_routine()
    test_dribble_without_opponent_beaten_downgraded()
    print("All 4 anti-hallucination guardrail tests passed.")
