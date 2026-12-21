import unittest

from mini_grepseek.reward import (
    compute_evidence_gated_reward,
    compute_v2d_reward,
    evaluate_group_ranking,
    grepseek_reward,
    is_valid_sequence,
)


class TestReward(unittest.TestCase):
    def test_valid_sequence_format_gate(self) -> None:
        ok_traj = (
            "<think>search first</think>"
            "<tool_call>{\"command\": \"rg foo\"}</tool_call>"
            "<tool_response>{\"stdout\": \"bar\"}</tool_response>"
            "<think>got it</think>"
            "<answer>bar</answer>"
        )
        ok, reason = is_valid_sequence(ok_traj)
        self.assertTrue(ok, reason)

        bad_traj = "<think>oops</think><answer>bar</answer> trailing text"
        ok_bad, _ = is_valid_sequence(bad_traj)
        self.assertFalse(ok_bad)

    def test_grepseek_reward_format_and_em(self) -> None:
        traj = "<think>known</think><answer>Richard Bong</answer>"
        out = grepseek_reward(
            data_source="hp_dev_5298",
            solution_str=traj,
            ground_truth={"golden_answers": ["Richard Bong"]},
            extra_info={"response_token_count": 100, "is_validation": True},
        )
        self.assertEqual(out["score"], 1.0)
        self.assertEqual(out["reward/format_pass"], 1.0)

    def test_evidence_gated_reward_breaks_ungrounded_tie(self) -> None:
        grounded = {
            "f1": 1.0,
            "format_pass": True,
            "natural_final": True,
            "visible_payloads": ["Richard Bong was an American ace."],
            "golden_answers": ["Richard Bong"],
            "commands": ["rg -i bong wiki.jsonl"],
            "is_target": True,
        }
        ungrounded = {
            "f1": 1.0,
            "format_pass": True,
            "natural_final": True,
            "visible_payloads": ["No match."],
            "golden_answers": ["Richard Bong"],
            "commands": ["rg -i unknown wiki.jsonl"],
            "is_target": False,
        }
        v2d_g = compute_v2d_reward(f1=1.0, format_pass=True, natural_final=True)
        v2d_u = compute_v2d_reward(f1=1.0, format_pass=True, natural_final=True)
        self.assertEqual(v2d_g, v2d_u)  # v2d ties grounded vs ungrounded

        ev_g = compute_evidence_gated_reward(**{k: grounded[k] for k in grounded if k != "is_target"})
        ev_u = compute_evidence_gated_reward(**{k: ungrounded[k] for k in ungrounded if k != "is_target"})
        self.assertGreater(ev_g["score"], ev_u["score"])
        self.assertTrue(ev_g["natural_bonus_applied"])
        self.assertFalse(ev_u["natural_bonus_applied"])

        ranking = evaluate_group_ranking(
            [[grounded, ungrounded]],
            lambda r: compute_evidence_gated_reward(
                f1=r["f1"],
                format_pass=r["format_pass"],
                natural_final=r["natural_final"],
                visible_payloads=r["visible_payloads"],
                golden_answers=r["golden_answers"],
                commands=r["commands"],
            )["score"],
        )
        self.assertEqual(ranking["aligned"], 1)
        self.assertEqual(ranking["inverted"], 0)
        self.assertEqual(ranking["alignment_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
