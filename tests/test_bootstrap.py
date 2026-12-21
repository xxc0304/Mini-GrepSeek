import unittest

from mini_grepseek.bootstrap import paired_bootstrap_diff, unseal_blind_evaluation


class TestBootstrap(unittest.TestCase):
    def test_paired_bootstrap_significant_gain(self) -> None:
        a = [1.0] * 30 + [0.0] * 10
        b = [1.0] * 15 + [0.0] * 25
        res = paired_bootstrap_diff(a, b, n_resamples=2000, seed=123)
        self.assertAlmostEqual(res["diff"], 0.375)
        self.assertGreater(res["ci_low"], 0.0)
        self.assertLess(res["p_value"], 0.01)

    def test_unseal_blind_evaluation(self) -> None:
        labels = [
            {"blind_id": "B1", "qid": "q1", "natural_final": True, "human_correct": True, "sufficient_evidence": True, "primary_hit": True},
            {"blind_id": "B2", "qid": "q1", "natural_final": False, "human_correct": True, "sufficient_evidence": False, "primary_hit": False},
        ]
        key = {"B1": {"model": "M_rft"}, "B2": {"model": "M_sft"}}
        out = unseal_blind_evaluation(labels, key)
        self.assertEqual(out["M_rft"]["primary_hit"], 1.0)
        self.assertEqual(out["M_sft"]["evidence_and_correct"], 0.0)


if __name__ == "__main__":
    unittest.main()
