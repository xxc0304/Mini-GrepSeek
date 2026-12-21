import unittest

from mini_grepseek.rft_filter import filter_rft_trajectories


class TestRftFilter(unittest.TestCase):
    def test_funnel_stages_and_dedup(self) -> None:
        rows = [
            # Keeps shortest clean rollout for q1
            {
                "qid": "q1",
                "golden_answers": ["Merry Clayton"],
                "format_ok": True,
                "natural_final": True,
                "final_answer": "Merry Clayton",
                "commands": ["rg -i 'Gimme Shelter' wiki.jsonl"],
                "n_tokens": 1200,
                "visible_payloads": ["Merry Clayton sang backing vocals on Gimme Shelter."],
            },
            {
                "qid": "q1",
                "golden_answers": ["Merry Clayton"],
                "format_ok": True,
                "natural_final": True,
                "final_answer": "Merry Clayton",
                "commands": ["rg -i 'Gimme Shelter' wiki.jsonl"],
                "n_tokens": 2200,
                "visible_payloads": ["Merry Clayton sang backing vocals on Gimme Shelter."],
            },
            # Rejected: duplicate rg
            {
                "qid": "q2",
                "golden_answers": ["Paris"],
                "format_ok": True,
                "natural_final": True,
                "final_answer": "Paris",
                "commands": ["rg Paris wiki.jsonl", "rg Paris wiki.jsonl"],
                "n_tokens": 1000,
                "visible_payloads": ["Paris is in France."],
            },
            # Passthrough: yes/no question
            {
                "qid": "q3",
                "golden_answers": ["yes"],
                "format_ok": True,
                "natural_final": True,
                "final_answer": "Yes",
                "commands": ["rg -i 'both born' wiki.jsonl"],
                "n_tokens": 1500,
                "visible_payloads": ["Both were born in 1980."],
            },
            # Rejected: exceeds token limit
            {
                "qid": "q4",
                "golden_answers": ["Tokyo"],
                "format_ok": True,
                "natural_final": True,
                "final_answer": "Tokyo",
                "commands": ["rg Tokyo wiki.jsonl"],
                "n_tokens": 9000,
                "visible_payloads": ["Tokyo is the capital of Japan."],
            },
        ]
        selected, stats = filter_rft_trajectories(rows, max_tokens=8192)
        self.assertEqual(stats.raw_trajectories, 5)
        self.assertEqual(stats.em_exact, 5)
        self.assertEqual(stats.no_duplicate_rg, 4)
        self.assertEqual(stats.within_token_limit, 3)
        self.assertEqual(stats.evidence_passed, 3)
        self.assertEqual(stats.evidence_yes_no_passthrough, 1)
        self.assertEqual(stats.unique_questions, 2)
        by_q = {r["qid"]: r for r in selected}
        self.assertEqual(by_q["q1"]["n_tokens"], 1200)
        self.assertEqual(by_q["q3"]["rft_evidence_tag"], "yes_no_passthrough")


if __name__ == "__main__":
    unittest.main()
