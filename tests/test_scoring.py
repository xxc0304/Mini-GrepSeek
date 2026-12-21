import unittest

from mini_grepseek.scoring import (
    exact_match_score,
    extract_prediction,
    extract_rg_commands,
    has_duplicate_rg,
    has_word_boundary_evidence,
    max_f1_score,
    normalize_answer,
)


class TestScoring(unittest.TestCase):
    def test_normalize_and_em_f1(self) -> None:
        self.assertEqual(normalize_answer("The Eiffel Tower!"), "eiffel tower")
        self.assertEqual(exact_match_score("The Eiffel Tower", ["eiffel tower"]), 1.0)
        self.assertEqual(exact_match_score("Paris", ["Lyon"]), 0.0)
        self.assertAlmostEqual(max_f1_score("Biloxi and Gulfport", ["Biloxi and Gulfport"]), 1.0)
        self.assertGreater(max_f1_score("Biloxi", ["Biloxi and Gulfport"]), 0.4)

    def test_extract_prediction_requires_complete_tags(self) -> None:
        self.assertEqual(extract_prediction("<think>ok</think><answer>1996</answer>"), "1996")
        self.assertEqual(extract_prediction("<think>ok</think><answer>1996"), "")
        self.assertEqual(
            extract_prediction(
                solution_str="<tool_response><answer>LEAK</answer></tool_response>",
                model_text="<think>done</think><answer>REAL</answer>",
            ),
            "REAL",
        )

    def test_word_boundary_evidence_prevents_substring_false_positives(self) -> None:
        # "no" must NOT match inside "known" or "technology"
        self.assertFalse(has_word_boundary_evidence(["This is a known technology."], ["no"]))
        self.assertTrue(has_word_boundary_evidence(["The answer is no, they never met."], ["no"]))
        # "6" has length 1 -> ignored by default min_chars=2 unless explicitly lowered
        self.assertFalse(has_word_boundary_evidence(["1960 was a year."], ["6"], min_chars=1))
        self.assertTrue(has_word_boundary_evidence(["There were 6 players."], ["6"], min_chars=1))

    def test_duplicate_rg_detection(self) -> None:
        traj = (
            '<tool_call>{"name":"search","arguments":{"command":"rg -i foo wiki.jsonl"}}</tool_call>'
            '<tool_call>{"name":"search","arguments":{"command":"rg  -i   foo wiki.jsonl"}}</tool_call>'
        )
        cmds = extract_rg_commands(traj)
        self.assertEqual(len(cmds), 2)
        self.assertTrue(has_duplicate_rg(cmds))
        self.assertFalse(has_duplicate_rg(["rg -i foo wiki.jsonl", "rg -i bar wiki.jsonl"]))


if __name__ == "__main__":
    unittest.main()
