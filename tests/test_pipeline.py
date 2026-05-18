from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from token_importance_visualizer.pipeline import ImportancePipeline
from token_importance_visualizer.text import load_thread, normalize_scores, segment_text
from token_importance_visualizer.trace import build_trace, load_token_ids


class TextHelpersTest(unittest.TestCase):
    def test_segment_text_preserves_offsets(self) -> None:
        tokens = segment_text("The future\nof AI")

        self.assertEqual([token.token for token in tokens], ["The", "future", "of", "AI"])
        self.assertEqual(tokens[1].start, 4)
        self.assertEqual(tokens[1].end, 10)

    def test_normalize_scores_handles_flat_input(self) -> None:
        self.assertEqual(normalize_scores([3, 3, 3]), [0.0, 0.0, 0.0])


class PipelineTest(unittest.TestCase):
    def test_score_thread_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "thread.json"
            path.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "What changes?"},
                            {"role": "assistant", "content": "Token weights glow."},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            thread = load_thread(path)
            run = ImportancePipeline().score_thread(path, label="Unit")

        self.assertEqual(thread.messages[0].role, "user")
        self.assertEqual(run.label, "Unit")
        self.assertEqual(run.algorithm, "lexical-salience")
        self.assertGreater(len(run.tokens), 3)
        self.assertTrue(all(0.0 <= token.importance <= 1.0 for token in run.tokens))


class TokenTraceTest(unittest.TestCase):
    def test_build_trace_preserves_token_boundaries(self) -> None:
        trace = build_trace(
            [248045, 1, 2, 248044],
            model_dir="models/qwen-3.5-2b",
            token_texts=["<|im_start|>", "user\n", "hello", "<|im_end|>"],
        )

        self.assertEqual(trace.token_ids, [248045, 1, 2, 248044])
        self.assertEqual(trace.text, "<|im_start|>user\nhello<|im_end|>")
        self.assertEqual(trace.messages[0].role, "user")
        self.assertEqual(trace.tokens[2].text, "hello")

    def test_load_token_ids_from_raw_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokens.json"
            path.write_text("[1, 2, 3]", encoding="utf-8")

            self.assertEqual(load_token_ids(path), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
