from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from token_importance_visualizer.pipeline import ImportancePipeline
from token_importance_visualizer.text import load_thread, normalize_scores, segment_text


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


if __name__ == "__main__":
    unittest.main()
