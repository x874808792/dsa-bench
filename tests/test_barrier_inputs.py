import json
import tempfile
import unittest
from pathlib import Path
from pd_barrier.protocol import BarrierError
from pd_barrier.runner import load_prompts


class PromptTests(unittest.TestCase):
    def test_exact_prefix_and_count_no_padding(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.jsonl"
            path.write_text(json.dumps({"prompt_token_ids": [1, 2, 3, 4]}) + "\n")
            self.assertEqual(load_prompts(path, 1, 3), [[1, 2, 3]])
            with self.assertRaises(BarrierError):
                load_prompts(path, 1, 5)
            with self.assertRaises(BarrierError):
                load_prompts(path, 2, 3)

    def test_text_requires_local_tokenizer(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.jsonl"
            path.write_text(json.dumps({"prompt": "hello"}) + "\n")
            with self.assertRaises(BarrierError):
                load_prompts(path, 1, 3)
