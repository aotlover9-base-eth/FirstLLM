import json
import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from evaluate import (
    answers_match,
    evaluate_model,
    extract_answer,
    has_valid_think_tags,
    load_benchmark,
    parse_args,
    strip_trailing_control_tokens,
    _write_reports,
)


class BenchmarkLoadingTests(unittest.TestCase):
    def test_loads_rows_and_respects_sample_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.jsonl"
            rows = [
                {"id": "p1", "category": "arithmetic", "problem": "2+2?", "answer": "4"},
                {"id": "p2", "category": "algebra", "problem": "x=3?", "answer": "3"},
            ]
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            self.assertEqual([row["id"] for row in load_benchmark(path, 1)], ["p1"])

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.jsonl"
            row = {
                "id": "same",
                "category": "arithmetic",
                "problem": "1+1?",
                "answer": "2",
            }
            path.write_text(
                json.dumps(row) + "\n" + json.dumps(row) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                load_benchmark(path)


class AnswerExtractionTests(unittest.TestCase):
    def test_extracts_supported_final_answer_forms(self):
        cases = [
            ("work\n#### 42", "42"),
            ("work\nAnswer: $\\frac{1}{2}$", r"\frac{1}{2}"),
            ("work\nFinal Answer: 3.5", "3.5"),
            (r"work and therefore \boxed{\frac{2}{3}}", r"\frac{2}{3}"),
            (r"Final Answer: \boxed{7}", "7"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(extract_answer(text), expected)

    def test_compares_equivalent_rational_notation(self):
        boxed_fraction = extract_answer(r"\boxed{\frac{1}{2}}")
        self.assertTrue(answers_match(boxed_fraction, "0.5"))
        self.assertTrue(answers_match(r"2^3\times 3", "2^3 × 3"))
        self.assertTrue(answers_match("x = 5", "5"))
        self.assertTrue(answers_match(r"14 * \pi", "14π"))
        self.assertFalse(answers_match("2/3", "3/2"))

    def test_extracts_the_last_explicit_answer(self):
        response = "Answer: 2\nFinal Answer: \\boxed{5}"
        self.assertEqual(extract_answer(response), "5")
        self.assertEqual(extract_answer("We get it. Final Answer: 9"), "9")

    def test_strips_only_known_trailing_generation_tokens(self):
        response = "<think>reason</think>\nFinal Answer: 45<|im_end|>"
        cleaned = strip_trailing_control_tokens(response)
        self.assertEqual(cleaned, "<think>reason</think>\nFinal Answer: 45")
        self.assertEqual(extract_answer(cleaned), "45")
        self.assertIn("<think>reason</think>", cleaned)
        self.assertEqual(
            strip_trailing_control_tokens("Answer: 12<|endoftext|><|im_end|>"),
            "Answer: 12",
        )
        self.assertEqual(
            strip_trailing_control_tokens("Literal <|im_end|> in middle"),
            "Literal <|im_end|> in middle",
        )

    def test_baseline_numeric_outputs_with_im_end_are_correct(self):
        rows = [
            {"id": "p1", "category": "arithmetic", "problem": "18+27?", "answer": "45"},
            {"id": "p2", "category": "arithmetic", "problem": "144/12?", "answer": "12"},
        ]
        outputs = iter(["Final Answer: 45<|im_end|>", "Answer: 12<|im_end|>"])

        class FakeDevice:
            type = "cpu"

        class FakeIds:
            shape = (1, 2)

            def numel(self):
                return 2

        class FakeInputs(dict):
            def to(self, device):
                return self

        class FakeGenerated:
            def __getitem__(self, index):
                return FakeIds()

        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 1

            def apply_chat_template(self, messages, **kwargs):
                return messages[-1]["content"]

            def __call__(self, prompt, **kwargs):
                return FakeInputs({"input_ids": FakeIds()})

            def decode(self, ids, **kwargs):
                return next(outputs)

        class Model:
            embedding = types.SimpleNamespace(weight=types.SimpleNamespace(device=FakeDevice()))

            def get_input_embeddings(self):
                return self.embedding

            def generate(self, **kwargs):
                return FakeGenerated()

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            inference_mode=contextlib.nullcontext,
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            run = evaluate_model(Tokenizer(), Model(), rows, "stub")
        self.assertEqual(run["summary"]["accuracy"], 1.0)
        self.assertEqual(run["summary"]["malformed_or_empty_count"], 0)
        self.assertEqual([result["predicted_answer"] for result in run["results"]], ["45", "12"])
        self.assertNotIn("<|im_end|>", run["results"][0]["output"])

    def test_max_new_tokens_cli_default_and_override(self):
        self.assertEqual(parse_args([]).max_new_tokens, 256)
        self.assertEqual(parse_args(["--max_new_tokens", "512"]).max_new_tokens, 512)


class TagComplianceTests(unittest.TestCase):
    def test_requires_one_nonempty_ordered_pair(self):
        self.assertTrue(
            has_valid_think_tags("<think>reasoning</think>\nFinal Answer: 2")
        )
        self.assertFalse(has_valid_think_tags("<think></think>Final Answer: 2"))
        self.assertFalse(has_valid_think_tags("</think><think>reasoning"))
        self.assertFalse(has_valid_think_tags("<think>a</think><think>b</think>"))


class CpuSmokeTests(unittest.TestCase):
    def test_evaluates_stub_model_without_downloads(self):
        answer_text = "<think>2 plus 2 is 4.</think>\nFinal Answer: 4"

        class FakeDevice:
            type = "cpu"

        class FakeIds:
            def __init__(self, length):
                self.shape = (1, length)

            def numel(self):
                return self.shape[1]

        class FakeInputs(dict):
            def to(self, device):
                return self

        class FakeGenerated:
            def __getitem__(self, index):
                return FakeIds(len(answer_text))

        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 1

            def apply_chat_template(self, messages, **kwargs):
                return messages[-1]["content"]

            def __call__(self, prompt, **kwargs):
                return FakeInputs({"input_ids": FakeIds(2)})

            def decode(self, ids, **kwargs):
                return answer_text

        class Model:
            embedding = types.SimpleNamespace(weight=types.SimpleNamespace(device=FakeDevice()))

            def get_input_embeddings(self):
                return self.embedding

            def generate(self, **kwargs):
                self.generation_kwargs = kwargs
                return FakeGenerated()

        row = {"id": "smoke", "category": "arithmetic", "problem": "2 + 2?", "answer": "4"}
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            inference_mode=contextlib.nullcontext,
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            model = Model()
            result = evaluate_model(Tokenizer(), model, [row], "stub", max_new_tokens=512)["summary"]
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["malformed_or_empty_count"], 0)
        self.assertEqual(result["think_tag_compliance"], 1.0)
        self.assertEqual(model.generation_kwargs["max_new_tokens"], 512)

    def test_writes_machine_and_human_readable_reports(self):
        report = {
            "config": {"benchmark": "math.jsonl", "samples": 1, "model": "stub", "seed": 42, "max_new_tokens": 256},
            "runs": {
                "base": {
                    "summary": {
                        "accuracy": 1.0, "average_latency_seconds": 0.1, "peak_vram_mb": None,
                        "average_output_tokens": 10, "malformed_or_empty_count": 0, "think_tag_compliance": 1.0,
                    },
                    "results": [{
                        "id": "p1", "category": "arithmetic", "correct": True,
                        "expected_answer": "4", "predicted_answer": "4",
                    }],
                },
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            json_path, markdown_path = _write_reports(directory, report)
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8"))["config"]["samples"], 1)
            markdown = markdown_path.read_text(encoding="utf-8")
            self.assertIn("Accuracy", markdown)
            self.assertIn("p1", markdown)


if __name__ == "__main__":
    unittest.main()
