import argparse
import json
import random
import re
import statistics
import time
from fractions import Fraction
from pathlib import Path


DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_LORA = "checkpoints/r1_reasoning_lora"
DEFAULT_BENCHMARK = "benchmarks/math_heldout.jsonl"
SEED = 42
MAX_NEW_TOKENS = 256
SYSTEM_PROMPT = (
    "Solve the math problem carefully. Put your reasoning inside "
    "<think>...</think>, then give the result on a line beginning "
    "Final Answer:. Keep the final answer concise."
)


def load_benchmark(path, max_samples=None):
    """Load and validate JSONL benchmark rows, preserving file order."""
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be greater than zero")
    rows = []
    seen_ids = set()
    with open(path, encoding="utf-8") as benchmark_file:
        for line_number, line in enumerate(benchmark_file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            missing = {"id", "category", "problem", "answer"} - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number}: missing fields: {', '.join(sorted(missing))}")
            if not all(
                isinstance(row[field], str) and row[field].strip()
                for field in ("id", "category", "problem", "answer")
            ):
                raise ValueError(
                    f"{path}:{line_number}: id, category, problem, and answer must be non-empty strings"
                )
            if row["id"] in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate id {row['id']!r}")
            seen_ids.add(row["id"])
            rows.append(row)
            if max_samples is not None and len(rows) >= max_samples:
                break
    if not rows:
        raise ValueError(f"{path}: benchmark contains no samples")
    return rows


def _boxed_values(text):
    """Return LaTeX boxed contents, including nested braces."""
    values = []
    for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        start = match.end()
        depth = 1
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    values.append(text[start:index].strip())
                    break
    return values


def strip_trailing_control_tokens(text):
    """Remove known generation terminators at the end, preserving reasoning tags."""
    return re.sub(
        r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>))+\s*$",
        "",
        text,
    )


def _clean_candidate(candidate):
    boxes = _boxed_values(candidate)
    if boxes:
        candidate = boxes[-1]
    return candidate.strip().strip("$").strip()


def extract_answer(text):
    """Extract the final answer from common math-response conventions."""
    if not text or not text.strip():
        return None

    labels = list(
        re.finditer(
            r"(?i)(?:final\s+answer|answer)\s*:\s*([^\r\n]*)",
            text,
        )
    )
    if labels:
        return _clean_candidate(labels[-1].group(1))

    hashes = list(re.finditer(r"####\s*(.+?)\s*$", text, re.MULTILINE))
    if hashes:
        return _clean_candidate(hashes[-1].group(1))

    boxes = _boxed_values(text)
    if boxes:
        return _clean_candidate(boxes[-1])

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return _clean_candidate(lines[-1]) if lines else None


def _normalize_answer(answer):
    value = answer.strip().lower()
    value = value.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    value = value.replace(r"\left", "").replace(r"\right", "")
    value = value.replace(r"\,", "").replace(r"\!", "").replace(r"\ ", "")
    value = value.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    value = value.replace(r"\pi", "π").replace(r"\times", "*").replace(r"\cdot", "*")
    value = value.replace("×", "*")
    value = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", value)
    value = value.replace("$", "").replace(",", "")
    value = re.sub(r"\\frac\s*\{(-?\d+)\}\s*\{(-?\d+)\}", r"\1/\2", value)
    value = re.sub(r"\s+", "", value).strip(".;")
    value = re.sub(r"^[a-z]=", "", value)
    return re.sub(r"(\d+)\*π$", r"\1π", value)


def answers_match(predicted, expected):
    """Compare answers, treating simple rational forms as equivalent."""
    if predicted is None or expected is None:
        return False
    left, right = _normalize_answer(predicted), _normalize_answer(expected)
    if left == right:
        return True
    try:
        return Fraction(left) == Fraction(right)
    except (ValueError, ZeroDivisionError):
        return False


def has_valid_think_tags(text):
    """Check that the R1 reasoning block has one non-empty, ordered tag pair."""
    if not text or text.count("<think>") != 1 or text.count("</think>") != 1:
        return False
    opening, closing = text.find("<think>"), text.find("</think>")
    return opening < closing and bool(text[opening + len("<think>"):closing].strip())


def _is_malformed_or_empty(text, answer):
    if not text or not text.strip() or not answer or not answer.strip():
        return True
    has_final_marker = bool(
        re.search(r"(?i)(?:final\s+answer|answer)\s*:", text)
        or re.search(r"####\s*\S", text)
        or _boxed_values(text)
    )
    if has_final_marker:
        return False
    return not bool(
        re.search(r"\d|\\[a-z]+|π|^(?:yes|no|true|false)$", answer, re.IGNORECASE)
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen math reasoning on a held-out benchmark"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Base model ID or local path")
    parser.add_argument("--lora", default=DEFAULT_LORA, help="LoRA adapter path, or 'none' to skip")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK, help="JSONL benchmark path")
    parser.add_argument("--max_samples", type=int, default=None, help="Evaluate only the first N rows")
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help=f"Maximum generated tokens per prompt (default: {MAX_NEW_TOKENS})",
    )
    parser.add_argument("--output_dir", default="evaluation_results", help="Directory for JSON and Markdown")
    return parser.parse_args(argv)


def _seed_everything(seed):
    import torch

    random.seed(seed)
    try:
        import numpy
        numpy.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_model(model_name, lora_path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
    )
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    return tokenizer, model


def _format_prompt(tokenizer, problem):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def evaluate_model(tokenizer, model, rows, model_label, max_new_tokens=MAX_NEW_TOKENS):
    import torch

    device = model.get_input_embeddings().weight.device
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)
    results, latencies, output_lengths = [], [], []
    malformed_count = compliant_count = 0

    for row in rows:
        inputs = tokenizer(
            _format_prompt(tokenizer, row["problem"]),
            return_tensors="pt",
        ).to(device)
        input_length = inputs["input_ids"].shape[1]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=(
                    tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id
                ),
                eos_token_id=tokenizer.eos_token_id,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency = time.perf_counter() - start_time
        output_ids = generated[0, input_length:]
        output = strip_trailing_control_tokens(
            tokenizer.decode(output_ids, skip_special_tokens=False)
        ).strip()
        predicted = extract_answer(output)
        compliant = has_valid_think_tags(output)
        malformed = _is_malformed_or_empty(output, predicted)
        latencies.append(latency)
        output_lengths.append(int(output_ids.numel()))
        malformed_count += int(malformed)
        compliant_count += int(compliant)
        results.append(
            {
                "id": row["id"],
                "category": row["category"],
                "expected_answer": row["answer"],
                "predicted_answer": predicted,
                "correct": answers_match(predicted, row["answer"]),
                "latency_seconds": latency,
                "output_tokens": int(output_ids.numel()),
                "malformed_or_empty": malformed,
                "think_tags_compliant": compliant,
                "output": output,
            }
        )

    peak_vram_mb = None
    if torch.cuda.is_available():
        peak_vram_mb = round(
            max(
                torch.cuda.max_memory_allocated(index)
                for index in range(torch.cuda.device_count())
            )
            / (1024 ** 2),
            2,
        )
    summary = {
        "model": model_label,
        "samples": len(rows),
        "accuracy": sum(result["correct"] for result in results) / len(results),
        "average_latency_seconds": statistics.mean(latencies),
        "peak_vram_mb": peak_vram_mb,
        "average_output_tokens": statistics.mean(output_lengths),
        "malformed_or_empty_count": malformed_count,
        "think_tag_compliance": compliant_count / len(results),
    }
    return {"summary": summary, "results": results}


def _write_reports(output_dir, report):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    json_path = output_path / "evaluation.json"
    markdown_path = output_path / "evaluation.md"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Held-out Math Evaluation",
        "",
        f"- Benchmark: `{report['config']['benchmark']}` ({report['config']['samples']} samples)",
        f"- Base model: `{report['config']['model']}`",
        f"- Seed: {report['config']['seed']}; decoding: greedy; max new tokens: {report['config']['max_new_tokens']}",
        "",
        "| Run | Accuracy | Avg latency (s) | Peak VRAM (MB) | Avg output (tokens) | Malformed/empty | R1 tag compliance |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, run in report["runs"].items():
        summary = run["summary"]
        vram = "N/A" if summary["peak_vram_mb"] is None else f"{summary['peak_vram_mb']:.2f}"
        lines.append(
            f"| {name} | {summary['accuracy']:.1%} | "
            f"{summary['average_latency_seconds']:.3f} | {vram} | "
            f"{summary['average_output_tokens']:.1f} | "
            f"{summary['malformed_or_empty_count']} | "
            f"{summary['think_tag_compliance']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## Per-sample results",
            "",
            "| Run | ID | Category | Correct | Expected | Predicted |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for name, run in report["runs"].items():
        for result in run["results"]:
            expected = str(result["expected_answer"]).replace("|", r"\|")
            predicted = str(result["predicted_answer"] or "").replace("|", r"\|")
            correct = "yes" if result["correct"] else "no"
            lines.append(
                f"| {name} | {result['id']} | {result['category']} | "
                f"{correct} | {expected} | {predicted} |"
            )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def main(argv=None):
    args = parse_args(argv)
    if args.max_samples is not None and args.max_samples <= 0:
        raise SystemExit("--max_samples must be greater than zero")
    if args.max_new_tokens <= 0:
        raise SystemExit("--max_new_tokens must be greater than zero")
    rows = load_benchmark(args.benchmark, args.max_samples)
    _seed_everything(SEED)
    runs = {}

    print(f"Evaluating {len(rows)} prompts with {args.model}...")
    tokenizer, model = _load_model(args.model)
    runs["base"] = evaluate_model(
        tokenizer, model, rows, args.model, args.max_new_tokens
    )
    del model

    if args.lora.lower() != "none":
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _seed_everything(SEED)
        print(f"Evaluating LoRA adapter {args.lora}...")
        tokenizer, model = _load_model(args.model, args.lora)
        runs["lora"] = evaluate_model(
            tokenizer,
            model,
            rows,
            f"{args.model} + {args.lora}",
            args.max_new_tokens,
        )
        del model

    report = {
        "config": {
            "model": args.model,
            "lora": None if args.lora.lower() == "none" else args.lora,
            "benchmark": args.benchmark,
            "samples": len(rows),
            "seed": SEED,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "prompt_format": "shared system instruction + user problem via tokenizer chat template",
        },
        "runs": runs,
    }
    json_path, markdown_path = _write_reports(args.output_dir, report)
    for name, run in runs.items():
        summary = run["summary"]
        print(
            f"{name}: accuracy {summary['accuracy']:.1%}, "
            f"latency {summary['average_latency_seconds']:.3f}s, "
            f"R1 tags {summary['think_tag_compliance']:.1%}"
        )
    print(f"Reports: {json_path} and {markdown_path}")


if __name__ == "__main__":
    main()
