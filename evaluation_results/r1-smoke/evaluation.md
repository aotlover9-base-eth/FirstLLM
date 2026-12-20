# Held-out Math Evaluation

- Benchmark: `benchmarks/math_heldout.jsonl` (5 samples)
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Seed: 42; decoding: greedy; max new tokens: 256

| Run | Accuracy | Avg latency (s) | Peak VRAM (MB) | Avg output (tokens) | Malformed/empty | R1 tag compliance |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.0% | 0.888 | 2961.33 | 72.8 | 0 | 40.0% |
| lora | 0.0% | 5.264 | 3034.18 | 256.0 | 1 | 0.0% |

## Per-sample results

| Run | ID | Category | Correct | Expected | Predicted |
|---|---|---|---:|---|---|
| base | arith-001 | arithmetic | no | 45 | 45<\|im_end\|> |
| base | arith-002 | arithmetic | no | 12 | 12<\|im_end\|> |
| base | arith-003 | arithmetic | no | 56 | 56<\|im_end\|> |
| base | arith-004 | arithmetic | no | 57 | 57<\|im_end\|> |
| base | arith-005 | arithmetic | no | 10 | 10.0<\|im_end\|> |
| lora | arith-001 | arithmetic | no | 45 | Let me check if that makes sense. If I start with 18 and add 27, that's like starting at 18 and moving forward 27 steps. Each step is one unit, right? So going from 18 to 27 is 9 units up. Therefore, 18 + 27 should equal |
| lora | arith-002 | arithmetic | no | 12 | Let me start with 144 - 12 = 132. Then 132 - 12 = 120. Then 120 - 12 = 108. Then 108 - 12 = 96. Then 96 - 12 = 84. Then 84 - 12 = 72. Then 72 - 12 = 60. Then 60 - 12 = 48. Then 48 - 12 = 36. Then 36 - 12 = 24. Then 24 - 12 = 12. Wait, no! Hold |
| lora | arith-003 | arithmetic | no | 56 | Let me try that. First, 5*8. That's straightforward: five lots of eight. Well, five times eight is 40 because 8+8+8=24, and then 16 more (since 5-1=4), making 40. So 5*8 is 40. Now, 2* |
| lora | arith-004 | arithmetic | no | 57 | First, |
| lora | arith-005 | arithmetic | no | 10 | Multiplying 3 by 4 gives 12. But wait, hold on. The original problem was 2.5 times 4. If I remember correctly, sometimes people write problems like "2.5 x 4" instead of writing out all the steps. Maybe they |
