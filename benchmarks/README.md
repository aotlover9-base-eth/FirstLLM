# Held-out math benchmark

`math_heldout.jsonl` is version 1 of a small, locally authored evaluation set
for basic arithmetic, linear algebra, geometry, number theory, probability, and
sequences. It contains 100 deterministic examples with one answer each. Keep
this file separate from the streamed training datasets used by
`train_1b_math.py` and `train_r1_reasoning.py`; update it only as a deliberate
benchmark version change so runs remain comparable.

Each UTF-8 JSONL row contains `id`, `category`, `problem`, and `answer` string
fields. IDs are stable and unique. Answers are concise exact values where
possible; geometry answers involving a circle may use `π`.
