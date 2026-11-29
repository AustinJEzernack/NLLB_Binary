# Training findings

Written by `scripts/train.py` on 2026-11-27 from `out/run2`.

- Steps completed: 12000 of 12000
- Mean s/optimizer step (training only, steps 2+): 1.257 (25.5 samples/s)
- Peak `max_memory_allocated` while training: 5.11 GiB (Phase 1 batch-8 probe: 5.23 GiB); during eval: 3.89 GiB
- Training wall time: 4.19 h; eval time: 6.6 min
- Best checkpoint: step 12000 (random EM 93.0%, CER 0.002)

Eval: greedy, 100 val samples per bucket. CER = total edit distance / total reference characters.

| Step | Val loss | natural EM | natural CER | word_salad EM | word_salad CER | random EM | random CER | `"I can finally sleep now"` |
|---|---|---|---|---|---|---|---|---|
| 500 | 3.1411 | 0.0% | 0.754 | 1.0% | 0.724 | 7.0% | 0.459 | `I cona flayed unedited` |
| 1000 | 1.6759 | 8.0% | 0.436 | 8.0% | 0.366 | 32.0% | 0.226 | `I can flyly sleep now` |
| 1500 | 1.4414 | 15.0% | 0.335 | 13.0% | 0.291 | 41.0% | 0.203 | `I can flyley sleep now` |
| 2000 | 1.3061 | 17.0% | 0.303 | 15.0% | 0.276 | 46.0% | 0.201 | `I can fully slip now` |
| 2500 | 1.2186 | 21.0% | 0.299 | 18.0% | 0.230 | 52.0% | 0.161 | `I can finally slip now` |
| 3000 | 1.1323 | 26.0% | 0.270 | 25.0% | 0.232 | 56.0% | 0.157 | `I can finally slip now` |
| 3500 | 1.0089 | 27.0% | 0.237 | 35.0% | 0.189 | 57.0% | 0.144 | `I can finally slip now` |
| 4000 | 0.9620 | 28.0% | 0.234 | 36.0% | 0.188 | 56.0% | 0.136 | `I can finally sleep now` |
| 4500 | 0.8869 | 29.0% | 0.216 | 33.0% | 0.181 | 59.0% | 0.137 | `I can finally slip now` |
| 5000 | 0.8549 | 30.0% | 0.216 | 37.0% | 0.169 | 61.0% | 0.125 | `I can finally sleep now` |
| 5500 | 0.7618 | 38.0% | 0.187 | 38.0% | 0.148 | 62.0% | 0.112 | `I can finally sleep now` |
| 6000 | 0.6672 | 37.0% | 0.157 | 40.0% | 0.135 | 65.0% | 0.090 | `I can finally sleep now` |
| 6500 | 0.5813 | 38.0% | 0.161 | 43.0% | 0.111 | 74.0% | 0.079 | `I can finally sleep now` |
| 7000 | 0.5379 | 40.0% | 0.141 | 47.0% | 0.104 | 69.0% | 0.072 | `I can finally sleep now` |
| 7500 | 0.4590 | 44.0% | 0.116 | 43.0% | 0.099 | 72.0% | 0.061 | `I can finally sleep now` |
| 8000 | 0.3685 | 46.0% | 0.097 | 57.0% | 0.075 | 77.0% | 0.041 | `I can finally sleep now` |
| 8500 | 0.3081 | 46.0% | 0.083 | 61.0% | 0.061 | 81.0% | 0.037 | `I can finally sleep now` |
| 9000 | 0.2576 | 51.0% | 0.065 | 59.0% | 0.052 | 81.0% | 0.025 | `I can finally sleep now` |
| 9500 | 0.2323 | 51.0% | 0.056 | 62.0% | 0.046 | 83.0% | 0.022 | `I can finally sleep now` |
| 10000 | 0.1854 | 58.0% | 0.044 | 62.0% | 0.043 | 87.0% | 0.014 | `I can finally sleep now` |
| 10500 | 0.1635 | 64.0% | 0.034 | 63.0% | 0.034 | 88.0% | 0.013 | `I can finally sleep now` |
| 11000 | 0.1219 | 66.0% | 0.025 | 62.0% | 0.026 | 89.0% | 0.007 | `I can finally sleep now` |
| 11500 | 0.1020 | 76.0% | 0.019 | 62.0% | 0.028 | 93.0% | 0.004 | `I can finally sleep now` |
| 12000 | 0.0917 | 78.0% | 0.013 | 68.0% | 0.019 | 93.0% | 0.002 | `I can finally sleep now` |

Run 2 = run1's step-4000 checkpoint resumed to 8000 steps (second pass over the same 128k train
set, new seeded order) with the `qbn_Bits` embedding row trainable (`--train-src-row`); the rest of
the embedding stays frozen. Rows ≤ 4000 above are copied from run1.

### `qbn_Bits` row
Moved little: L2 change 0.152 (row norm 2.997 → 3.013), max element change 0.017, cosine to the
step-4000 row 0.9987. The language-code rows average norm 9.02. So most of run 2's gain probably
comes from the extra steps, not the unfrozen row — but run 2 changed both, so this isn't proven.

## 2.6 Decode check (`out/run2/best` = step 8000)
- `"I can finally sleep now"`: exact — **PASS**
- 5 random `test.jsonl` strings (`--test 5 --seed 0`): **4/5 exact** (run1: 1/5 `best/`, 2/5 `last/`).
  The miss swaps two adjacent characters near the end (`mXZ-6` for `mXZ6-`, CER 0.026).

## Steps 8000-12000: fresh train set (`train2.jsonl`)
Resumed at step 8000 on `data/train2.jsonl` (`make_data.py --new-train train2 --seed 1`: 128k new
records, no text shared with `train.jsonl`, val or test) instead of a third pass over `train.jsonl`.
Val loss fell every eval (0.369 -> 0.092) and random EM rose 77% -> 93%, with no sign of overfitting.

Full val set (500 per bucket, `scripts/evaluate.py`) on `out/run2/best` = step 12000:
natural 74.8%, word_salad 70.6%, random 93.0% EM (CER 0.012 / 0.017 / 0.003).
Of 147 word_salad misses, 0 reorder words; nearly all misspell a rare word by 1-3 characters
(190 of 195 wrong words appear < 20 times in train). Subword targets average 1.3 chars/token on
random text but 3.6 on word_salad, which led to the char-token experiment
(`docs/TRAINING_FINDINGS_run3_char.md`).
