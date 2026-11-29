# Training findings

Written by `scripts/train.py` on 2026-11-27 from `C:/dev/NLLB_Binary/out/run1`.

- Steps completed: 4000 of 4000
- Mean s/optimizer step (training only, steps 2+): 1.255 (25.5 samples/s)
- Peak `max_memory_allocated` while training: 5.10 GiB (Phase 1 batch-8 probe: 5.23 GiB); during eval: 3.89 GiB
- Training wall time: 1.39 h; eval time: 2.3 min
- Best checkpoint: step 3500 (random EM 57.0%, CER 0.144)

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

Note: the run was interrupted at step 1500 (Claude Code stopped the background shell for low system
RAM during a checkpoint save) and resumed from `last/` at step 1000. Steps 1000–1500 were retrained;
the table above is from the resumed run for steps ≥ 1500.

## 2.6 Decode check (`scripts/decode.py --compare`)

| Checkpoint | `"I can finally sleep now"` | 5 random `test.jsonl` strings (`--test 5 --seed 0`) |
|---|---|---|
| `best/` (step 3500) | `I can finally slip now` — **FAIL** | 1/5 exact |
| `last/` (step 4000) | exact — PASS | 2/5 exact |

Every failure on the random strings is correct for roughly the first 55–60 characters and then
goes wrong near the end: small slips (`Tgq9U E` for `Tgq9UG D`), dropped or garbled tails, and on
the longest string a collapse into repetition (`M6M6xM6`, `U1U1U1`). Errors look position-dependent
(the model loses its place in long sources), not character-dependent. Phase 3 should measure EM/CER
by length.
