# Setup findings

Written by `scripts/probe_tokenizer.py` on 2026-11-27 (model `facebook/nllb-200-distilled-600M`). `probe_vram.py` appends below.

## 1.4 Tokenizer probe

### `qbn_Bits` and embeddings
- `len(tokenizer)` before / after adding: 256204 / 256205
- `qbn_Bits` id: **256204** (`eng_Latn` = 256047)
- Embedding rows: 256206 (config `vocab_size` = 256206)
- Resize needed: **no** (id 256204 < 256206 rows)

### Tokens per 8-bit group (source side, printable ASCII 0x20–0x7E)
- min / mean / max: **3 / 3.83 / 5**
- Worst 5:
  - `'W'` 0x57 `01010111` → 5 tokens: `▁0 10 10 11 1`
  - `'_'` 0x5F `01011111` → 5 tokens: `▁0 10 11 11 1`
  - `'g'` 0x67 `01100111` → 5 tokens: `▁0 11 00 11 1`
  - `'w'` 0x77 `01110111` → 5 tokens: `▁0 11 10 11 1`
  - `"'"` 0x27 `00100111` → 4 tokens: `▁00 100 11 1`
- Each group tokenizes the same regardless of neighbours: **confirmed** (sequence length = 2 + sum of per-byte counts on all samples below).

### Target-side round-trip (encode → decode, no `<unk>`)
- Char alone: 94/95 round-trip. Failures: `' '`→`''`
- Char in context (`a{c}b`): 95/95 round-trip. Failures: none
- Chars producing `<unk>`: none
- Note: a lone space can't round-trip by itself (SentencePiece drops leading/trailing spaces), but SPEC text never has leading/trailing spaces, so the in-context result is the one that matters for space.

### Source sequence lengths (incl. `[qbn_Bits]` and `[eos]`)
| Sample | Chars | Source tokens | Tokens/char |
|---|---|---|---|
| SPEC sample | 23 | 91 | 3.96 |
| random 40 chars | 40 | 155 | 3.88 |
| random 80 chars | 80 | 294 | 3.67 |
| random 120 chars | 120 | 453 | 3.77 |

Random samples: printable ASCII, seed 0, ~15% spaces, SPEC spacing rules.

### Max text length that fits
| Source budget | Worst case (every char = max tokens) | At mean tokens/char |
|---|---|---|
| 512 | 102 chars | ~133 chars |
| 1024 | 204 chars | ~266 chars |

### Answers to SPEC open questions
1. **Tokens per 8-bit group:** 3–5, mean 3.83. Safe max text length: 102 chars at 512 source tokens, 204 at 1024.
2. **Printable ASCII as targets:** all 95 round-trip in context, no `<unk>`; exclude none.
3. **`qbn_Bits` id:** 256204; embedding resize not needed (256206 rows).

## 1.5 VRAM probe

Written by `scripts/probe_vram.py` on 2026-11-27.

Settings: full fine-tune, fp32 weights + bf16 autocast, gradient checkpointing (`use_reentrant=False`), Adafactor (`scale_parameter=False, relative_step=False, lr=0.0001`), shared embedding frozen (352.7M of 615.1M params trainable). Random synthetic batches, source 512 tokens (max from 1.4: ≤102 chars worst case), target 96 tokens (102 random chars measured at 66–91 target tokens). 3 optimizer steps per batch size.

- VRAM free / total at start: 6.87 / 7.93 GiB (the rest is used by the desktop, other apps, and the CUDA context)
- Model weights on GPU: 2.30 GiB
- Headroom = free at start − `max_memory_reserved`

| Batch | OOM | `max_memory_allocated` | `max_memory_reserved` | Headroom | s/step (all steps) | s/step (steps 2+) |
|---|---|---|---|---|---|---|
| 4 | no | 4.35 GiB | 4.75 GiB | 2.12 GiB | 1.00, 0.33, 0.33 | 0.33 |
| 8 | no | 5.23 GiB | 6.01 GiB | 0.85 GiB | 0.55, 0.49, 0.48 | 0.48 |
| 16 | **yes** | 7.01 GiB | 7.07 GiB | -0.21 GiB | – | – |

**Answer (SPEC open question 4):** largest batch that fits with ≥ 0.5 GiB headroom is **8** (0.85 GiB headroom, 0.48 s/step, 16.5 samples/s).
