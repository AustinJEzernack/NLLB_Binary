# NLLB Binary: teaching a translation model to read binary

This project fine-tunes Meta's [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
to translate space-separated 8-bit binary into English. Binary is treated as one more source
language with its own code, `qbn_Bits`.

```
01001000 01101001 00100000 01110100 01101000 01100101 01110010 01100101   ->   Hi there
```

A one-line Python decoder does this perfectly, so the point isn't to beat it. The question is
whether a neural translation model can learn an exact, character-level code. That means no
guessing from context, including on random strings where there's no context to guess from.

## Results

The final model is the step-14000 checkpoint. It was scored once on a held-out test set of 1,500
strings, 500 per bucket.

| Bucket | What it is | Exact match | Character error rate |
|---|---|---|---|
| natural | Sentences from Wikipedia text | 97.8% | 0.04% |
| word_salad | Real words in random order | 99.6% | 0.01% |
| random | Random printable ASCII | 99.8% | 0.01% |
| **all** | | **99.07%** | **0.03%** |

Strings are 1–100 characters of printable ASCII.

### What made the difference

Training went through three stages, all at the same learning rate (1e-4):

1. **Steps 0–8000.** The model learned the task on subword targets, the normal NLLB English
   tokens.
2. **Steps 8000–12000.** It trained on a fresh set of examples. Random strings reached 93% on
   the validation set, but word salad stalled at about 70%.
3. **Steps 12000–14000.** Each target character became one token. Word salad jumped from 70.6%
   to 99.6% on the full validation set.

In the stage-2 misses the model read the bits correctly but picked the wrong subword chunk, for
example a real word that is a few letters off. With one token per character, that kind of
mistake can't happen.

A control run trained for the same 2,000 steps on the same data with subword targets. It
reached only 83.9% overall, versus 98.0% with character targets, so the gain comes from the
target change, not from extra training. Details are in
[`docs/TRAINING_FINDINGS_run3_char.md`](docs/TRAINING_FINDINGS_run3_char.md).

### Known limitations

- **Long strings.** Most remaining misses are in the last word of strings near 100 characters.
  Long inputs are 380–500 source tokens, and the model sometimes loses its place near the end.
- **ASCII only.** It was trained only on printable ASCII (0x20–0x7E), so UTF-8 multibyte
  characters, emoji and control bytes are out of scope.
- **Spaced input only.** Each 8-bit group must be separated by a space. Unspaced binary hasn't
  been tested.
- **Up to about 100 characters.** Longer inputs are untested. The app rejects anything over 512
  input tokens, which is about 100 characters.
- **Binary to English only.** The model doesn't translate English to binary.

## Setup

Tested on Windows 11 with Python 3.12, an RTX 5060 (8 GB), torch 2.11 (CUDA 12.8) and
transformers 5.24.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Install torch first, from the CUDA index. `requirements.txt` leaves torch out on purpose so pip
can't replace the CUDA build with a CPU-only one. Exact versions are in `requirements.lock.txt`.

## Usage

The scripts default to the final model in `out/run3_char/last`. Use `--model` to point at
another checkpoint.

```powershell
# Decode binary from the command line (--compare also shows the exact answer)
python scripts/decode.py "01001000 01101001" --compare

# Local test page at http://127.0.0.1:7860 (runs on your GPU; nothing leaves the machine)
python scripts/app.py

# Score a checkpoint on a whole split (exact match and CER per bucket, plus every miss)
python scripts/evaluate.py --model out/run3_char/last --file test.jsonl
```

## Reproducing the data and training

The data isn't in the repo because the source text (wikitext) is CC BY-SA. It regenerates
exactly from a fixed seed:

```powershell
python scripts/make_data.py                              # data/train, val, test .jsonl (seed 0)
python scripts/make_data.py --new-train train2 --seed 1  # data/train2.jsonl, no overlap with the others
```

Run a smoke test first with `python scripts/train.py --smoke`: 40 steps on a slice, then
checks. The full config, every decision and the reasons for it are in
[`docs/SPEC.md`](docs/SPEC.md). The step-by-step run history is in
[`docs/ROADMAP.md`](docs/ROADMAP.md) and the `docs/TRAINING_FINDINGS*.md` files.

These settings are fixed across all stages:

- Adafactor, lr 1e-4, 200 warm-up steps then constant.
- Batch 8 × 4 gradient accumulation.
- bf16 autocast and gradient checkpointing.
- The shared embedding is frozen. Only the new `qbn_Bits` row is trainable, from step 4000.

On an RTX 5060, one optimizer step takes about 1.3 s with real data.

## Repository layout

| Path | What it is |
|---|---|
| `bits_model.py` | Model and tokenizer loading, batching, loss, generation, character-target mode |
| `binary_codec.py` | The exact text ↔ binary codec (ground truth) |
| `scripts/make_data.py` | Generates the train, validation and test sets |
| `scripts/train.py` | Training loop with checkpoints, resume, evals and stop rules |
| `scripts/evaluate.py` | Full-split scoring |
| `scripts/decode.py` | Command-line decoder |
| `scripts/app.py`, `scripts/app.html` | Local browser test page |
| `scripts/check_*.py`, `scripts/probe_*.py` | Environment, tokenizer and VRAM probes |
| `docs/` | Spec, roadmap and findings from each run |

## License

- **Code:** MIT, see [`LICENSE`](LICENSE).
- **Model weights:** NLLB-200 is licensed CC-BY-NC 4.0, so the fine-tuned model is
  **non-commercial only**.
- **Data:** generated from wikitext (CC BY-SA). It isn't distributed here; regenerate it with
  `make_data.py`.
