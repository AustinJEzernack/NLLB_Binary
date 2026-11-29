"""Phase 1.4: probe how NLLB tokenizes binary; write docs/SETUP_FINDINGS.md."""
import argparse
import random
import statistics
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from binary_codec import binary_to_text, text_to_binary  # noqa: E402

MODEL_ID = "facebook/nllb-200-distilled-600M"
NEW_LANG = "qbn_Bits"
TGT_LANG = "eng_Latn"
PRINTABLE = [chr(b) for b in range(0x20, 0x7F)]
SAMPLE_TEXT = "I can finally sleep now"


def random_text(rng: random.Random, n: int) -> str:
    """Random printable ASCII of length n, no leading/trailing/double spaces (SPEC data shape)."""
    no_space = [c for c in PRINTABLE if c != " "]
    out: list[str] = []
    for i in range(n):
        if 0 < i < n - 1 and out[-1] != " " and rng.random() < 0.15:
            out.append(" ")
        else:
            out.append(rng.choice(no_space))
    return "".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "docs" / "SETUP_FINDINGS.md"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    len_before = len(tok)
    n_added = tok.add_special_tokens({"extra_special_tokens": [NEW_LANG]},
                                     replace_extra_special_tokens=False)
    new_id = tok.convert_tokens_to_ids(NEW_LANG)
    check(f"{NEW_LANG} added", n_added == 1 and new_id != tok.unk_token_id,
          f"added={n_added}, id={new_id}")
    eng_id = tok.convert_tokens_to_ids(TGT_LANG)
    check(f"{TGT_LANG} still resolves", eng_id != tok.unk_token_id, f"id={eng_id}")

    # Embedding rows: load on CPU (no need for GPU here).
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    emb_rows = model.get_input_embeddings().weight.shape[0]
    cfg_vocab = model.config.vocab_size
    resize_needed = new_id >= emb_rows
    del model

    tok.src_lang = NEW_LANG
    tok.tgt_lang = TGT_LANG

    # --- per-byte source token counts and target round-trip ---
    per_char: dict[str, dict] = {}
    for c in PRINTABLE:
        group = text_to_binary(c)
        src_ids = tok(group, add_special_tokens=False)["input_ids"]
        tgt_ids = tok(text_target=c, add_special_tokens=False)["input_ids"]
        decoded = tok.decode(tgt_ids, skip_special_tokens=True)
        # In context: chars never stand alone at a boundary when they are a space.
        ctx = f"a{c}b"
        ctx_ids = tok(text_target=ctx, add_special_tokens=False)["input_ids"]
        ctx_dec = tok.decode(ctx_ids, skip_special_tokens=True)
        per_char[c] = {
            "group": group,
            "src_tokens": len(src_ids),
            "src_pieces": tok.convert_ids_to_tokens(src_ids),
            "alone_ok": decoded == c and tok.unk_token_id not in tgt_ids,
            "alone_dec": decoded,
            "ctx_ok": ctx_dec == ctx and tok.unk_token_id not in ctx_ids,
            "ctx_dec": ctx_dec,
            "unk": tok.unk_token_id in tgt_ids or tok.unk_token_id in ctx_ids,
        }

    counts = [v["src_tokens"] for v in per_char.values()]
    tmin, tmax, tmean = min(counts), max(counts), statistics.mean(counts)
    worst5 = sorted(per_char.items(), key=lambda kv: -kv[1]["src_tokens"])[:5]
    alone_fail = [c for c, v in per_char.items() if not v["alone_ok"]]
    ctx_fail = [c for c, v in per_char.items() if not v["ctx_ok"]]
    unk_chars = [c for c, v in per_char.items() if v["unk"]]

    # --- full-sequence source counts (with [qbn_Bits] ... [eos]) ---
    rng = random.Random(args.seed)
    samples = [("SPEC sample", SAMPLE_TEXT)] + [
        (f"random {n} chars", random_text(rng, n)) for n in (40, 80, 120)]
    seq_rows = []
    additive_ok = True
    prefix_ok = True
    for label, text in samples:
        bits = text_to_binary(text)
        assert binary_to_text(bits) == text
        ids = tok(bits)["input_ids"]
        prefix_ok &= ids[0] == new_id and ids[-1] == tok.eos_token_id
        predicted = 2 + sum(per_char[c]["src_tokens"] for c in text)
        additive_ok &= predicted == len(ids)
        seq_rows.append((label, len(text), len(ids), predicted, len(ids) / len(text)))
    check("source format is [qbn_Bits] X [eos]", prefix_ok,
          f"first id={tok(text_to_binary('Hi'))['input_ids'][0]}, expected {new_id}")
    check("seq tokens == 2 + sum(per-byte tokens) (bytes tokenize independently)",
          additive_ok, "; ".join(f"{r[0]}: {r[2]} vs {r[3]}" for r in seq_rows))

    def max_chars(budget: int, per: float) -> int:
        return int((budget - 2) // per)

    fit = {L: (max_chars(L, tmax), max_chars(L, tmean)) for L in (512, 1024)}

    # --- write findings ---
    lines = [
        "# Setup findings",
        "",
        f"Written by `scripts/probe_tokenizer.py` on {date.today().isoformat()} "
        f"(model `{MODEL_ID}`). `probe_vram.py` appends below.",
        "",
        "## 1.4 Tokenizer probe",
        "",
        "### `qbn_Bits` and embeddings",
        f"- `len(tokenizer)` before / after adding: {len_before} / {len(tok)}",
        f"- `qbn_Bits` id: **{new_id}** (`eng_Latn` = {eng_id})",
        f"- Embedding rows: {emb_rows} (config `vocab_size` = {cfg_vocab})",
        f"- Resize needed: **{'yes' if resize_needed else 'no'}** "
        f"(id {new_id} {'>=' if resize_needed else '<'} {emb_rows} rows)",
        "",
        "### Tokens per 8-bit group (source side, printable ASCII 0x20–0x7E)",
        f"- min / mean / max: **{tmin} / {tmean:.2f} / {tmax}**",
        "- Worst 5:",
    ]
    for c, v in worst5:
        lines.append(f"  - `{c!r}` 0x{ord(c):02X} `{v['group']}` → {v['src_tokens']} "
                     f"tokens: `{' '.join(v['src_pieces'])}`")
    lines += [
        f"- Each group tokenizes the same regardless of neighbours: "
        f"**{'confirmed' if additive_ok else 'NOT confirmed'}** "
        "(sequence length = 2 + sum of per-byte counts on all samples below).",
        "",
        "### Target-side round-trip (encode → decode, no `<unk>`)",
        f"- Char alone: {95 - len(alone_fail)}/95 round-trip. Failures: "
        + (", ".join(f"`{c!r}`→`{per_char[c]['alone_dec']!r}`" for c in alone_fail) or "none"),
        f"- Char in context (`a{{c}}b`): {95 - len(ctx_fail)}/95 round-trip. Failures: "
        + (", ".join(f"`{c!r}`: `a{c}b`→`{per_char[c]['ctx_dec']!r}`" for c in ctx_fail) or "none"),
        f"- Chars producing `<unk>`: " + (", ".join(f"`{c!r}`" for c in unk_chars) or "none"),
        "- Note: a lone space can't round-trip by itself (SentencePiece drops leading/trailing "
        "spaces), but SPEC text never has leading/trailing spaces, so the in-context result is "
        "the one that matters for space.",
        "",
        "### Source sequence lengths (incl. `[qbn_Bits]` and `[eos]`)",
        "| Sample | Chars | Source tokens | Tokens/char |",
        "|---|---|---|---|",
    ]
    for label, n, ntok, _, per in seq_rows:
        lines.append(f"| {label} | {n} | {ntok} | {per:.2f} |")
    lines += [
        f"\nRandom samples: printable ASCII, seed {args.seed}, ~15% spaces, SPEC spacing rules.",
        "",
        "### Max text length that fits",
        "| Source budget | Worst case (every char = max tokens) | At mean tokens/char |",
        "|---|---|---|",
    ]
    for L, (worst, mean_) in fit.items():
        lines.append(f"| {L} | {worst} chars | ~{mean_} chars |")
    lines += [
        "",
        "### Answers to SPEC open questions",
        f"1. **Tokens per 8-bit group:** {tmin}–{tmax}, mean {tmean:.2f}. Safe max text length: "
        f"{fit[512][0]} chars at 512 source tokens, {fit[1024][0]} at 1024.",
        f"2. **Printable ASCII as targets:** "
        + ("all 95 round-trip in context, no `<unk>`; exclude none."
           if not ctx_fail and not unk_chars else
           f"exclude {', '.join(f'`{c!r}`' for c in sorted(set(ctx_fail) | set(unk_chars)))} "
           "(fail to round-trip in context or produce `<unk>`)."),
        f"3. **`qbn_Bits` id:** {new_id}; embedding resize "
        f"{'needed' if resize_needed else 'not needed'} ({emb_rows} rows).",
        "",
    ]
    out = Path(args.out)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"INFO  wrote {out}")
    print(f"INFO  tokens/group min/mean/max = {tmin}/{tmean:.2f}/{tmax}; "
          f"alone fails={alone_fail!r}; ctx fails={ctx_fail!r}; unk={unk_chars!r}")

    failed = [n for n, ok, _ in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
