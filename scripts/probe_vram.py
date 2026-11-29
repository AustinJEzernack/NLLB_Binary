"""Phase 1.5: measure training VRAM at the tentative SPEC settings; append to SETUP_FINDINGS.md.

Settings (SPEC Decisions): full fine-tune, fp32 weights + bf16 autocast, gradient checkpointing
(use_reentrant=False), Adafactor(scale_parameter=False, relative_step=False), shared embedding frozen.
"""
import argparse
import gc
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "facebook/nllb-200-distilled-600M"
NEW_LANG = "qbn_Bits"
TGT_LANG = "eng_Latn"
GIB = 2**30


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-len", type=int, default=512)
    parser.add_argument("--tgt-len", type=int, default=96)
    parser.add_argument("--batches", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--headroom-gib", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default=str(ROOT / "docs" / "SETUP_FINDINGS.md"))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from transformers.optimization import Adafactor

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")

    if not torch.cuda.is_available():
        check("cuda.is_available()", False, "False")
        return 1

    # Free VRAM for this process once the CUDA context exists, before anything is allocated.
    torch.cuda.init()
    free0, total = torch.cuda.mem_get_info()
    print(f"INFO  VRAM free/total at start: {free0 / GIB:.2f} / {total / GIB:.2f} GiB")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.add_special_tokens({"extra_special_tokens": [NEW_LANG]}, replace_extra_special_tokens=False)
    src_lang_id = tok.convert_tokens_to_ids(NEW_LANG)
    tgt_lang_id = tok.convert_tokens_to_ids(TGT_LANG)

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    rows = model.get_input_embeddings().weight.shape[0]
    check("no embedding resize needed", src_lang_id < rows, f"id {src_lang_id} < {rows} rows")
    model.to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    shared = model.get_input_embeddings().weight
    shared.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    check("shared embedding frozen", not shared.requires_grad,
          f"trainable {n_trainable / 1e6:.1f}M of {n_total / 1e6:.1f}M params")
    check("gradient checkpointing on", model.is_gradient_checkpointing, "use_reentrant=False")

    weights_gib = torch.cuda.memory_allocated() / GIB
    print(f"INFO  weights on GPU: {weights_gib:.2f} GiB")

    # Random token ids from the ordinary vocab (skip specials at the low end, lang codes at the top).
    lo, hi = 4, tok.convert_tokens_to_ids("ace_Arab")
    eos = tok.eos_token_id

    def make_batch(bs: int):
        src = torch.randint(lo, hi, (bs, args.src_len), device="cuda")
        src[:, 0], src[:, -1] = src_lang_id, eos
        labels = torch.randint(lo, hi, (bs, args.tgt_len), device="cuda")
        labels[:, 0], labels[:, -1] = tgt_lang_id, eos
        return {"input_ids": src, "attention_mask": torch.ones_like(src), "labels": labels}

    rows_out = []
    for bs in args.batches:
        opt = Adafactor(trainable, lr=args.lr, scale_parameter=False, relative_step=False,
                        warmup_init=False)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times, oom, err = [], False, ""
        try:
            for _ in range(args.steps):
                batch = make_batch(bs)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                del batch, loss
        except torch.OutOfMemoryError as e:
            oom, err = True, str(e).splitlines()[0]
        peak_alloc = torch.cuda.max_memory_allocated() / GIB
        peak_resv = torch.cuda.max_memory_reserved() / GIB
        headroom = free0 / GIB - peak_resv
        # Steady-state s/step excludes step 1 (kernel selection, optimizer state allocation).
        steady = sum(times[1:]) / len(times[1:]) if len(times) > 1 else float("nan")
        row = {"bs": bs, "oom": oom, "peak_alloc": peak_alloc, "peak_resv": peak_resv,
               "headroom": headroom, "times": times, "steady": steady, "err": err}
        rows_out.append(row)
        status = "OOM" if oom else "ok"
        print(f"INFO  batch {bs:>2}: {status}  max_alloc {peak_alloc:.2f} GiB  "
              f"max_reserved {peak_resv:.2f} GiB  headroom {headroom:.2f} GiB  "
              f"steps {[round(t, 2) for t in times]}  steady {steady:.2f} s/step {err}")
        # Clean up before the next size.
        opt.zero_grad(set_to_none=True)
        del opt
        for p in trainable:
            p.grad = None
        gc.collect()
        torch.cuda.empty_cache()

    fits = [r for r in rows_out if not r["oom"] and r["headroom"] >= args.headroom_gib]
    best = max(fits, key=lambda r: r["bs"]) if fits else None
    b4 = next((r for r in rows_out if r["bs"] == 4), None)
    if b4 is not None:
        check("batch 4 runs without OOM", not b4["oom"],
              "OOM -> training spec must pick LoRA or a rented GPU" if b4["oom"]
              else f"max_alloc {b4['peak_alloc']:.2f} GiB")
    check(f"some batch fits with >= {args.headroom_gib} GiB headroom", best is not None,
          f"batch {best['bs']}, {best['headroom']:.2f} GiB headroom" if best else "none")

    # --- write / replace the 1.5 section of SETUP_FINDINGS.md ---
    lines = [
        "## 1.5 VRAM probe",
        "",
        f"Written by `scripts/probe_vram.py` on {date.today().isoformat()}.",
        "",
        "Settings: full fine-tune, fp32 weights + bf16 autocast, gradient checkpointing "
        "(`use_reentrant=False`), Adafactor (`scale_parameter=False, relative_step=False, "
        f"lr={args.lr}`), shared embedding frozen ({n_trainable / 1e6:.1f}M of "
        f"{n_total / 1e6:.1f}M params trainable). Random synthetic batches, source "
        f"{args.src_len} tokens (max from 1.4: ≤102 chars worst case), target {args.tgt_len} tokens "
        "(102 random chars measured at 66–91 target tokens). "
        f"{args.steps} optimizer steps per batch size.",
        "",
        f"- VRAM free / total at start: {free0 / GIB:.2f} / {total / GIB:.2f} GiB "
        "(the rest is used by the desktop, other apps, and the CUDA context)",
        f"- Model weights on GPU: {weights_gib:.2f} GiB",
        "- Headroom = free at start − `max_memory_reserved`",
        "",
        "| Batch | OOM | `max_memory_allocated` | `max_memory_reserved` | Headroom | "
        "s/step (all steps) | s/step (steps 2+) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows_out:
        ts = ", ".join(f"{t:.2f}" for t in r["times"]) or "–"
        st = "–" if r["steady"] != r["steady"] else f"{r['steady']:.2f}"
        lines.append(f"| {r['bs']} | {'**yes**' if r['oom'] else 'no'} | {r['peak_alloc']:.2f} GiB | "
                     f"{r['peak_resv']:.2f} GiB | {r['headroom']:.2f} GiB | {ts} | {st} |")
    lines.append("")
    if b4 is not None and b4["oom"]:
        lines.append("**FLAG: batch 4 OOMs. The training spec must pick LoRA or a rented GPU "
                     "(Colab/RunPod).**")
    if best:
        lines.append(f"**Answer (SPEC open question 4):** largest batch that fits with "
                     f"≥ {args.headroom_gib} GiB headroom is **{best['bs']}** "
                     f"({best['headroom']:.2f} GiB headroom, {best['steady']:.2f} s/step, "
                     f"{best['bs'] / best['steady']:.1f} samples/s).")
    else:
        lines.append(f"**Answer (SPEC open question 4):** no tested batch fits with "
                     f"≥ {args.headroom_gib} GiB headroom.")
    lines.append("")
    section = "\n".join(lines)

    out = Path(args.out)
    text = out.read_text(encoding="utf-8") if out.exists() else "# Setup findings\n"
    text = re.sub(r"\n## 1\.5 VRAM probe.*\Z", "", text, flags=re.S).rstrip("\n")
    out.write_text(text + "\n\n" + section, encoding="utf-8")
    print(f"INFO  wrote {out}")

    failed = [n for n, ok, _ in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
