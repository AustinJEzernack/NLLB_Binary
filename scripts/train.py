"""Phase 2.3: fine-tune NLLB-200 distilled 600M on binary -> English with the SPEC config.

  python scripts/train.py --smoke            # 2.4: 40 steps on a slice, eval, smoke checks
  python scripts/train.py                    # 2.5: full run, 4000 steps -> out/run1/
  python scripts/train.py --resume           # continue from <out>/last/
"""
import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from binary_codec import text_to_binary  # noqa: E402
import bits_model as bm  # noqa: E402

# SPEC tentative config. Changes need the user's OK.
CFG = {
    "seed": 0,
    "model": bm.MODEL_ID,
    "lr": 1e-4,
    "warmup_steps": 200,
    "schedule": "linear warmup then constant",
    "optimizer": "Adafactor(scale_parameter=False, relative_step=False, warmup_init=False)",
    "precision": "fp32 weights, bf16 autocast",
    "batch_size": 8,
    "grad_accum": 4,
    "total_steps": 4000,
    "max_src_tokens": bm.MAX_SRC_TOKENS,
    "max_tgt_tokens": bm.MAX_TGT_TOKENS,
    "eval_every": 500,
    "eval_per_bucket": 100,
    "eval_batch": 16,
    "max_new_tokens": 128,
    "log_every": 50,
    "best_metric": "random exact match (tie-break: lower random CER)",
    "loss": "bits_model.seq2seq_loss: lm_head + CE in checkpointed 128-token chunks",
}
SMOKE = {"total_steps": 40, "log_every": 5, "eval_every": 40, "train_slice": 40 * 8 * 4}
BUCKETS = ("natural", "word_salad", "random")
PROBE_TEXT = "I can finally sleep now"
PHASE1_PEAK_GIB = 5.23


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def eval_set(val: list[dict], per_bucket: int) -> list[dict]:
    out = []
    for b in BUCKETS:
        out += [r for r in val if r["bucket"] == b][:per_bucket]
    return out


def evaluate(model, tok, recs: list[dict], cfg: dict) -> dict:
    import torch

    model.eval()
    loss_sum, n_tok = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(recs), cfg["eval_batch"]):
            chunk = recs[i:i + cfg["eval_batch"]]
            batch = bm.encode_batch(tok, [r["binary"] for r in chunk], [r["text"] for r in chunk])
            loss, n = bm.seq2seq_loss(model, batch, return_count=True)
            loss_sum += loss.item() * n
            n_tok += n
    preds = bm.generate(model, tok, [r["binary"] for r in recs] + [text_to_binary(PROBE_TEXT)],
                        batch_size=cfg["eval_batch"], max_new_tokens=cfg["max_new_tokens"])
    probe = preds.pop()
    row = {"val_loss": loss_sum / n_tok, "probe": probe}
    for b in BUCKETS:
        idx = [i for i, r in enumerate(recs) if r["bucket"] == b]
        em, cer = bm.score([preds[i] for i in idx], [recs[i]["text"] for i in idx])
        row[f"{b}_em"], row[f"{b}_cer"] = em, cer
    model.train()
    return row


def save_ckpt(model, tok, dest: Path, extra: dict | None = None) -> None:
    """Write to <dest>.tmp, then swap in, so a crash mid-save never leaves a half checkpoint."""
    import torch

    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    if extra is not None:
        torch.save(extra, tmp / "trainer_state.pt")
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)


def fmt_row(step: int, r: dict) -> str:
    parts = [f"step {step:>5}", f"val_loss {r['val_loss']:.4f}"]
    parts += [f"{b} EM {r[f'{b}_em']:.1%} CER {r[f'{b}_cer']:.3f}" for b in BUCKETS]
    return " | ".join(parts) + f" | probe {r['probe']!r}"


def write_findings(path: Path, out: Path, hist: list[dict], state: dict, stop_reason: str) -> None:
    lines = [
        "# Training findings",
        "",
        f"Written by `scripts/train.py` on {date.today().isoformat()} from `{out.as_posix()}`.",
        "",
        f"- Steps completed: {state['step']} of {state['total_steps']}"
        + (f" — **stopped: {stop_reason}**" if stop_reason else ""),
        f"- Mean s/optimizer step (training only, steps 2+): {state['s_per_step']:.3f} "
        f"({state['cfg']['batch_size'] * state['cfg']['grad_accum'] / state['s_per_step']:.1f} samples/s)",
        f"- Peak `max_memory_allocated` while training: {state['train_peak_gib']:.2f} GiB "
        f"(Phase 1 batch-8 probe: {PHASE1_PEAK_GIB} GiB); during eval: {state['eval_peak_gib']:.2f} GiB",
        f"- Training wall time: {state['train_seconds'] / 3600:.2f} h; eval time: "
        f"{state['eval_seconds'] / 60:.1f} min",
        f"- Best checkpoint: step {state['best']['step']} "
        f"(random EM {state['best']['em']:.1%}, CER {state['best']['cer']:.3f})",
        "",
        f"Eval: greedy, {state['cfg']['eval_per_bucket']} val samples per bucket. "
        "CER = total edit distance / total reference characters.",
        "",
        "| Step | Val loss | natural EM | natural CER | word_salad EM | word_salad CER | "
        "random EM | random CER | `\"I can finally sleep now\"` |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for h in hist:
        lines.append(f"| {h['step']} | {h['val_loss']:.4f} | "
                     + " | ".join(f"{h[f'{b}_em']:.1%} | {h[f'{b}_cer']:.3f}" for b in BUCKETS)
                     + f" | `{h['probe'].replace('|', '/')}` |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="40 steps on a small train slice + checks")
    parser.add_argument("--resume", action="store_true", help="resume from <out>/last/")
    parser.add_argument("--out", default=None, help="run dir (default out/run1, or out/smoke with --smoke)")
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--findings", default=None,
                        help="written at the end of a full (non-smoke) run (default docs/TRAINING_FINDINGS.md for run1, docs/TRAINING_FINDINGS_<out name>.md otherwise)")
    parser.add_argument("--total-steps", type=int, default=None,
                        help="with --resume: extend the run to this many total steps (needs the user's OK)")
    parser.add_argument("--train-file", default=None,
                        help="train jsonl inside --data (default train.jsonl; with --resume, switches the "
                             "dataset from the current step on and is remembered for later resumes)")
    parser.add_argument("--train-src-row", action="store_true",
                        help="also train the qbn_Bits embedding row (rest of the embedding stays frozen)")
    parser.add_argument("--val-file", default=None,
                        help="val jsonl inside --data (default val.jsonl). With --resume, a change is scored "
                             "on the resumed model first, and that score becomes the new best baseline")
    parser.add_argument("--eval-per-bucket", type=int, default=None,
                        help="val samples per bucket for each eval (default 100); same baseline rule on change")
    parser.add_argument("--char-targets", action="store_true",
                        help="one character per target token from the current step on (remembered); with "
                             "--resume, the model is re-scored first and that becomes the new best baseline")
    parser.add_argument("--stop-after", type=int, default=None,
                        help="stop (and save last/) after this many total steps; for testing resume")
    args = parser.parse_args()

    import torch
    from transformers.optimization import Adafactor

    cfg = dict(CFG)
    if args.smoke:
        cfg.update({k: v for k, v in SMOKE.items()})
    out = Path(args.out or (ROOT / "out" / ("smoke" if args.smoke else "run1")))
    out.mkdir(parents=True, exist_ok=True)
    last_dir, best_dir = out / "last", out / "best"
    if args.findings is None:
        name = "TRAINING_FINDINGS.md" if out.name == "run1" else f"TRAINING_FINDINGS_{out.name}.md"
        args.findings = str(ROOT / "docs" / name)

    if not torch.cuda.is_available():
        print("FAIL  cuda.is_available()  (False)")
        return 1

    if args.resume:
        if not last_dir.exists():
            print(f"FAIL  --resume  (no {last_dir})")
            return 1
        tok = bm.load_tokenizer(str(last_dir))
        model = bm.load_model("cuda", path=str(last_dir), tok=tok)
        state = torch.load(last_dir / "trainer_state.pt", weights_only=False)
        cfg = state["cfg"]
        opt_state, rng_cpu, rng_cuda = state.pop("optimizer"), state.pop("rng_cpu"), state.pop("rng_cuda")
        print(f"INFO  resumed from {last_dir} at step {state['step']}")
        if args.total_steps is not None:
            cfg["total_steps"] = state["total_steps"] = args.total_steps
            print(f"INFO  total steps set to {args.total_steps}")
    else:
        if last_dir.exists():
            print(f"FAIL  {last_dir} exists; pass --resume or choose another --out")
            return 1
        torch.manual_seed(cfg["seed"])
        random.seed(cfg["seed"])
        tok = bm.load_tokenizer()
        model = bm.load_model("cuda", tok=tok)
        state = {"step": 0, "total_steps": cfg["total_steps"], "cfg": cfg, "hist": [],
                 "best": {"step": None, "em": -1.0, "cer": math.inf}, "train_peak_gib": 0.0,
                 "eval_peak_gib": 0.0, "train_seconds": 0.0, "eval_seconds": 0.0,
                 "step_times": [], "step_losses": []}
        with open(out / "log.csv", "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "lr", "s_per_step", "elapsed_s", "peak_alloc_gib"])

    if args.train_file and args.train_file != cfg.get("train_file", "train.jsonl"):
        cfg.setdefault("train_file_history", [[0, cfg.get("train_file", "train.jsonl")]])
        cfg["train_file_history"].append([state["step"], args.train_file])
        cfg["train_file"] = args.train_file
    train_file = cfg.get("train_file", "train.jsonl")
    eval_changed = False
    if args.char_targets and cfg.get("target_mode", "subword") != "char":
        cfg.setdefault("target_mode_history", [[0, cfg.get("target_mode", "subword")]])
        cfg["target_mode_history"].append([state["step"], "char"])
        cfg["target_mode"] = "char"
        cfg["max_tgt_tokens"] = bm.MAX_TGT_TOKENS_CHAR
        eval_changed = args.resume
        print(f"INFO  target tokens: (from step, mode) {cfg['target_mode_history']}")
    bm.set_target_mode(cfg.get("target_mode", "subword"))
    new_eval = (args.val_file or cfg.get("val_file", "val.jsonl"),
                args.eval_per_bucket or cfg["eval_per_bucket"])
    if new_eval != (cfg.get("val_file", "val.jsonl"), cfg["eval_per_bucket"]):
        cfg.setdefault("eval_history", [[0, cfg.get("val_file", "val.jsonl"), cfg["eval_per_bucket"]]])
        cfg["eval_history"].append([state["step"], *new_eval])
        cfg["val_file"], cfg["eval_per_bucket"] = new_eval
        eval_changed = eval_changed or args.resume
        print(f"INFO  eval set changed: (from step, val file, per bucket) {cfg['eval_history']}")
    train = read_jsonl(Path(args.data) / train_file)
    val = read_jsonl(Path(args.data) / cfg.get("val_file", "val.jsonl"))
    if args.smoke:
        train = train[:cfg["train_slice"]]
    evalrecs = eval_set(val, cfg["eval_per_bucket"])
    per_step = cfg["batch_size"] * cfg["grad_accum"]
    print(f"INFO  train {train_file}: {len(train)} records ({len(train) / per_step:.0f} optimizer steps "
          f"per pass), eval {len(evalrecs)} val records, {cfg['total_steps']} steps -> {out}"
          + (f"; dataset history (from step, file): {cfg['train_file_history']}"
             if "train_file_history" in cfg else ""))
    if not args.resume:
        (out / "config.json").write_text(json.dumps({**cfg, "train_records": len(train),
                                                     "data": str(Path(args.data))}, indent=2))

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = Adafactor(trainable, lr=cfg["lr"], scale_parameter=False, relative_step=False,
                    warmup_init=False)
    if args.train_src_row and not cfg.get("train_src_row"):
        cfg["train_src_row"] = True
        cfg["train_src_row_from_step"] = state["step"]
    src_row = None
    if cfg.get("train_src_row"):
        src_row = bm.attach_src_row(model)
        # Separate param group, so an optimizer state saved without it still loads.
        if args.resume and len(opt_state["param_groups"]) == 2:
            opt.add_param_group({"params": [src_row]})
            opt.load_state_dict(opt_state)
        else:
            if args.resume:
                opt.load_state_dict(opt_state)
            opt.add_param_group({"params": [src_row]})
        print(f"INFO  qbn_Bits row trainable (from step {cfg['train_src_row_from_step']}), "
              f"norm {src_row.norm().item():.4f}")
    elif args.resume:
        opt.load_state_dict(opt_state)
    if args.resume:
        torch.set_rng_state(rng_cpu)
        torch.cuda.set_rng_state(rng_cuda)
        del opt_state
    print(f"INFO  trainable {sum(p.numel() for p in trainable) / 1e6:.1f}M params")

    _perm_cache: dict[int, list[int]] = {}

    def micro_batch(idx: int) -> list[dict]:
        """Micro-batch idx of a seeded per-pass permutation, so resume reproduces the order."""
        per_pass = len(train) // cfg["batch_size"]
        epoch, pos = divmod(idx, per_pass)
        if epoch not in _perm_cache:
            g = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch)
            _perm_cache.clear()
            _perm_cache[epoch] = torch.randperm(len(train), generator=g).tolist()
        perm = _perm_cache[epoch]
        return [train[i] for i in perm[pos * cfg["batch_size"]:(pos + 1) * cfg["batch_size"]]]

    def trainer_state() -> dict:
        return {**state, "optimizer": opt.state_dict(), "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state()}

    def summarize() -> None:
        times = state["step_times"][1:] or state["step_times"]
        state["s_per_step"] = sum(times) / max(1, len(times))

    if eval_changed:
        # Scores on the old and new eval sets are not comparable: re-score the resumed model, make that
        # the best to beat, and keep the old best/ checkpoint under another name.
        te = time.perf_counter()
        row = {"step": state["step"], **evaluate(model, tok, evalrecs, cfg)}
        state["eval_seconds"] += time.perf_counter() - te
        state["hist"].append(row)
        print("EVAL  " + fmt_row(state["step"], row) + "  (baseline on the new eval set)", flush=True)
        with open(out / "eval.csv", "a", newline="") as f:
            csv.DictWriter(f, fieldnames=list(row)).writerow(row)
        if best_dir.exists():
            old = out / f"best_until_step{state['step']}"
            best_dir.rename(old)
            print(f"INFO  previous best/ moved to {old}")
        state["best"] = {"step": state["step"], "em": row["random_em"], "cer": row["random_cer"]}
        save_ckpt(model, tok, best_dir)
        (best_dir / "metrics.json").write_text(json.dumps(row, indent=2))
        save_ckpt(model, tok, last_dir, trainer_state())
        print(f"INFO  baseline saved as {best_dir}; saved {last_dir}", flush=True)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    window_loss, window_time = [], []
    stop_reason = ""
    t_start = time.perf_counter()
    try:
        while state["step"] < cfg["total_steps"]:
            if args.stop_after is not None and state["step"] >= args.stop_after:
                save_ckpt(model, tok, last_dir, trainer_state())
                print(f"INFO  --stop-after {args.stop_after}: saved {last_dir}")
                return 0
            step = state["step"]
            lr = cfg["lr"] * min(1.0, (step + 1) / cfg["warmup_steps"])
            for g in opt.param_groups:
                g["lr"] = lr
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_acc = 0.0
            for k in range(cfg["grad_accum"]):
                recs = micro_batch(step * cfg["grad_accum"] + k)
                batch = bm.encode_batch(tok, [r["binary"] for r in recs], [r["text"] for r in recs])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = bm.seq2seq_loss(model, batch)
                (loss / cfg["grad_accum"]).backward()
                loss_acc += loss.detach().float().item() / cfg["grad_accum"]
                del batch, loss
            opt.step()
            opt.zero_grad(set_to_none=True)
            if src_row is not None:
                bm.sync_src_row(model, src_row)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            state["step"] = step = step + 1
            state["train_seconds"] += dt
            state["step_times"].append(dt)
            state["step_losses"].append(loss_acc)
            window_loss.append(loss_acc)
            window_time.append(dt)

            if step % cfg["log_every"] == 0:
                peak = torch.cuda.max_memory_allocated() / bm.GIB
                state["train_peak_gib"] = max(state["train_peak_gib"], peak)
                wl, wt = sum(window_loss) / len(window_loss), sum(window_time) / len(window_time)
                elapsed = time.perf_counter() - t_start
                print(f"step {step:>5}  loss {wl:.4f}  lr {lr:.2e}  {wt:.3f} s/step  "
                      f"peak {peak:.2f} GiB  elapsed {elapsed / 60:.1f} min", flush=True)
                with open(out / "log.csv", "a", newline="") as f:
                    csv.writer(f).writerow([step, f"{wl:.5f}", f"{lr:.3e}", f"{wt:.4f}",
                                            f"{elapsed:.1f}", f"{peak:.3f}"])
                window_loss, window_time = [], []

            if step % cfg["eval_every"] == 0 or step == cfg["total_steps"]:
                state["train_peak_gib"] = max(state["train_peak_gib"],
                                              torch.cuda.max_memory_allocated() / bm.GIB)
                torch.cuda.reset_peak_memory_stats()
                te = time.perf_counter()
                row = {"step": step, **evaluate(model, tok, evalrecs, cfg)}
                state["eval_seconds"] += time.perf_counter() - te
                state["eval_peak_gib"] = max(state["eval_peak_gib"],
                                             torch.cuda.max_memory_allocated() / bm.GIB)
                torch.cuda.reset_peak_memory_stats()
                state["hist"].append(row)
                print("EVAL  " + fmt_row(step, row), flush=True)
                norm, mean_other = bm.row_norms(model, tok)
                print(f"INFO  qbn_Bits row norm {norm:.4f} (language-code mean {mean_other:.4f})")
                with open(out / "eval.csv", "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if f.tell() == 0:
                        w.writeheader()
                    w.writerow(row)

                b = state["best"]
                if (row["random_em"], -row["random_cer"]) > (b["em"], -b["cer"]):
                    state["best"] = {"step": step, "em": row["random_em"], "cer": row["random_cer"]}
                    save_ckpt(model, tok, best_dir)
                    (best_dir / "metrics.json").write_text(json.dumps(row, indent=2))
                    print(f"INFO  new best (random EM {row['random_em']:.1%}): saved {best_dir}")
                summarize()
                save_ckpt(model, tok, last_dir, trainer_state())
                print(f"INFO  saved {last_dir}", flush=True)

                # Stop-and-report rules (ROADMAP 2.5), full runs only.
                if not args.smoke:
                    vl = [h["val_loss"] for h in state["hist"]]
                    if len(vl) >= 4 and all(vl[-i] > vl[-i - 1] for i in (1, 2, 3)):
                        stop_reason = "val loss rose on 3 consecutive evals"
                    elif step >= 2000 and row["random_em"] == 0.0:
                        stop_reason = f"random exact match still 0% at step {step}"
                    if stop_reason:
                        print(f"STOP  {stop_reason}. last/ is saved; report to the user before resuming.")
                        break
    except torch.OutOfMemoryError as e:
        print(f"FAIL  OOM at step {state['step'] + 1}: {str(e).splitlines()[0]}")
        print(f"INFO  peak allocated {torch.cuda.max_memory_allocated() / bm.GIB:.2f} GiB. "
              "Stop and report (ROADMAP stop rule).")
        return 1

    summarize()
    print(f"INFO  {state['step']} steps, {state['s_per_step']:.3f} s/step (steps 2+), "
          f"train peak {state['train_peak_gib']:.2f} GiB, eval peak {state['eval_peak_gib']:.2f} GiB")

    if not args.smoke:
        write_findings(Path(args.findings), out, state["hist"], state, stop_reason)
        print(f"INFO  wrote {args.findings}")
        return 2 if stop_reason else 0

    # ---- 2.4 smoke checks ----
    results: list[bool] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")

    L = state["step_losses"]
    first, last = sum(L[:5]) / 5, sum(L[-5:]) / 5
    check("loss lower at end than start", last < first,
          f"mean of first 5 steps {first:.4f} -> last 5 steps {last:.4f}")
    check("no OOM", True, f"{state['step']} steps")
    peak = state["train_peak_gib"]
    check(f"peak max_memory_allocated within ~10% of {PHASE1_PEAK_GIB} GiB (not above)",
          peak <= PHASE1_PEAK_GIB * 1.10, f"{peak:.2f} GiB = {peak / PHASE1_PEAK_GIB:.0%} of Phase 1")

    sub = [r for b in BUCKETS for r in [x for x in evalrecs if x["bucket"] == b][:16]]
    bins = [r["binary"] for r in sub]
    before = bm.generate(model, tok, bins, batch_size=cfg["eval_batch"])
    del opt
    model.to("cpu")
    del model
    torch.cuda.empty_cache()
    tok2 = bm.load_tokenizer(str(last_dir))
    check("qbn_Bits still 256204 after reload", tok2.convert_tokens_to_ids(bm.SRC_LANG) == bm.SRC_LANG_ID,
          str(tok2.convert_tokens_to_ids(bm.SRC_LANG)))
    model2 = bm.load_model("cuda", path=str(last_dir), tok=tok2, train=False)
    after = bm.generate(model2, tok2, bins, batch_size=cfg["eval_batch"])
    diff = sum(a != b for a, b in zip(before, after))
    check("save -> reload gives identical greedy outputs", diff == 0,
          f"{len(bins) - diff}/{len(bins)} identical")
    print(f"INFO  s/step (steps 2+): {state['s_per_step']:.3f}  -> full run of {CFG['total_steps']} "
          f"steps ~ {state['s_per_step'] * CFG['total_steps'] / 3600:.2f} h of training plus evals")
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
