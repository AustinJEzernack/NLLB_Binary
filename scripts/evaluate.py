"""Score a checkpoint on a whole jsonl split: exact match and CER per bucket, plus every miss.

  python scripts/evaluate.py --model out/run3_char/last --file test.jsonl
      # writes out/eval_<model dir>_<file>.json (scores) and ..._misses.jsonl (each wrong output)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bits_model as bm  # noqa: E402

BUCKETS = ("natural", "word_salad", "random")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(ROOT / "out" / "run3_char" / "last"))
    parser.add_argument("--file", default="val.jsonl", help="jsonl inside --data")
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--limit", type=int, default=None, help="score only the first N records (testing)")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    recs = [json.loads(l) for l in open(Path(args.data) / args.file, encoding="utf-8")]
    if args.limit:
        recs = recs[:args.limit]
    tok = bm.load_tokenizer(args.model)
    model = bm.load_model("cuda", path=args.model, tok=tok, train=False, verbose=False)
    model.eval()

    # Longest first, so batches pad little and an OOM shows up at the start.
    order = sorted(range(len(recs)), key=lambda i: -len(recs[i]["binary"]))
    preds: list[str] = [""] * len(recs)
    t0 = time.perf_counter()
    step = args.batch * 20
    for s in range(0, len(order), step):
        idx = order[s:s + step]
        out = bm.generate(model, tok, [recs[i]["binary"] for i in idx], batch_size=args.batch)
        for i, p in zip(idx, out):
            preds[i] = p
        done = min(s + step, len(order))
        el = time.perf_counter() - t0
        print(f"INFO  {done}/{len(recs)}  {el / 60:.1f} min  (~{el / done * (len(recs) - done) / 60:.0f} min left)",
              flush=True)

    result = {"model": args.model, "file": args.file, "records": len(recs),
              "minutes": (time.perf_counter() - t0) / 60}
    for b in BUCKETS + ("all",):
        idx = [i for i, r in enumerate(recs) if b == "all" or r["bucket"] == b]
        em, cer = bm.score([preds[i] for i in idx], [recs[i]["text"] for i in idx])
        result[b] = {"n": len(idx), "em": em, "cer": cer, "misses": sum(preds[i] != recs[i]["text"] for i in idx)}
        print(f"{b:>10}  n {len(idx):>6}  EM {em:.2%}  CER {cer:.4f}  misses {result[b]['misses']}")

    stem = f"eval_{Path(args.model).parent.name}_{Path(args.model).name}_{Path(args.file).stem}"
    if args.limit:  # never overwrite a full-set result with a partial one
        stem += f"_first{args.limit}"
    (ROOT / "out" / f"{stem}.json").write_text(json.dumps(result, indent=2))
    with open(ROOT / "out" / f"{stem}_misses.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(recs):
            if preds[i] != r["text"]:
                f.write(json.dumps({"bucket": r["bucket"], "text": r["text"], "pred": preds[i]},
                                   ensure_ascii=True) + "\n")
    print(f"INFO  wrote out/{stem}.json and out/{stem}_misses.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
