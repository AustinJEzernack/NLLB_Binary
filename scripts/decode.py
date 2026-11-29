"""Phase 2.6: decode space-separated 8-bit binary to English with a trained checkpoint.

  python scripts/decode.py "01001000 01101001"
  echo 01001000 01101001 | python scripts/decode.py --compare
  python scripts/decode.py --test 5 --compare     # 5 random strings from data/test.jsonl
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from binary_codec import binary_to_text, text_to_binary  # noqa: E402
import bits_model as bm  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", nargs="*", help="binary groups (default: read lines from stdin)")
    parser.add_argument("--model", default=str(ROOT / "out" / "run3_char" / "last"))
    parser.add_argument("--compare", action="store_true", help="also print the codec result and match")
    parser.add_argument("--test", type=int, default=0, metavar="N",
                        help="decode N random records from data/test.jsonl instead")
    parser.add_argument("--bucket", default="random", help="bucket for --test (or 'any')")
    parser.add_argument("--seed", type=int, default=None, help="seed for --test sampling")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    if args.test:
        recs = [json.loads(l) for l in open(ROOT / "data" / "test.jsonl", encoding="utf-8")]
        if args.bucket != "any":
            recs = [r for r in recs if r["bucket"] == args.bucket]
        inputs = [r["binary"] for r in random.Random(args.seed).sample(recs, args.test)]
    elif args.binary:
        inputs = [" ".join(args.binary)]
    else:
        inputs = [line.strip() for line in sys.stdin if line.strip()]
    if not inputs:
        parser.error("no binary given")
    inputs = [" ".join(b.split()) for b in inputs]  # normalize spacing

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = bm.load_tokenizer(args.model)
    model = bm.load_model(device, path=args.model, tok=tok, train=False, verbose=False)
    preds = bm.generate(model, tok, inputs, max_new_tokens=args.max_new_tokens, device=device)

    n_match = 0
    for bits, pred in zip(inputs, preds):
        if not args.compare:
            print(pred)
            continue
        try:
            ref = binary_to_text(bits)
        except (ValueError, UnicodeDecodeError) as e:
            ref = f"<codec error: {e}>"
        ok = pred == ref
        n_match += ok
        print(f"model : {pred}\ncodec : {ref}\nmatch : {'yes' if ok else 'NO'}"
              + ("" if ok else f"  (CER {bm.levenshtein(pred, ref) / max(1, len(ref)):.3f})") + "\n")
    if args.compare:
        print(f"{n_match}/{len(inputs)} exact matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
