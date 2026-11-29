"""Phase 2.2: generate data/{train,val,test}.jsonl from a fixed seed (SPEC Data shape).

  python scripts/make_data.py --preview   # print 10 cleaned natural samples, write nothing
  python scripts/make_data.py             # generate, check, print 10 samples per bucket
  python scripts/make_data.py --new-train train2 --seed 1
      # fresh train set only (data/train2.jsonl); val/test stay as they are, and no text from any
      # existing data/*.jsonl is reused
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from binary_codec import binary_to_text, text_to_binary  # noqa: E402
from bits_model import MAX_SRC_TOKENS, MAX_TGT_TOKENS, load_tokenizer, tokenize_targets  # noqa: E402

PRINTABLE = [chr(b) for b in range(0x20, 0x7F)]
NO_SPACE = [c for c in PRINTABLE if c != " "]
BUCKETS = ("natural", "word_salad", "random")
SPLITS = {  # name: (total, share per bucket, wikitext split for `natural`)
    "test": (1500, {"natural": 500, "word_salad": 500, "random": 500}, "test"),
    "val": (1500, {"natural": 500, "word_salad": 500, "random": 500}, "validation"),
    "train": (128_000, {"natural": 51_200, "word_salad": 25_600, "random": 51_200}, "train"),
}
MAX_CHARS = 100
NATURAL_MIN = 3

# --- wikitext cleanup -------------------------------------------------------------------------
ASCII_MAP = {"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "−": "-", "…": "..."}
ATTACH_LEFT = {".", ",", ";", ":", "!", "?", "%", ")", "]", "}",
               "'s", "'re", "n't", "'ve", "'ll", "'d", "'m", "'"}
ATTACH_RIGHT = {"(", "[", "{", "$"}
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def detokenize(line: str) -> str:
    """Undo wikitext tokenization: ' @-@ ' etc., spaced punctuation, spaced quotes."""
    line = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    for k, v in ASCII_MAP.items():
        line = line.replace(k, v)
    out = ""
    glue = True  # no space before the next token
    in_quote = False
    for tok in line.split():
        if tok == '"':
            if in_quote:      # closing quote attaches left
                out += tok
                glue = False
            else:             # opening quote attaches right
                out += ("" if glue else " ") + tok
                glue = True
            in_quote = not in_quote
            continue
        if tok in ATTACH_LEFT or glue:
            out += tok
        else:
            out += " " + tok
        glue = tok in ATTACH_RIGHT
    return out


def is_clean(text: str) -> bool:
    return (all(0x20 <= ord(c) < 0x7F for c in text) and text == text.strip()
            and "  " not in text)


def chunks(sentence: str, limit: int = MAX_CHARS) -> list[str]:
    """Split a sentence into consecutive pieces of <= limit chars, cut at word boundaries."""
    out, cur = [], ""
    for w in sentence.split(" "):
        cand = f"{cur} {w}" if cur else w
        if len(cand) <= limit:
            cur = cand
        else:
            if cur:
                out.append(cur)
            cur = w if len(w) <= limit else ""
    if cur:
        out.append(cur)
    return out


def natural_pool(lines: list[str]) -> list[str]:
    pool, seen = [], set()
    for line in lines:
        s = line.strip()
        if not s or s.startswith("="):  # blank or heading
            continue
        for sent in SENT_SPLIT.split(detokenize(s)):
            for c in chunks(sent.strip()):
                if NATURAL_MIN <= len(c) <= MAX_CHARS and is_clean(c) and c not in seen:
                    seen.add(c)
                    pool.append(c)
    return pool


def vocab_from(lines: list[str]) -> list[str]:
    words = set()
    for line in lines:
        for w in detokenize(line).split():
            if w.isascii() and w.isalnum():
                words.add(w)
    return sorted(words)


# --- synthetic buckets ------------------------------------------------------------------------
def random_text(rng: random.Random) -> str:
    n = rng.randint(1, MAX_CHARS)
    out: list[str] = []
    for i in range(n):
        if 0 < i < n - 1 and out[-1] != " " and rng.random() < 0.15:
            out.append(" ")
        else:
            out.append(rng.choice(NO_SPACE))
    return "".join(out)


def word_salad(rng: random.Random, vocab: list[str]) -> str:
    while True:
        n = rng.randint(1, MAX_CHARS)
        words: list[str] = []
        for _ in range(2000):
            w = rng.choice(vocab)
            if len(" ".join(words + [w])) <= n:
                words.append(w)
            elif words:
                break
        if words:
            return " ".join(words)


# --- main ---------------------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "data"))
    parser.add_argument("--preview", action="store_true", help="print 10 natural samples and exit")
    parser.add_argument("--new-train", metavar="NAME", default=None,
                        help="generate only a fresh train set as <out>/NAME.jsonl, excluding every text "
                             "in the existing <out>/*.jsonl files")
    args = parser.parse_args()

    from datasets import load_dataset

    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    rng = random.Random(args.seed)

    if args.preview:
        pool = natural_pool(wiki["train"]["text"])
        print(f"INFO  natural pool from wikitext-2 train: {len(pool)} unique chunks")
        for t in rng.sample(pool, 10):
            print(f"  [{len(t):>3}] {t}")
        return 0

    tok = load_tokenizer()

    def tgt_len(t: str) -> int:
        return len(tokenize_targets(tok, t)["input_ids"])

    vocab = vocab_from(wiki["train"]["text"])
    print(f"INFO  word_salad vocab: {len(vocab)} ASCII alphanumeric words from wikitext-2 train")

    out = Path(args.out)
    fname = {s: s for s in SPLITS}
    gen = SPLITS
    seen: set[str] = set()
    prior: dict[str, set[str]] = {}
    if args.new_train:
        if (out / f"{args.new_train}.jsonl").exists():
            print(f"FAIL  {out / (args.new_train + '.jsonl')} exists; pick another name")
            return 1
        fname["train"] = args.new_train
        gen = {"train": SPLITS["train"]}
        for f in sorted(out.glob("*.jsonl")):
            prior[f.stem] = {json.loads(l)["text"] for l in open(f, encoding="utf-8")}
            seen |= prior[f.stem]
        print(f"INFO  excluding {len(seen)} texts from {', '.join(prior)}")
    dropped = Counter()
    data: dict[str, list[dict]] = {}
    for split, (total, per_bucket, wiki_split) in gen.items():
        pool = natural_pool(wiki[wiki_split]["text"])
        rng.shuffle(pool)
        pool_iter = iter(pool)
        print(f"INFO  {split}: natural pool from wikitext-2 {wiki_split}: {len(pool)} chunks")
        records = []
        for bucket in BUCKETS:
            need, got = per_bucket[bucket], 0
            while got < need:
                if bucket == "natural":
                    t = next(pool_iter, None)
                    if t is None:
                        print(f"FAIL  {split}/natural: pool exhausted at {got}/{need}")
                        return 1
                elif bucket == "word_salad":
                    t = word_salad(rng, vocab)
                else:
                    t = random_text(rng)
                if t in seen:
                    continue
                if tgt_len(t) > MAX_TGT_TOKENS:  # drop, never truncate
                    dropped[(split, bucket)] += 1
                    continue
                seen.add(t)
                records.append({"bucket": bucket, "text": t, "binary": text_to_binary(t)})
                got += 1
        assert len(records) == total
        rng.shuffle(records)
        data[split] = records

    out.mkdir(parents=True, exist_ok=True)
    for split, records in data.items():
        path = out / f"{fname[split]}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=True) + "\n")
        print(f"INFO  wrote {path} ({len(records)} records)")
    print(f"INFO  dropped for target > {MAX_TGT_TOKENS} tokens: "
          + (", ".join(f"{s}/{b}={n}" for (s, b), n in sorted(dropped.items())) or "none"))

    # --- checks (re-read from disk) ---
    results: list[bool] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")

    loaded = {s: [json.loads(l) for l in open(out / f"{fname[s]}.jsonl", encoding="utf-8")]
              for s in SPLITS}
    if args.new_train:
        print(f"INFO  checking {fname['train']}.jsonl as the train split, with val/test")
    allrec = [r for rs in loaded.values() for r in rs]

    bad_codec = [r for r in allrec
                 if binary_to_text(r["binary"]) != r["text"] or text_to_binary(r["text"]) != r["binary"]]
    check("every record round-trips through the codec", not bad_codec, f"{len(bad_codec)} failures")

    bad_shape = [r for r in allrec if not (is_clean(r["text"]) and 1 <= len(r["text"]) <= MAX_CHARS)
                 or (r["bucket"] == "natural" and len(r["text"]) < NATURAL_MIN)]
    check("text shape (printable ASCII, spacing, length)", not bad_shape, f"{len(bad_shape)} bad")

    sets = {s: {r["text"] for r in rs} for s, rs in loaded.items()}
    overlap = {f"{a}&{b}": len(sets[a] & sets[b])
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    check("no text shared between splits", not any(overlap.values()), str(overlap))
    if args.new_train:
        old = {k: len(sets["train"] & v) for k, v in prior.items() if k not in ("val", "test")}
        check("no text shared with earlier train sets", not any(old.values()), str(old))

    src_max = tgt_max = 0
    tgt_rt_fail = 0
    for i in range(0, len(allrec), 1024):
        chunk = allrec[i:i + 1024]
        src = tok([r["binary"] for r in chunk])["input_ids"]
        tgt = tokenize_targets(tok, [r["text"] for r in chunk])["input_ids"]
        src_max = max(src_max, max(map(len, src)))
        tgt_max = max(tgt_max, max(map(len, tgt)))
        dec = tok.batch_decode(tgt, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        tgt_rt_fail += sum(d != r["text"] for d, r in zip(dec, chunk))
    check(f"source <= {MAX_SRC_TOKENS} and target <= {MAX_TGT_TOKENS} tokens",
          src_max <= MAX_SRC_TOKENS and tgt_max <= MAX_TGT_TOKENS,
          f"max source {src_max}, max target {tgt_max}")
    check("every target round-trips through the tokenizer", tgt_rt_fail == 0,
          f"{tgt_rt_fail} of {len(allrec)} mismatch")

    for split, (total, per_bucket, _) in SPLITS.items():
        c = Counter(r["bucket"] for r in loaded[split])
        check(f"{split} bucket counts", len(loaded[split]) == total and dict(c) == per_bucket,
              f"{len(loaded[split])} total, {dict(c)}")

    char_counts = Counter(ch for r in loaded["train"] for ch in r["text"])
    low = {c: char_counts.get(c, 0) for c in PRINTABLE if char_counts.get(c, 0) < 500}
    check("each of the 95 printable chars appears >= 500 times in train targets", not low,
          f"min {min(char_counts.get(c, 0) for c in PRINTABLE)}" + (f", low: {low!r}" if low else ""))

    for bucket in BUCKETS:
        lens = [len(r["text"]) for r in loaded["train"] if r["bucket"] == bucket]
        print(f"\nINFO  train/{bucket}: length min/mean/max {min(lens)}/{sum(lens) / len(lens):.1f}/{max(lens)}")
        for r in [r for r in loaded["train"] if r["bucket"] == bucket][:10]:
            print(f"  [{len(r['text']):>3}] {r['text']}")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
