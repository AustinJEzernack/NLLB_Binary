"""Phase 1.3: load NLLB-200 distilled 600M on the GPU and run one eng->fra translation."""
import argparse
import sys
import time

MODEL_ID = "facebook/nllb-200-distilled-600M"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="How was your day?")
    parser.add_argument("--src", default="eng_Latn")
    parser.add_argument("--tgt", default="fra_Latn")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    results: list[bool] = []

    def report(name: str, ok: bool, detail: str) -> None:
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")

    report("torch.version.cuda still 12.8", torch.version.cuda == "12.8", str(torch.version.cuda))
    if not torch.cuda.is_available():
        report("cuda.is_available()", False, "False")
        return 1

    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, src_lang=args.src)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).to("cuda").eval()
    except Exception as e:
        report("load tokenizer + model", False, f"{type(e).__name__}: {e}")
        return 1
    load_s = time.perf_counter() - t0
    weights_gib = (torch.cuda.memory_allocated() - before) / 2**30
    report("load tokenizer + model", True, f"{load_s:.1f}s, {weights_gib:.2f} GiB on GPU, "
           f"dtype={next(model.parameters()).dtype}")

    tgt_id = tokenizer.convert_tokens_to_ids(args.tgt)
    report(f"{args.tgt} token id resolves", tgt_id != tokenizer.unk_token_id, str(tgt_id))

    inputs = tokenizer(args.text, return_tensors="pt").to("cuda")
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, forced_bos_token_id=tgt_id, max_new_tokens=64)
    gen_s = time.perf_counter() - t0
    translation = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
    first_gen = tokenizer.convert_ids_to_tokens(int(out[0, 1]))

    report("first generated token is target lang", first_gen == args.tgt, first_gen)
    report("translation non-empty and differs from input",
           bool(translation.strip()) and translation.strip() != args.text, repr(translation))

    print(f"INFO  input:       {args.text!r} ({args.src})")
    print(f"INFO  output:      {translation!r} ({args.tgt})")
    print(f"INFO  load time:   {load_s:.1f}s   generate time: {gen_s:.2f}s")
    print(f"INFO  VRAM: weights {weights_gib:.2f} GiB, "
          f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
