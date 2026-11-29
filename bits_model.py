"""Shared NLLB + qbn_Bits helpers so train, eval, and decode can't drift apart (SPEC Conventions).

Run directly for the Phase 2.1 checks:  python bits_model.py
"""
import argparse
import sys
import tempfile

MODEL_ID = "facebook/nllb-200-distilled-600M"
SRC_LANG = "qbn_Bits"
TGT_LANG = "eng_Latn"
SRC_LANG_ID = 256204
FIRST_LANG, LAST_LANG = "ace_Arab", "zul_Latn"  # the 202 NLLB language-code rows are contiguous
MAX_SRC_TOKENS, MAX_TGT_TOKENS = 512, 96
GIB = 2**30


def load_tokenizer(path: str = MODEL_ID):
    """NLLB tokenizer with qbn_Bits as source and eng_Latn as target. Works on the base model or a
    saved checkpoint (where qbn_Bits is already in the vocab)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if tok.convert_tokens_to_ids(SRC_LANG) == tok.unk_token_id:
        tok.add_special_tokens({"extra_special_tokens": [SRC_LANG]},
                               replace_extra_special_tokens=False)
    got = tok.convert_tokens_to_ids(SRC_LANG)
    if got != SRC_LANG_ID:
        raise RuntimeError(f"{SRC_LANG} id is {got}, expected {SRC_LANG_ID}")
    tok.src_lang = SRC_LANG
    tok.tgt_lang = TGT_LANG
    return tok


def lang_code_ids(tok) -> list[int]:
    """Ids of the 202 original NLLB language codes (not qbn_Bits)."""
    lo, hi = tok.convert_tokens_to_ids(FIRST_LANG), tok.convert_tokens_to_ids(LAST_LANG)
    ids = list(range(lo, hi + 1))
    if len(ids) != 202:
        raise RuntimeError(f"expected 202 language codes, got {len(ids)} ({lo}..{hi})")
    return ids


def row_norms(model, tok) -> tuple[float, float]:
    """(L2 norm of the qbn_Bits row, mean L2 norm of the 202 language-code rows)."""
    w = model.get_input_embeddings().weight
    others = w[lang_code_ids(tok)].float().norm(dim=1).mean().item()
    return w[SRC_LANG_ID].float().norm().item(), others


def load_model(device: str = "cuda", path: str = MODEL_ID, tok=None, train: bool = True,
               verbose: bool = True):
    """Load NLLB in fp32. From the base model, the qbn_Bits row is set to the mean of the 202
    language-code rows (SPEC Decisions); from a checkpoint it is already set. The shared embedding
    (tied to encoder/decoder embeddings and lm_head) is frozen. train=True also enables gradient
    checkpointing (use_reentrant=False) and use_cache=False."""
    import torch
    from transformers import AutoModelForSeq2SeqLM

    tok = tok or load_tokenizer(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float32)
    emb = model.get_input_embeddings().weight
    if SRC_LANG_ID >= emb.shape[0]:
        raise RuntimeError(f"embedding has {emb.shape[0]} rows; {SRC_LANG} id {SRC_LANG_ID} needs a resize")

    if path == MODEL_ID:
        before, mean_other = row_norms(model, tok)
        with torch.no_grad():
            emb[SRC_LANG_ID] = emb[lang_code_ids(tok)].mean(dim=0)
        after, _ = row_norms(model, tok)
        if verbose:
            print(f"INFO  {SRC_LANG} row L2 norm: before init {before:.4f}, after init {after:.4f}; "
                  f"mean of the 202 language-code rows {mean_other:.4f}")
    elif verbose:
        norm, mean_other = row_norms(model, tok)
        print(f"INFO  {SRC_LANG} row L2 norm (from checkpoint): {norm:.4f}; "
              f"language-code mean {mean_other:.4f}")

    emb.requires_grad_(False)
    model.to(device)
    if train:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    else:
        model.eval()
    return model


# Target tokenization: "subword" (NLLB's SentencePiece, the default) or "char" (one character per
# token: a space merges into the next char as its '▁c' piece when the vocab has one, else
# stands alone as '▁'). Set with set_target_mode(); max_tgt_tokens() follows the mode.
TARGET_MODE = "subword"
MAX_TGT_TOKENS_CHAR = 104


def set_target_mode(mode: str) -> None:
    global TARGET_MODE
    if mode not in ("subword", "char"):
        raise ValueError(f"unknown target mode {mode!r}")
    TARGET_MODE = mode


def max_tgt_tokens() -> int:
    return MAX_TGT_TOKENS_CHAR if TARGET_MODE == "char" else MAX_TGT_TOKENS


_VOCAB: dict[int, dict[str, int]] = {}


def char_target_ids(tok, text: str) -> list[int]:
    v = _VOCAB.get(id(tok))
    if v is None:
        v = _VOCAB[id(tok)] = tok.get_vocab()
    out, i = [tok.convert_tokens_to_ids(TGT_LANG)], 0
    while i < len(text):
        c = text[i]
        if c == " " and i + 1 < len(text) and ("▁" + text[i + 1]) in v:
            out.append(v["▁" + text[i + 1]])
            i += 2
            continue
        piece = "▁" if c == " " else c
        if piece not in v:
            raise ValueError(f"no single-char token for {c!r}")
        out.append(v[piece])
        i += 1
    return out + [tok.eos_token_id]


def tokenize_targets(tok, texts, **kw):
    """Target-side tokenization. split_special_tokens=True so literal text such as "<s>" or
    "eng_Latn" inside a random string is spelled out instead of becoming a special token
    (eng_Latn / eos are still added around it). In "char" mode, returns the same shape of output
    (input_ids, attention_mask; padded tensors with padding=True, return_tensors="pt")."""
    if TARGET_MODE == "subword":
        return tok(text_target=texts, split_special_tokens=True, **kw)
    single = isinstance(texts, str)
    ids = [char_target_ids(tok, t) for t in ([texts] if single else texts)]
    if kw.get("return_tensors") == "pt":
        import torch

        n = max(map(len, ids))
        pad = tok.pad_token_id
        return {"input_ids": torch.tensor([x + [pad] * (n - len(x)) for x in ids]),
                "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids])}
    return {"input_ids": ids[0] if single else ids}


def attach_src_row(model):
    """Make only the qbn_Bits embedding row trainable (SPEC open-question fallback 1) while the
    shared embedding stays frozen. The row lives in its own 1024-number Parameter; a forward hook on
    the encoder embedding swaps it in wherever qbn_Bits appears. Call sync_src_row after each
    optimizer step so the frozen table (and every saved checkpoint) holds the current value; a
    checkpoint therefore loads normally without this hook."""
    import torch

    emb = model.get_encoder().embed_tokens
    param = torch.nn.Parameter(emb.weight[SRC_LANG_ID].detach().clone())

    def hook(module, inputs, output):
        mask = (inputs[0] == SRC_LANG_ID).unsqueeze(-1)
        if not mask.any():
            return output
        row = (param * module.embed_scale).to(output.dtype)
        return torch.where(mask, row, output)

    emb.register_forward_hook(hook)
    return param


def sync_src_row(model, param) -> None:
    import torch

    with torch.no_grad():
        model.get_input_embeddings().weight[SRC_LANG_ID].copy_(param)


def encode_batch(tok, binaries: list[str], texts: list[str] | None = None, device: str = "cuda"):
    """Dynamic-padded batch. Labels from text_target with padding -> -100 (the model builds
    decoder_input_ids itself; no manual shift)."""
    enc = tok(binaries, padding=True, return_tensors="pt")
    if enc["input_ids"].shape[1] > MAX_SRC_TOKENS:
        raise ValueError(f"source longer than {MAX_SRC_TOKENS} tokens: {enc['input_ids'].shape[1]}")
    batch = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    if texts is not None:
        lab = tokenize_targets(tok, texts, padding=True, return_tensors="pt")
        if lab["input_ids"].shape[1] > max_tgt_tokens():
            raise ValueError(f"target longer than {max_tgt_tokens()} tokens: {lab['input_ids'].shape[1]}")
        labels = lab["input_ids"].masked_fill(lab["attention_mask"] == 0, -100)
        batch["labels"] = labels
    return {k: v.to(device) for k, v in batch.items()}


def seq2seq_loss(model, batch: dict, chunk_tokens: int = 128, return_count: bool = False):
    """Same loss as model(**batch).loss (token-mean CE over non -100 labels), without ever building
    the full (batch, tgt_len, 256k) logits. Runs the encoder-decoder body once, keeps only the
    label positions, and projects them through lm_head in checkpointed chunks, so each chunk's
    logits are freed right away and recomputed in backward."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right

    labels = batch["labels"]
    dec_in = shift_tokens_right(labels, model.config.pad_token_id, model.config.decoder_start_token_id)
    hidden = model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                         decoder_input_ids=dec_in, use_cache=False).last_hidden_state
    keep = labels != -100
    h, y = hidden[keep], labels[keep]

    def chunk_ce(hc, yc):
        return F.cross_entropy(model.lm_head(hc).float(), yc, reduction="sum")

    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk_tokens):
        hc, yc = h[i:i + chunk_tokens], y[i:i + chunk_tokens]
        if torch.is_grad_enabled():
            total = total + checkpoint(chunk_ce, hc, yc, use_reentrant=False)
        else:
            total = total + chunk_ce(hc, yc)
    n = int(y.numel())
    loss = total / n
    return (loss, n) if return_count else loss


def decode_ids(tok, ids) -> list[str]:
    # No tokenization-space cleanup: it would turn random strings like "a ." into "a.".
    return tok.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def generate(model, tok, binaries: list[str], batch_size: int = 16, max_new_tokens: int = 128,
             device: str = "cuda") -> list[str]:
    """Greedy decode (num_beams=1) under no_grad + bf16 autocast."""
    import torch

    was_training = model.training
    model.eval()
    eng_id = tok.convert_tokens_to_ids(TGT_LANG)
    out: list[str] = []
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            for i in range(0, len(binaries), batch_size):
                batch = encode_batch(tok, binaries[i:i + batch_size], device=device)
                ids = model.generate(**batch, forced_bos_token_id=eng_id, num_beams=1,
                                     do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
                out += decode_ids(tok, ids)
    finally:
        if was_training:
            model.train()
    return out


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(preds: list[str], refs: list[str]) -> tuple[float, float]:
    """(exact match, CER). CER = total edit distance / total reference chars."""
    em = sum(p == r for p, r in zip(preds, refs)) / len(refs)
    cer = sum(levenshtein(p, r) for p, r in zip(preds, refs)) / max(1, sum(len(r) for r in refs))
    return em, cer


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2.1 checks for the shared model helper.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch

    results: list[bool] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")

    tok = load_tokenizer()
    check(f"{SRC_LANG} id", tok.convert_tokens_to_ids(SRC_LANG) == SRC_LANG_ID,
          str(tok.convert_tokens_to_ids(SRC_LANG)))
    with tempfile.TemporaryDirectory() as d:
        tok.save_pretrained(d)
        tok2 = load_tokenizer(d)
        rid = tok2.convert_tokens_to_ids(SRC_LANG)
        ids = tok2("01001000 01101001")["input_ids"]
        check("tokenizer save -> reload keeps id", rid == SRC_LANG_ID and len(tok2) == len(tok),
              f"id={rid}, len={len(tok2)}")
        check("reloaded source format [qbn_Bits] X [eos]",
              ids[0] == SRC_LANG_ID and ids[-1] == tok2.eos_token_id, f"{ids[0]} ... {ids[-1]}")

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated() if args.device == "cuda" else 0
    model = load_model(args.device, tok=tok)
    gib = (torch.cuda.memory_allocated() - before) / GIB if args.device == "cuda" else 0.0
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    norm, mean_other = row_norms(model, tok)
    check("weights on GPU ~2.3 GiB", abs(gib - 2.3) < 0.1, f"{gib:.2f} GiB")
    check("352.7M params trainable", round(n_train / 1e6, 1) == 352.7,
          f"{n_train / 1e6:.1f}M of {n_total / 1e6:.1f}M")
    check("shared embedding frozen", not model.get_input_embeddings().weight.requires_grad, "")
    check("gradient checkpointing on", model.is_gradient_checkpointing, "")
    w = model.get_input_embeddings().weight
    check(f"{SRC_LANG} row = mean of the 202 language-code rows",
          torch.allclose(w[SRC_LANG_ID], w[lang_code_ids(tok)].mean(dim=0)),
          f"row norm {norm:.4f}; mean norm of language rows {mean_other:.4f}")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
