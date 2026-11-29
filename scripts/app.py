"""Local test page for the binary -> English model. Standard library only; listens on 127.0.0.1.

  python scripts/app.py                 # then open http://127.0.0.1:7860
  python scripts/app.py --model out/run3_sub/last --port 7861
"""
import argparse
import json
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from binary_codec import binary_to_text, text_to_binary  # noqa: E402
import bits_model as bm  # noqa: E402

PAGE = (Path(__file__).with_name("app.html")).read_text(encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(ROOT / "out" / "run3_char" / "last"))
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print(f"INFO  loading {args.model} ...", flush=True)
    tok = bm.load_tokenizer(args.model)
    model = bm.load_model("cuda", path=args.model, tok=tok, train=False, verbose=False)
    model.eval()
    test = [json.loads(l) for l in open(ROOT / "data" / "test.jsonl", encoding="utf-8")] \
        if (ROOT / "data" / "test.jsonl").exists() else []
    model_name = "/".join(Path(args.model).parts[-2:])

    def decode(binary: str) -> dict:
        groups = binary.split()
        if not groups:
            return {"error": "Enter some binary, or type text in the box above."}
        bad = [g for g in groups if len(g) != 8 or set(g) - {"0", "1"}]
        if bad:
            return {"error": f"Every group must be exactly 8 bits of 0/1. Bad group: {bad[0][:20]!r}"}
        binary = " ".join(groups)
        n_src = len(tok(binary)["input_ids"])
        if n_src > bm.MAX_SRC_TOKENS:
            return {"error": f"Too long: {len(groups)} characters is {n_src} input tokens, over the "
                             f"{bm.MAX_SRC_TOKENS}-token limit (about 100 characters)."}
        try:
            truth = binary_to_text(binary)
        except UnicodeDecodeError:
            truth = None  # not ASCII; the model never saw this
        t0 = time.perf_counter()
        pred = bm.generate(model, tok, [binary], batch_size=1)[0]
        ms = (time.perf_counter() - t0) * 1000
        return {"pred": pred, "truth": truth, "ms": round(ms), "chars": len(groups),
                "src_tokens": n_src, "match": truth is not None and pred == truth,
                "cer": None if truth is None else bm.levenshtein(pred, truth) / max(1, len(truth))}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: dict, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.replace("{{MODEL}}", model_name).encode("utf-8"), "text/html; charset=utf-8")
            elif self.path.startswith("/api/sample"):
                bucket = self.path.split("bucket=")[-1] if "bucket=" in self.path else "any"
                pool = [r for r in test if bucket == "any" or r["bucket"] == bucket]
                if not pool:
                    return self._json({"error": "data/test.jsonl not found"}, 404)
                r = random.choice(pool)
                self._json({"text": r["text"], "bucket": r["bucket"]})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:  # bad JSON or not UTF-8
                return self._json({"error": "bad request (send UTF-8 JSON)"}, 400)
            try:
                self._route(req)
            except Exception as e:  # keep the server up; show the error on the page
                self._json({"error": f"server error: {type(e).__name__}: {e}"}, 500)

        def _route(self, req: dict) -> None:
            if self.path == "/api/encode":
                text = str(req.get("text", ""))
                bad = sorted({c for c in text if not 0x20 <= ord(c) < 0x7F})
                if bad:
                    return self._json({"error": "Only printable ASCII is supported (the model was trained on "
                                                f"nothing else). Remove: {' '.join(bad)}"})
                return self._json({"binary": text_to_binary(text)})
            if self.path == "/api/decode":
                return self._json(decode(str(req.get("binary", ""))))
            self._send(404, b"not found", "text/plain")

        def log_message(self, fmt, *a):
            pass

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"INFO  ready: open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
