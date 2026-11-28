"""Phase 1.2: verify PyTorch sees the RTX 5060 with a CUDA >= 12.8 build."""
import argparse
import sys


def parse_version(v: str) -> tuple[int, ...]:
    core = v.split("+")[0]
    return tuple(int(p) for p in core.split(".")[:2])


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()

    import torch

    results: list[tuple[str, bool, str]] = []

    def check(name: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as e:  # report, don't crash
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")

    check("torch >= 2.7",
          lambda: (parse_version(torch.__version__) >= (2, 7), torch.__version__))
    check("torch.version.cuda >= 12.8",
          lambda: (torch.version.cuda is not None
                   and parse_version(torch.version.cuda) >= (12, 8), str(torch.version.cuda)))
    check("cuda.is_available()",
          lambda: (torch.cuda.is_available(), str(torch.cuda.is_available())))

    if torch.cuda.is_available():
        check("device name contains '5060'",
              lambda: ("5060" in (n := torch.cuda.get_device_name(0)), n))
        check("capability == (12, 0)",
              lambda: ((c := torch.cuda.get_device_capability(0)) == (12, 0), str(c)))
        check("'sm_120' in get_arch_list()",
              lambda: ("sm_120" in (a := torch.cuda.get_arch_list()), " ".join(a)))
        check("is_bf16_supported()",
              lambda: (torch.cuda.is_bf16_supported(), str(torch.cuda.is_bf16_supported())))

        def matmul():
            a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
            c = a @ b
            torch.cuda.synchronize()
            finite = bool(torch.isfinite(c).all().item())
            return finite, f"shape={tuple(c.shape)} dtype={c.dtype} finite={finite}"

        check("4096^2 bf16 matmul", matmul)

        free, total = torch.cuda.mem_get_info()
        print(f"INFO  VRAM free/total: {free / 2**30:.2f} / {total / 2**30:.2f} GiB")

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
