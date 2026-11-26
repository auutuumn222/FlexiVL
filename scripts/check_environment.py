import platform
import subprocess
import sys


def main():
    print(f"{platform.platform()} | Python {platform.python_version()} | {sys.executable}", flush=True)
    try:
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap",
             "--format=csv"], check=False,
        )
    except FileNotFoundError:
        print("nvidia-smi unavailable")
    import torch

    print(f"PyTorch {torch.__version__}, runtime CUDA {torch.version.cuda}, available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        return 1
    import bitsandbytes as bnb

    with torch.inference_mode():
        layer = bnb.nn.Linear4bit(
            64, 64, bias=False, compute_dtype=torch.float16, quant_type="nf4",
            compress_statistics=True,
        ).to("cuda")
        output = layer(torch.ones((1, 64), device="cuda", dtype=torch.float16))
        torch.cuda.synchronize()
        if not torch.isfinite(output).all().item():
            raise RuntimeError("NF4 kernel returned invalid values")
    print(f"bitsandbytes {bnb.__version__}, CUDA NF4 kernel OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
