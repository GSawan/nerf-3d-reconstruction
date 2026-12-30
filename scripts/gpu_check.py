"""Run with the trainer's interpreter, never the web server's Python."""
import json


def probe():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check your NVIDIA driver and PyTorch installation.")
    import diff_gaussian_rasterization
    import simple_knn._C
    import fused_ssim

    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    # Force kernel execution so a device with incompatible binaries fails early.
    if (torch.ones(8, device="cuda") * 2).sum().item() != 16:
        raise RuntimeError("CUDA computation failed.")
    return dict(ready=True, name=props.name, memoryMiB=round(props.total_memory / 2**20),
                cuda=torch.version.cuda, torch=str(torch.__version__))


if __name__ == "__main__":
    try:
        info = probe()
    except Exception as error:
        import sys
        print(error, file=sys.stderr)
        info = dict(ready=False, error="CUDA test failed. Check the NVIDIA driver, PyTorch and Gaussian extensions in the launcher.")
    print(json.dumps(info))
