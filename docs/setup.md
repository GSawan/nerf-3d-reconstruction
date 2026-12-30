# Run Neo3D locally

For a viewer-only demo, use the [gallery quick start](../README.md#run-the-interactive-gallery). The reconstruction studio needs a separate Windows GPU toolchain. The repository includes the application and compact examples. It excludes the CUDA toolchain, third-party weights, user uploads and training checkpoints.

## Windows prerequisites

Use Node.js 24, Git, Python, an NVIDIA driver, a CUDA-enabled PyTorch environment, the matching CUDA toolkit and MSVC C++ build tools. The launcher expects the following layout under a tools directory. Set `NEO3D_TOOLS` to the absolute path of that directory. The default is `%USERPROFILE%\Downloads\EPIC`.

| Path relative to the tools directory | Installation |
| --- | --- |
| `backend/.venv/Scripts/python.exe` | Python virtual environment with [backend requirements](../backend/requirements.txt) |
| `colmap_fast/COLMAP.bat` | [COLMAP](https://colmap.github.io/install.html) command launcher, tested with CUDA support |
| `scratch/gs/gaussian-splatting/train.py` | [GraphDeco](https://github.com/graphdeco-inria/gaussian-splatting) checkout with its submodules |
| `scratch/gs/gaussian-splatting/.venv/Scripts/python.exe` | CUDA PyTorch environment with the GraphDeco extensions, fused SSIM, NumPy, Pillow, OpenCV, SciPy and plyfile |

The tested GraphDeco checkout was based on revision `54c035f7834b564019656c3e3fcc3646292f727d` and used local Windows build adjustments. Those third-party build adjustments are outside this repository. Follow the upstream installation and license instructions. A clean Windows CUDA build may require version-specific fixes.

From the repository root in PowerShell, after preparing the tools directory and installing COLMAP and GraphDeco, run the following. Replace the example tools path with your own.

```powershell
$env:NEO3D_TOOLS = 'C:\Neo3D-tools'
python -m venv "$env:NEO3D_TOOLS\backend\.venv"
$api = "$env:NEO3D_TOOLS\backend\.venv\Scripts\python.exe"
& $api -m pip install -r backend/requirements.txt
$env:REPIX_GS_TRAIN_SCRIPT = "$env:NEO3D_TOOLS\scratch\gs\gaussian-splatting\train.py"
$gpu = "$env:NEO3D_TOOLS\scratch\gs\gaussian-splatting\.venv\Scripts\python.exe"
& $gpu -c "import torch, cv2, scipy, plyfile, fused_ssim, diff_gaussian_rasterization, simple_knn; assert torch.cuda.is_available()"
npm --prefix frontend ci
```

For automatic foreground extraction place [U²-Netp ONNX weights](https://huggingface.co/edgetools/u2netp/resolve/main/u2netp.onnx) at `scratch/u2netp.onnx` **inside the repository**. Full scene mode does not require this model.

```powershell
.\Start-Neo3D.cmd --build
```

Keep the console open. Use [Studio](http://127.0.0.1:3010/upload) or the [homepage](http://127.0.0.1:3010/). The API binds to 127.0.0.1 on port 8010. The queue processes one GPU job at a time. Leave room on disk for intermediates and retries. A browser reload can restore active job tracking but cannot restore partially submitted file selections.

## Visitor preview on a GPU host

Run `StartNeo3D.cmd --preview` on the configured GPU machine. This opens [the original homepage](http://127.0.0.1:3020/) and routes API and gallery requests through the same origin. The frontend sends images to that machine. The visitor only interacts with the website. The training worker remains Python, native COLMAP, PyTorch and CUDA 3D Gaussian Splatting. The GPU badge identifies the **worker**. A visitor's GPU renders the interactive result.

Use **Open gallery** to explore saved captures or **Build with your own photos** to submit a job. A session cookie scopes history, input batches and generated assets. Clearing it loses access. The worker still retains files on disk. The personal launcher uses port 3010 and separate storage. Run only one reconstruction at a time across both studios on a low-memory GPU.

This preview binds to loopback. It is not a public deployment. Keep the API private. Before inviting external visitors, configure a trusted HTTPS origin, verify host and proxy settings, enforce rate, upload, queue and storage quotas, remove expired jobs, isolate native processing, review third-party deployment rights and test access controls under concurrency. Use a dedicated server environment instead of forwarding the personal studio.

## Tests

```powershell
& $api -B -m unittest discover -s tests -v
& $gpu -B -m unittest discover -s tests -p test_orientation.py -v
npm --prefix frontend run build
```

The orientation and fragment tests need OpenCV, SciPy, Pillow and plyfile, so they can skip in the API environment. Run them again using the GPU environment as shown.

## Reproduce synthetic evaluations

[NeRF Synthetic mirror](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets). These commands fetch training and held-out data. They require the tools above and network access.

```powershell
& $api scripts/download_views.py lego chair mic
& $gpu scripts/train_blender.py lego --steps 4800 --size 560
& $gpu scripts/train_blender.py chair --steps 3600 --size 480
& $gpu scripts/train_blender.py mic --steps 4800 --size 560
& $gpu scripts/prepare_gallery.py lego chair mic
```

The gallery already contains compact examples. To regenerate all static files with `python scripts/build_demo.py`, first provide all four prepared exports under `scratch/gallery`, including the separately prepared Buddha reconstruction. The script accepts only the curated model names.

## Storage and recovery

Jobs live under `scratch/scenes/<job_id>`. The input, camera data, training results and logs stay on disk. The alternate port set by `NEO3D_PORT` uses a separate job directory. Avoid running concurrent GPU workers on a low-memory card. Do not expose the local API or the repository root through a public web server. Serve only `docs/` for the gallery.
