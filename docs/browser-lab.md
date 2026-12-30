# Neo3D Browser lab

An experimental, static FreeSplatter-O implementation for two to four views of a stationary object. We recommend three or four. Use a transparent or plain white background, a consistent zoom and a level first view. Large photo sets, full scenes and video still belong in Studio.

## Run locally

On the configured Windows machine, run `StartNeo3D.cmd` and select **Browser lab**. To run the lab alone, use `StartNeo3D.cmd --browser`. It serves [the lab on localhost](http://127.0.0.1:3030/try/index.html) using Python's standard library. The page, shaders and sample are static. Running the stand-alone path requires no NVIDIA driver on the host serving the files. The client needs hardware WebGPU and WebGL 2.

For a fresh clone with Python 3.10 or later, run the command below from the repository root. The optional flag fetches and verifies the pinned 625 MB checkpoint once, before starting the local server. Review [the model terms](try/LICENSE-FreeSplatter.txt) first.

```sh
python scripts/browser_lab.py --cache-model
```

Choose **Try the loader** and **Reconstruct in browser**. The example uses three renders of Neo3D's NeRF Synthetic Loader. Its known first-camera elevation sets the orbit axis. The network predicts the displayed geometry from the selected pixels on each run. Save the SPLAT before closing the tab or starting another object.

For static hosting, serve the contents of `docs/` over HTTPS with JavaScript MIME types for `.mjs`. Without a local checkpoint the page requests the pinned file directly from Hugging Face and attempts to cache it. This download path still needs an unrestricted browser test. On a dual-GPU computer check which adapter the page reports. Windows may assign integrated graphics even when the application requests high performance.

## Implementation

- A browser image decoder composites the input over white, preserves aspect ratio and creates 512 × 512 frames. The lab rejects duplicate normalized images and selections over four rather than silently dropping views.
- The browser checks 25 SHA-256 sections of the [pinned object GGUF](https://huggingface.co/LocalAI-io/free-splatter.cpp/tree/96500d122d391cf039ec6105070198b813ab9a85). Local mode requests byte ranges. Weights rotate through reusable GPU buffers one layer at a time.
- WebGPU performs patch projection, positional and view embeddings, 24 transformer layers, layer normalization and the Gaussian head. Tiled online softmax keeps all views in attention without allocating a full attention matrix. The FP16 projection weights are unpacked into FP32 arithmetic.
- Postprocessing activates opacity and scales, normalizes rotations and converts camera conventions. Each visible Gaussian becomes a 32-byte SPLAT record using the constant colour coefficient. A same-origin viewer uses temporary object URLs. Photos and results stay in tab memory. The original training pipeline is separate.
- Sources for the model specification and tensor conventions include [Tencent FreeSplatter](https://github.com/TencentARC/FreeSplatter) and [the LocalAI GGUF port](https://github.com/localai-org/free-splatter.cpp/tree/bf636c4fc2cf4117649eccab64909d3937bbbcdb). Neo3D implements the web inference kernels directly in WGSL. See [Tencent terms](try/LICENSE-FreeSplatter.txt) and [LocalAI license](try/LICENSE-LocalAI.txt). The upstream model states that it is not intended for use within the EU. Weights are excluded from Git.

## Checks on 30 December 2026

Edge on Windows, NVIDIA RTX 3050 Laptop GPU with 4 GB, high-performance adapter selected for the test. Elapsed time includes shader compilation, reading the locally available weights, inference and packing. It excludes initial download, photo selection and viewer startup. These are individual runs, not quality comparisons to the 100-view native pipeline.

| Input | Views | Time | Output splats |
| --- | ---: | ---: | ---: |
| Loader, existing synthetic renders | 3 | 18.3–22.0 s | 284,156 |
| Microphone, synthetic PNG inputs | 4 | 28.4 s | 276,851 |
| Buddha, real captures prepared with existing masks and rotations | 4 | 27.0 s | 492,866 |

[Loader screenshot](screenshots/browser-loader.png) · [Buddha screenshot](screenshots/browser-buddha.png)

The rear of the loader loses detail and the Buddha has soft edges. No comparison on held-out views has been established. A test with the automatically selected Intel adapter ended before completion. The test environment denied Edge direct access to the external checkpoint host. Every successful browser run used local weights. Duplicate detection, cancellation, retry, orbit, viewer reset and SPLAT byte size were checked with browser requests restricted to local reads.

## Reproduce checks

```sh
node --test tests/browser_lab.test.mjs
python -m unittest discover -s tests
```

Use Node 24 for the browser modules. The optional end-to-end check requires Puppeteer available to Node, the local model and a running lab. Set `NEO3D_TEST_ORIGIN=http://127.0.0.1:3030` for the standalone lab, or use the default Studio homepage at port 3010. Set `NEO3D_TEST_BROWSER` to the Edge executable and `NEO3D_TEST_DISCRETE=1` to request a high-performance GPU for a test session. Run `node tests/browser_e2e.cjs` for the example or pass two to four image paths.

For numerical diagnostics install the optional Node package `webgpu@0.6.2` in a test environment, make it available via NODE_PATH and install frontend dependencies. The Python reference needs NumPy and CUDA PyTorch. The trace writes private, uncompressed tensors to ignored scratch space.

```sh
node scripts/trace_browser_model.mjs scratch/data/lego/train/r_0.png scratch/data/lego/train/r_1.png
python scripts/check_browser_model.py scratch/browser-ml/object.gguf scratch/browser-ml/inputs.f32 scratch/browser-ml/logits.f32
```

The two-view test on the original synthetic training frames compared 12,058,624 logits. Mean absolute error was about 0.000031. Maximum absolute error was about 0.089, above the strict 0.005 diagnostic limit. Nine of 524,288 predicted opacities crossed the visibility threshold differently. The strict reference check remains open. It measures raw network output agreement, not rendered image quality.

## Project phases

1. **Browser inference** — verified the object checkpoint and executed the complete 24-layer model on WebGPU.
2. **Studio and viewer integration** — added the static lab, file selection, cancellation, progress, camera controls and SPLAT export while retaining native Studio.
3. **Quality and device validation** — measure held-out PSNR and SSIM, investigate numerical outliers, test ordinary phone photos and improve integrated GPU behaviour.
4. **Hybrid refinement** — validate camera recovery, background masks and a short optional multi-view refinement pass. Introduce larger sets only when alignment and memory checks succeed.
5. **Deployment** — verify download, caching, recovery and model distribution terms on an HTTPS preview. Benchmark across devices. Keep main unchanged until approval.
