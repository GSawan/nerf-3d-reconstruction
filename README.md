# Neo3D

**Reconstruct a 3D object or scene from overlapping photos or a short video.** Explore the result in a browser, inspect individual Gaussians, or export a self-contained viewer.

[Try the gallery](#run-the-interactive-gallery) · [Screenshots](#inside-the-studio) · [Benchmarks](#measured-results) · [Run reconstruction](docs/setup.md) · [Limitations](#where-it-can-fail)

![Neo3D home with a reconstruction of the yellow tracked loader](docs/screenshots/home.webp)

Neo3D evolved from the NeRF project in this repository. The current renderer uses **3D Gaussian Splatting**. COLMAP estimates camera poses for ordinary photographs. A PyTorch and CUDA training pipeline fits colored 3D Gaussians. The browser projects these Gaussians into the current camera view as you orbit the result.

## Browser reconstruction experiment

Run `StartNeo3D.cmd --browser` to try **Browser lab** using only the local static server. The original Studio is available from `StartNeo3D.cmd`. The new page uses WebGPU to reconstruct a single object from 2–4 isolated views and opens the result in Neo3D's existing viewer. Choose **Try the loader** for a reproducible example.

The first use needs a 625 MB FreeSplatter-O checkpoint. See [setup, model terms, measurements and remaining issues](docs/browser-lab.md) before running the experiment. Larger captures and full scenes still use native Studio.

![Three-view browser reconstruction of the loader](docs/screenshots/browser-loader.png)

## Run the interactive gallery

The repository includes four compact 3D reconstructions and their viewer. To try them, use Python 3 and a WebGL 2 browser. No model training, account, npm install, or CUDA toolkit is required for this demo.

```sh
git clone https://github.com/GSawan/nerf-3d-reconstruction.git
cd nerf-3d-reconstruction
python -m http.server 8080 --bind 127.0.0.1 --directory docs
```

Open [the gallery on localhost](http://127.0.0.1:8080/). Pick a model, drag to orbit and scroll or pinch to zoom. Try **Geometry** or open **How it works** to inspect point centres, change camera presets and export a turntable. Use HTTP so the browser can load the JavaScript modules and scene files.

| Loader | Chair |
| --- | --- |
| ![Loader reconstruction](docs/screenshots/loader.webp) | ![Chair reconstruction](docs/screenshots/chair.webp) |
| [49,299 splats](docs/scenes/loader/scene.splat) · 100 views | [34,025 splats](docs/scenes/chair/scene.splat) · 100 views |
| **Microphone** | **Buddha** |
| ![Microphone reconstruction](docs/screenshots/microphone.webp) | ![Buddha reconstruction](docs/screenshots/buddha.webp) |
| [23,681 splats](docs/scenes/microphone/scene.splat) · 100 views | [74,657 splats](docs/scenes/buddha/scene.splat) · 67 photos |

The images above are screenshots. The links beneath them point to the binary models. The [rendered turntable](frontend/public/lego.mp4) shows the Loader in motion.

## Native GPU website preview

On a configured Windows host, `StartNeo3D.cmd` opens the personal studio. Use `StartNeo3D.cmd --preview` for the visitor workflow with separate session histories. Both run the original Gaussian pipeline. See [host setup and limitations](docs/setup.md#visitor-preview-on-a-gpu-host).

## Inside the studio

![Studio with photo and video input, reconstruction modes and quality settings](docs/screenshots/studio.webp)

1. **Capture.** Walk around a stationary subject. Keep the lens and zoom fixed. Aim for 60–80% overlap between adjacent views. The studio accepts 3–300 JPEG or PNG images or samples up to 120 frames from a browser-decodable video.
2. **Prepare.** Uploads are batched. The worker resizes large images, skips exact duplicates and flags potentially blurry or poorly exposed frames for review.
3. **Align.** COLMAP extracts and matches features, registers cameras and triangulates sparse points. If alignment is partial, the viewer reports how many images contributed.
4. **Train.** Balanced targets 4,000 iterations. High Quality targets 7,000. A late loss plateau can end training early. Memory recovery can lower resolution or use a verified intermediate model.
5. **Isolate.** Object mode combines U²-Netp masks across camera views, corrects EXIF orientation and filters disconnected fragments. Full scene keeps the surroundings and offers navigation between capture poses.
6. **Export.** Save a PLY, a compact SPLAT, a PNG, a turntable recording or a static website ZIP. GLB and OBJ export the approximate untextured surface.

| Estimated surface | Gaussian centres |
| --- | --- |
| ![Marching cubes surface of the loader](docs/screenshots/geometry.webp) | ![Point view and camera controls](docs/screenshots/points.webp) |

[Windows setup and reproduction guide](docs/setup.md) · [Pipeline and viewer checks](docs/verification-status.md)

## Measured results

These experiments used a **4 GB NVIDIA RTX 3050**. Each synthetic run used 100 calibrated RGBA training views and 10 predetermined held-out views. The clock covers initialization, optimization and PLY export. The figures exclude image capture, COLMAP, evaluation, and web packaging.

| NeRF Synthetic scene | Render size | Steps | Seconds | Mean PSNR ↑ | Mean SSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loader | 560 × 560 | 4,800 | 70.93 | 32.09 dB | 0.969 |
| Chair | 480 × 480 | 3,600 | 41.41 | 32.92 dB | 0.978 |
| Microphone | 560 × 560 | 4,800 | 42.63 | 33.28 dB | 0.982 |

PSNR measures pixel fidelity in decibels. SSIM compares local brightness, contrast and structure. Higher values indicate closer agreement with the reference images. These metrics were measured on CUDA renders against white backgrounds. They do not establish mesh accuracy or the fidelity of the compressed web representation.

A [separate real-photo run](docs/fresh-upload-result.json) registered all 34 Buddha photos and took **209.78 seconds** through automatic isolation and packaging. Some edge artifacts remained. The 67-photo gallery model uses a separately refined crop. No held-out quality score was measured for either real capture.

[Per-view results](docs/object-benchmark.json) · [Gallery files](docs/scenes/)

## Where it can fail

- **Missing angles.** Even perfect registration can leave an unseen side. Capture extra views around gaps and at different heights.
- **Reflections and thin surfaces.** Glass, polished metal, repeating textures and fine edges can confuse matching or segmentation. Inspect the unfiltered scene when available.
- **Isolation failure.** The fallback can contain the entire environment. Check the model for private background details before sharing.
- **Interrupted jobs.** Retry can reuse camera alignment and verified trained models. It cannot resume every optimizer step.
- **Geometry.** Marching cubes estimates a surface from Gaussian density. Holes and disconnected regions are possible. Check the shape before any physical use.
- **Hosting.** The gallery is static. The upload API is designed for trusted local use. Keep it on loopback. Hosting the gallery does not enable remote GPU reconstruction.

## Project structure

| Directory | Purpose |
| --- | --- |
| [frontend](frontend/) | Next.js homepage, capture studio and viewer shell |
| [backend](backend/) | FastAPI upload staging, queue, progress and downloads |
| [worker](worker/) | Alignment, training, isolation and browser export |
| [scripts](scripts/) | Local startup, benchmarks and gallery generation |
| [tests](tests/) | Upload, retry, orientation, calibration and export checks |
| [docs](docs/) | Static gallery, screenshots and evaluation data |

## Credits

Built by **[Gajjela Sawan](https://github.com/GSawan)**. The [MIT license](LICENSE) covers the application code. The [GraphDeco training software](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md) has separate non-commercial terms. The [Three.js](docs/viewer/LICENSE-three.txt) and [GaussianSplats3D](docs/viewer/LICENSE-splats.txt) notices accompany the browser viewer.

- [AliceVision Buddha Dataset](https://doi.org/10.5281/zenodo.1203283) by Simone Gasparini, Fabien Castan and Yann Lanthony, 2017, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Neo3D reconstructs the images and renders new views.
- [Tanks and Temples](https://www.tanksandtemples.org/) Truck dataset by Arno Knapitsch, Jaesik Park, Qian-Yi Zhou and Vladlen Koltun.
- [NeRF Synthetic (Mildenhall et al., 2020)](https://www.matthewtancik.com/nerf), used for the loader, chair and microphone training and evaluation.
- [U2-Net](https://github.com/xuebinqin/U-2-Net) / U2-Netp foreground model, [ONNX weights](https://huggingface.co/edgetools/u2netp).
- [COLMAP](https://github.com/colmap/colmap), [GraphDeco Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [Three.js](https://threejs.org/) and [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D).
