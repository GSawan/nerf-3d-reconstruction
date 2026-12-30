# Neo3D browser studio

Open [the studio](./index.html) from the static site over HTTPS or localhost. From a checkout with Node 22 or later, run the following in the project root.

```sh
node scripts/lab-serve.mjs
```

Open [the local studio](http://127.0.0.1:4177/lab/), choose **Try sample** and press **Reconstruct**. This experiment runs from static files. It has no Python server, third-party endpoints, or external CDN imports. The sample downloads 36 small WebP views and camera calibration, not a finished model. You can regenerate the inputs with `node scripts/lab-fixture.mjs` after installing the frontend dependencies.

## Bring your own photos

- Start with a solid, stationary subject filling most of the frame on a plain contrasting background. Include the entire subject. Alpha cutouts are preferable. Choose 8 to 160 images together. All accepted images contribute to the reconstruction.
- **Ordered orbit** uses natural filename order. Aim for 24 to 48 equally spaced views in one complete turn at fixed height, focal length and distance. Keep the center stable. Set the elevation and reverse direction if the object appears mirrored. The solver tries five fields of view and estimates small angle and position corrections from the opposite subset of frames. Only a better mask fit on a coarse grid enables the corrections. Arbitrary handheld camera tracking remains open work.
- **Calibrated** accepts a matching NeRF Synthetic transforms JSON in the same selection. Use unique base names, an OpenGL camera-to-world 4×4 matrix per frame, centered undistorted pinhole cameras and horizontal field of view in radians. World units are normalized for viewing. A single file may describe more views than selected.
- Inspect the result by dragging, pinching or scrolling. Check the clay view for geometry and the reconstruction report for the actual compute path. Download a colored triangle mesh as binary PLY. Its dimensions are relative. Gaussian splat viewers expecting opacity and covariance fields cannot read this mesh as a splat.

## How it works

A module worker reads images one at a time into a 320 × 320 working canvas. It estimates the foreground from transparency or border colors. A signed distance map per silhouette feeds a WebGPU compute shader. Each invocation projects a grid point into the input views. Calibrated full-frame captures use the intersection. For cropped calibrated cutouts, the worker treats projections outside the image as unknown and requires support from at least one third of the cameras, with a minimum of three. Ordered and cropped captures with 16 or more views tolerate one conflicting mask per voxel. CPU surface nets extract an indexed mesh. A depth buffer and surface normals select visible colors. Unobserved vertices can borrow neighbor colors or remain gray. This is visual hull reconstruction. It does not train V1's CUDA Gaussian model.

Standard and Fine request 128³ and 176³ grids. When the worker cannot complete a WebGPU dispatch, it retries a 96³ CPU preview and records the reason. Browser GPU limits do not expose exact VRAM. Cancel terminates the worker. The viewer uses WebGL 2 where available with a lower fidelity software rendering fallback.

## Measurements

The following is a local Node/Dawn hardware WebGPU run on NVIDIA Ampere. Each row used 100 NeRF Synthetic training images, a 128³ grid and 10 separate test views at 320 × 320. Runtime spans local input decode through PLY serialization and excludes evaluation, browser rendering and downloads.

| Object | Total | GPU stage | Faces | Test silhouette IoU | Mean test PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loader | 3.75 s | 0.67 s | 63,516 | 95.88% | 20.83 dB |
| Chair | 2.92 s | 0.32 s | 42,232 | 96.44% | 25.43 dB |
| Microphone | 2.55 s | 0.32 s | 20,856 | 84.94% | 20.85 dB |

IoU is the overlap of projected and reference masks divided by their union. PSNR assesses RGB pixel error against a white background, in decibels. Both are higher for closer matches. No SSIM was measured. The studio's outline overlap uses input views, so it is a consistency check only. Do not compare the scores directly with V1 at different image sizes and render settings.

On the generated radio, the 36 calibrated views gave 99.18% input silhouette overlap. With calibration withheld from the 24 evenly spaced low views, the orbit solver selected 30° horizontal field of view and reached 98.81% input overlap at 176³. The actual horizontal angle was 0.53 radians. For a more difficult check, 34 [Buddha](https://doi.org/10.5281/zenodo.1203283) photos with precomputed masks and poses gave 78.84% input overlap at 176³. Clipped views, missing detail and stray fragments remain a limitation. This did not test automatic segmentation of unmodified real photos.

Hardware compute was exercised via Dawn. Browser integration tests use simulated DOM, image decoding and worker boundaries. Real Chrome/Edge, mobile and cross-device timing still need validation. Do not rely on this for thin wires, reflective objects, hidden cavities, complex scenes or measurements. Silhouettes can fill missing recesses. Surface nets can produce disconnected or non-manifold edges.

## Reproduce the tests

With Node 24 and dependencies from the frontend installed, use a disposable test directory under the ignored scratch folder.

```sh
npm install --prefix scratch/labdeps --no-save webgpu@0.6.2 jsdom@26.1.0
node tests/lab-integration.mjs
node tests/browser-bench.mjs scratch/data/lego scratch/data/chair scratch/data/mic
```

The integration test includes the radio fixture. The benchmark needs separate local copies of the [NeRF Synthetic](https://www.matthewtancik.com/nerf) images and transforms_train.json and transforms_test.json under each given directory. Use r_0 through r_99 for train and every twentieth test frame from r_0 through r_180 for these figures. The reference test also compares GPU and CPU occupancy at 32³. See the [main project](../../README.md) for original dataset and viewer credits.
