"""Render a smooth camera path directly from a trained Neo3D scene using GraphDeco."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed job folder")
    parser.add_argument("output", type=Path)
    parser.add_argument("--views", required=True, help="Comma-separated zero-based aligned camera indices")
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    train = Path(os.environ["REPIX_GS_TRAIN_SCRIPT"]).resolve()
    sys.path.insert(0, str(train.parent))
    import numpy as np
    import torch
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import Rotation, RotationSpline
    from gaussian_renderer import render, GaussianModel
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix
    from types import SimpleNamespace

    root = args.folder
    cameras = sorted(json.loads((root / "gs_output/cameras.json").read_text()), key=lambda c: c["img_name"])
    views = [cameras[int(i)] for i in args.views.split(",")]
    if len(views) < 2 or args.width < 16 or args.width % 2 or args.fps < 1 or args.seconds <= 0:
        parser.error("Choose two or more cameras, an even width and a positive duration and fps.")
    c = views[0]
    w = args.width
    h = 2 * round(w * c["height"] / c["width"] / 2)
    fovx = 2 * math.atan(c["width"] / (2*c["fx"]))
    fovy = 2 * math.atan(c["height"] / (2*c["fy"]))
    points = np.array([v["position"] for v in views])
    rotations = Rotation.from_matrix([v["rotation"] for v in views])
    # Chord length in position + angle reduces acceleration around uneven keyframes.
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    angles = (rotations[1:] * rotations[:-1].inv()).magnitude()
    knots = np.cumsum(np.r_[0, np.maximum(lengths + angles, 1e-5)])
    position = PchipInterpolator(knots, points)
    orientation = RotationSpline(knots, rotations)
    ply = root / "model.ply"
    with ply.open("rb") as f:
        header = f.read(4096).split(b"end_header")[0]
    degree = round(math.sqrt(1 + header.count(b" f_rest_")/3)) - 1
    model = GaussianModel(degree)
    model.load_ply(str(ply))
    proj = getProjectionMatrix(0.01, 1000., fovx, fovy).T.cuda()
    bg = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "3", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(args.output)]
    with torch.no_grad(), subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        try:
            for u in np.linspace(0, 1, max(2, round(args.seconds * args.fps))):
                t = (0.5 - 0.5 * math.cos(math.pi * u)) * knots[-1]
                c2w = np.eye(4)
                c2w[:3,:3] = orientation(t).as_matrix()
                c2w[:3,3] = position(t)
                world = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda").T
                camera = MiniCam(w, h, fovy, fovx, 0.01, 1000., world, world @ proj)
                frame = render(camera, model, pipe, bg)["render"]
                video.stdin.write((frame.clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy().tobytes())
        finally:
            video.stdin.close()
        if video.wait():
            raise SystemExit("ffmpeg failed")
    print(args.output)

if __name__ == "__main__":
    main()
