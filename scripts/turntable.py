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
    parser.add_argument("name", choices=["Lego","Mic","Chair","Buddha","Truck"])
    args = parser.parse_args()
    import cv2
    cv2.setNumThreads(2)
    train = Path(os.environ["REPIX_GS_TRAIN_SCRIPT"]).resolve()
    sys.path.insert(0, str(train.parent))
    import numpy as np
    import torch
    from gaussian_renderer import render, GaussianModel
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix
    from types import SimpleNamespace

    root = Path('scratch/gallery') / ('job_'+args.name)
    config = json.loads((root/'object.json').read_text())
    center = np.array(config['center'])
    def normalized(v):
        return v/np.linalg.norm(v)
    up = normalized(np.array(config['up']))
    side = normalized(np.cross(up,config['front']))
    front = normalized(np.cross(side,up))
    pitch = config['elevation']
    w = h = 896
    fovx = fovy = math.radians(35)
    out = Path('frontend/public') / args.name.lower()
    ply = root / "model.ply"
    with ply.open("rb") as f:
        header = f.read(4096).split(b"end_header")[0]
    degree = round(math.sqrt(1 + header.count(b" f_rest_")/3)) - 1
    model = GaussianModel(degree)
    model.load_ply(str(ply))
    proj = getProjectionMatrix(0.01, 1000., fovx, fovy).T.cuda()
    bg = torch.ones(3, device="cuda")
    pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
    @torch.no_grad()
    def frame(t):
        pos = center + config['radius']*3.72*((front*math.cos(t)+side*math.sin(t))*math.cos(pitch)+up*math.sin(pitch))
        forward = normalized(center-pos)
        right = normalized(np.cross(forward,up))
        c2w = np.eye(4)
        c2w[:3,:3] = np.column_stack((right,np.cross(forward,right),forward))
        c2w[:3,3] = pos
        world = torch.tensor(np.linalg.inv(c2w),dtype=torch.float32,device="cuda").T
        camera = MiniCam(w,h,fovy,fovx,.01,1000.,world,world @ proj)
        rgb = render(camera, model, pipe, bg)["render"]
        return (rgb.clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()

    cv2.imwrite(str(out.with_suffix('.webp')),frame(0)[:,:,::-1],[cv2.IMWRITE_WEBP_QUALITY,94])
    if args.name != 'Lego':
        return
    args.output = out.with_suffix('.mp4')
    args.fps = 30
    cmd = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "3", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(args.output)]
    with torch.no_grad(), subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        try:
            for t in np.linspace(0, 2*math.pi, 360, endpoint=False):
                video.stdin.write(frame(t).tobytes())
        finally:
            video.stdin.close()
        if video.wait():
            raise SystemExit("ffmpeg failed")
    print(args.output)

if __name__ == "__main__":
    main()
