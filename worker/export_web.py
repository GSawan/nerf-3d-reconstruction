"""Create a static, self-hosted Neo3D scene without uploading source photographs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import zipfile

import numpy as np
from plyfile import PlyData


def object_width(xyz, obj):
    """Robust horizontal orbit radius relative to the enclosing sphere."""
    local = xyz - obj["center"]
    up = np.asarray(obj["up"])
    horizontal = local - np.outer(local @ up, up)
    radius = np.percentile(np.linalg.norm(horizontal, axis=1), 99.8)
    return float(np.clip(radius / max(obj["radius"], 1e-6), .48, 1))


def preview(folder, packed, info):
    """Small depth-ordered point projection for the studio history."""
    from PIL import Image, ImageDraw
    pos = packed[:, :12].copy().view("<f4").astype(float)
    obj = info.get("object")
    if obj:
        front, up = np.array(obj["front"]), np.array(obj["up"])
        right = np.cross(up, front)
        right /= max(1e-8,np.linalg.norm(right))
        local = pos - obj["center"]
        xy = local @ np.stack([right,-up]).T / max(obj["radius"],1e-6)*104 + 128
        depth = -local @ front
    else:
        c=info["cameras"][0]
        local=(pos-c["position"]) @ np.array(c["rotation"])
        depth=local[:,2]
        xy=local[:,:2]/np.maximum(.0001,depth[:,None])*c["fy"]*256/c["height"]+128
    keep=(xy.min(1)>=0)&(xy.max(1)<256)&(packed[:,27]>30)
    if not obj:
        keep &= depth>0
    ids=np.flatnonzero(keep)
    ids=ids[np.argsort(-depth[ids])]
    canvas=Image.new("RGB",(256,256),"#eef0ea")
    draw=ImageDraw.Draw(canvas)
    for i in ids[::max(1,len(ids)//60000)]:
        x,y=xy[i]
        draw.ellipse((x-2,y-2,x+2,y+2),fill=tuple(map(int,packed[i,24:27])))
    if not obj and info.get("orientations"):
        transform = {2:0,3:3,4:1,5:5,6:4,7:6,8:2}.get(info["orientations"][0])
        if transform is not None:
            canvas = canvas.transpose(Image.Transpose(transform))
    canvas.resize((128,128),Image.Resampling.LANCZOS).save(folder/"preview.jpg",quality=90)


def export(folder: Path, first=0):
    cloud = PlyData.read(str(folder / "model.ply"))["vertex"].data
    cameras = json.loads((folder / "gs_output" / "cameras.json").read_text())
    cameras.sort(key=lambda c: c["img_name"])
    from PIL import Image
    codes=[]
    for c in cameras:
        path=folder/'gs_dataset/images'/c['img_name']
        if path.is_file():
            with Image.open(path) as im:
                codes.append(im.getexif().get(274,1))
        else:
            codes.append(1)
    cameras = [{k: c[k] for k in ("position", "rotation", "width", "height", "fy")} for c in cameras]
    if not cameras or not 0 <= first < len(cameras):
        raise ValueError("Select an aligned camera index.")
    dest = folder / "web"
    dest.mkdir(exist_ok=True)
    opacity = 1 / (1 + np.exp(-np.clip(cloud["opacity"], -60, 60)))
    # Same alpha cutoff as the full-resolution browser viewer.
    keep = opacity * 255 >= 5
    def fields(keys):
        return np.column_stack([cloud[k][keep] for k in keys])
    xyz = fields("xyz")
    scale = np.exp(np.clip(fields(["scale_0", "scale_1", "scale_2"]), -20, 12))
    dc = fields(["f_dc_0", "f_dc_1", "f_dc_2"])
    quat = fields(["rot_0", "rot_1", "rot_2", "rot_3"])
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-8)
    if not len(xyz) or not all(np.isfinite(a).all() for a in [xyz, scale, dc, quat]):
        raise ValueError("Invalid splat data")
    packed = np.empty((len(xyz), 32), dtype=np.uint8)
    floats = packed[:, :24].view("<f4")
    floats[:, :3], floats[:, 3:] = xyz, scale
    packed[:, 24:27] = np.clip(np.rint((.5 + .28209479177387814 * dc) * 255), 0, 255)
    packed[:, 27] = np.rint(opacity[keep] * 255)
    packed[:, 28:] = np.clip(np.rint(128 + 128 * quat), 0, 255)
    packed.tofile(dest / "scene.splat")
    info = dict(orientations=codes,cameras=cameras, first=first, count=len(xyz), center=np.median(xyz, axis=0).tolist())
    coverage = folder / "coverage.json"
    if coverage.exists():
        info["coverage"] = json.loads(coverage.read_text(encoding="utf-8"))
    obj = folder / "object.json"
    if obj.exists():
        info["object"] = json.loads(obj.read_text(encoding="utf-8"))
        info["horizontal"] = object_width(xyz, info["object"])
    try:
        preview(folder,packed,info)
    except Exception as exc:
        print("Thumbnail unavailable",exc)
    (dest / "view.json").write_text(json.dumps(info, separators=(",", ":")), encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    deps = root / "frontend" / "node_modules"
    splats = deps / "@mkkellogg" / "gaussian-splats-3d"
    for src, filename in [
        *[(deps / "three/examples/jsm/exporters" / name, name) for name in ("OBJExporter.js","GLTFExporter.js")],
        (root / "worker" / "object_viewer.html", "index.html"),
        (deps / "three/examples/jsm/objects/MarchingCubes.js", "marching.js"),
        (splats / "build" / "gaussian-splats-3d.module.js", "splats.js"),
        (splats / "LICENSE", "LICENSE-splats.txt"),
        (deps / "three" / "build" / "three.module.js", "three.module.js"),
        (deps / "three" / "build" / "three.core.js", "three.core.js"),
        (deps / "three" / "LICENSE", "LICENSE-three.txt"),
    ]:
        shutil.copyfile(src, dest / filename)
    tmp = folder / "web.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for name in ("index.html", "OBJExporter.js","GLTFExporter.js","marching.js", "splats.js", "three.module.js", "three.core.js", "LICENSE-splats.txt",
                     "LICENSE-three.txt", "scene.splat", "view.json"):
            z.write(dest / name, name)
    os.replace(tmp, folder / "web.zip")
    print(f"Packed {len(xyz):,} Gaussians, {len(cameras)} cameras, {packed.nbytes:,} bytes for scene.splat")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--first", type=int, default=0)
    args = p.parse_args()
    export(args.folder.resolve(), args.first)
