"""Foreground voting in calibrated camera space. Keep originals intact."""
from pathlib import Path
import os
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import cv2, json, argparse, time, shutil
from plyfile import PlyData,PlyElement
from scipy.spatial import cKDTree
from scipy.ndimage import label

from PIL import Image, ImageOps

def orientation(file):
    if not file.is_file():
        return 1
    with Image.open(file) as image:
        return image.getexif().get(274, 1)

def camera_up(c, source):
    r=np.asarray(c['rotation'])
    code=orientation(source/c['img_name'])
    if code in (5,6,7,8):
        return r[:,0] * (1 if code in (7,8) else -1)
    return r[:,1] * (1 if code in (3,4) else -1)

def mask_image(net,file):
    # Predict upright, then invert EXIF to match COLMAP's raw pixel coordinates.
    with Image.open(file) as image:
        code=image.getexif().get(274,1)
        bgr=np.asarray(ImageOps.exif_transpose(image).convert("RGB"))[:,:,::-1]
    if bgr is None: raise ValueError(f"Image unreadable: {file.name}")
    rgb=cv2.resize(bgr,(320,320),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f')/255.
    rgb=(rgb-np.array([.485,.456,.406],dtype='f'))/np.array([.229,.224,.225],dtype='f')
    net.setInput(rgb.transpose(2,0,1)[None].copy())
    pred=net.forward()[0,0]
    mask=np.uint8(255*(pred-pred.min())/max(.0001,pred.max()-pred.min()))

    inverse={2:0,3:3,4:1,5:5,6:2,7:6,8:4}
    if code in inverse:
        return np.asarray(Image.fromarray(mask).transpose(Image.Transpose(inverse[code])))
    return mask

def prepare(folder,dest,model):
    if not model.is_file():
        raise FileNotFoundError("Object mode requires scratch/u2netp.onnx. See the local setup guide.")
    cv2.setNumThreads(3)
    net=cv2.dnn.readNetFromONNX(str(model))
    masks=dest/'masks'
    masks.mkdir(parents=True,exist_ok=True)
    cams=json.loads((folder/'gs_output/cameras.json').read_text())
    source=folder/'gs_dataset/images'
    for i,c in enumerate(cams):
        file=masks/(c['img_name']+'.png')
        if not cv2.imwrite(str(file),mask_image(net,source/c['img_name'])):
            raise OSError('Could not save foreground mask')
        if i%10==0:print('masks',i,flush=True)
    return cams

def votes(vertices,cams,masks):
    xyz=np.stack([vertices[k] for k in 'xyz'],1).astype('f')
    good=np.zeros(len(xyz),dtype=np.int32)
    seen=np.zeros_like(good)
    for c in cams:
        mask=cv2.imread(str(masks/(c['img_name']+'.png')),0)
        if mask is None:continue
        inside=np.mean(mask>110)
        if inside<.015 or inside>.96:continue
        mask=cv2.dilate(mask,np.ones((7,7),'uint8'))
        rot=np.asarray(c['rotation'],'f')
        pos=np.asarray(c['position'],'f')
        depth=xyz@rot[:,2]-pos@rot[:,2]
        z=np.maximum(depth,.0001)
        x=160+(xyz@rot[:,0]-pos@rot[:,0])*(320*c['fx']/c['width'])/z
        y=160+(xyz@rot[:,1]-pos@rot[:,1])*(320*c['fy']/c['height'])/z
        shown=(depth>.001)&(x>1)&(x<319)&(y>1)&(y<319)
        idx=np.flatnonzero(shown)
        seen[idx]+=1
        good[idx]+=mask[y[idx].astype('i'),x[idx].astype('i')]>90
    return xyz,good,seen

def distant_fragments(points):
    """Flag a small, far-separated tail without pruning sparse connected edges."""
    out = np.zeros(len(points), dtype=bool)
    if len(points) < 250:
        return out
    distances = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    order = np.argsort(distances)
    radii = distances[order]
    # Empty spherical shell guarantees at least this distance between groups.
    start = int(np.ceil(.975 * len(points))) - 1
    gaps = np.diff(radii[start:])
    cut = start + int(np.argmax(gaps))
    if radii[cut] > 0 and radii[cut + 1] > 1.55 * radii[cut]:
        out[order[cut+1:]] = True
    return out


def extract(folder,dest,model,threshold=.69,masks=None):
    started=time.perf_counter()
    dest.mkdir(exist_ok=True, parents=True)
    if masks is None:
        cams=prepare(folder,dest,model)
        masks=dest/'masks'
    else:
        cams=json.loads((folder/'gs_output/cameras.json').read_text())
        if not all((masks/(c['img_name']+'.png')).is_file() for c in cams):
            raise ValueError('Missing mask for a registered view')
    cloud=PlyData.read(str(folder/'model.ply'))['vertex'].data
    xyz,good,seen=votes(cloud,cams,masks)
    alpha=1/(1+np.exp(-np.clip(cloud['opacity'],-50,50)))
    score=good/np.maximum(1,seen)
    # Rescue edge samples only if they touch a highly supported core.
    indices=(score>=threshold)&(seen>=max(3,int(.15*len(cams))))&(alpha>.03)
    if indices.sum()<300:raise ValueError('Unable to isolate a consistent object. Try more photos with the subject centered.')
    core=indices & (score>=.82) & (good>=max(3,int(.25*len(cams))))
    if core.sum()>=100:
        extent=np.linalg.norm(np.ptp(np.percentile(xyz[core],[2,98],axis=0),axis=0))
        edge=np.flatnonzero((~indices)&(score>=threshold-.14)&(alpha>.08)&(good>=max(3,int(.2*len(cams)))))
        if len(edge):
            distance=cKDTree(xyz[core]).query(xyz[edge],workers=2)[0]
            indices[edge[distance<extent*.012]]=True
    ref=xyz[indices]
    bounds=np.percentile(ref,[1,99],axis=0)
    radius=np.linalg.norm(bounds[1]-bounds[0])/2
    index=np.flatnonzero(indices)
    density=cKDTree(ref).query(ref,k=7,workers=2)[0][:,-1]
    large=np.exp(np.maximum.reduce([cloud[k][index] for k in ('scale_0','scale_1','scale_2')]))
    indices[index[((density>radius*.046)&~core[index])|(large>radius*.105)]]=False
    if indices.sum()<250:raise ValueError("Not enough connected foreground geometry")
    # Remove small disconnected islands before computing the orbit pivot.
    points = xyz[indices]
    step = max(float(np.ptp(points,axis=0).max())/144, radius*.014,1e-6)
    voxels = ((points-points.min(0))/step).astype(int)
    grid = np.zeros(voxels.max(0)+1,dtype=bool)
    grid[tuple(voxels.T)] = True
    components,_ = label(grid,np.ones((3,3,3)))
    ids = components[tuple(voxels.T)]
    counts = np.bincount(ids)
    if counts.max() >= .5*len(points):
        indices[np.flatnonzero(indices)[(counts[ids] < .01*len(points)) & ~core[indices]]] = False
    picked = np.flatnonzero(indices)
    far = distant_fragments(xyz[picked])
    indices[picked[far]] = False
    # Low-retention captures may have unreliable masks on dark or thin surfaces.
    # Recover only inside the robust subject envelope, close to strong votes.
    if indices.mean() < .20 and len(cams) >= 12:
        anchors = xyz[indices]
        lower, upper = np.percentile(anchors,[.5,99.5],axis=0)
        size = np.linalg.norm(upper-lower)
        bounded = ((xyz>=lower-size*.012)&(xyz<=upper+size*.012)).all(axis=1)
        vertical = np.mean([camera_up(c,folder/'gs_dataset/images') for c in cams],axis=0)
        if np.linalg.norm(vertical) > .65:
            floor, top = np.percentile(anchors @ vertical,[1,99])
            bounded &= xyz @ vertical > floor + .12*(top-floor)
        candidates = np.flatnonzero(bounded & ~indices & (score>=.36) &
                                     (good>=max(4,len(cams)*.1)) & (alpha>.04))
        if candidates.size:
            tree = cKDTree(anchors)
            distance = tree.query(xyz[candidates],workers=2)[0]
            scale = np.exp(np.maximum.reduce([cloud[k][candidates] for k in ('scale_0','scale_1','scale_2')]))
            # Longer gaps require support on both sides along a local axis.
            enclosed = np.zeros(len(candidates),dtype=bool)
            for axis in range(3):
                shift = np.eye(3)[axis]*size*.10
                enclosed |= (tree.query(xyz[candidates]+shift,workers=2)[0] < size*.06) & (tree.query(xyz[candidates]-shift,workers=2)[0] < size*.06)
            indices[candidates[((distance<size*.085)|enclosed)&(scale<size*.045)]] = True
    points = xyz[indices]
    lo, hi = np.percentile(points,[.5,99.5],axis=0)
    center = (lo+hi)/2
    size = float(np.percentile(np.linalg.norm(points-center,axis=1),99.8))
    ups = np.array([camera_up(c,folder/'gs_dataset/images') for c in cams])
    up = np.mean(ups,axis=0)
    if np.linalg.norm(up)<.55:
        # Mixed phone orientations make image-space up unreliable.
        poses = np.array([c['position'] for c in cams])
        _, axes = np.linalg.eigh(np.cov(poses.T))
        normal = axes[:,0]
        up = normal if normal @ up >= 0 else -normal
    up /= np.linalg.norm(up)
    positions = np.array([c['position'] for c in cams])-center
    directions = positions/np.maximum(np.linalg.norm(positions,axis=1,keepdims=True),1e-8)
    first = np.argmin(abs(directions@up-.18))
    # Largest azimuth gap around the inferred subject, excluding overhead views.
    north=np.cross(up,np.eye(3)[np.argmin(abs(up))])
    north/=np.linalg.norm(north)
    east=np.cross(up,north)
    ring=directions[abs(directions@up)<.9]
    if len(ring)>=3:
        angles=np.sort(np.degrees(np.arctan2(ring@east,ring@north)))
        gap=float(np.max(np.diff(np.r_[angles,angles[0]+360])))
        (dest/'coverage-advice.json').write_text(json.dumps(dict(largest_gap=round(gap),ring_views=len(ring))))
    settings = dict(title='My object', center=center.tolist(), radius=size, up=up.tolist(),
                    front=directions[first].tolist(), elevation=.18, minPitch=-.08)
    (dest/'object.json').write_text(json.dumps(settings))
    reduced=cloud[indices].copy()
    PlyData([PlyElement.describe(reduced,'vertex')],text=False).write(str(dest/'model.ply'))
    (dest/'gs_output').mkdir(exist_ok=True)
    shutil.copyfile(folder/'gs_output/cameras.json',dest/'gs_output/cameras.json')
    report = dict(foreground_count=len(reduced), scene_count=len(cloud), distant_fragments=int(far.sum()))
    if len(reduced) < .015 * len(cloud) or len(reduced) > .97 * len(cloud):
        report["isolation_warning"] = (
            "Unusual foreground size. Check the subject and edges before sharing. "
            "The full scene is also available as a PLY in Studio.")
    (dest / "selection.json").write_text(json.dumps(report))
    print('selected',indices.sum(),len(xyz),'bounds',np.percentile(xyz[indices],[.2,1,50,99,99.8],axis=0), 'sec',time.perf_counter()-started,flush=True)
    return indices

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--model',type=Path,default=Path(__file__).resolve().parents[1]/'scratch/u2netp.onnx')
    parser.add_argument('--threshold',type=float,default=.69)
    parser.add_argument('--masks',type=Path,help='Use existing 320px masks matching the calibrated image names')
    args=parser.parse_args()
    extract(args.folder,args.dest,args.model,args.threshold,args.masks)
