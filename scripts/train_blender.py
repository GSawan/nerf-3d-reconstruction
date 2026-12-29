"""Object training and held-out evaluation on posed Blender RGBA photographs."""
import os,sys,json,time,math,argparse,random
from pathlib import Path
from types import SimpleNamespace

start=time.perf_counter()
sys.path.insert(0,str(Path(os.environ["REPIX_GS_TRAIN_SCRIPT"]).parent))
import numpy as np
import cv2
import torch
from scipy.ndimage import binary_erosion
from scene.cameras import MiniCam
from gaussian_renderer import GaussianModel,render
from arguments import OptimizationParams,PipelineParams
from utils.graphics_utils import getProjectionMatrix
from fused_ssim import fused_ssim

def read_frames(root,split,width,manifest=None):
    meta=manifest if manifest else json.loads((root/f"transforms_{split}.json").read_text())
    fov=meta['camera_angle_x']
    f=width/2/math.tan(fov/2)
    proj=getProjectionMatrix(.01,100.,fov,fov).T.cuda()
    views=[]
    for i,frame in enumerate(meta['frames']):
        file=Path(frame['path']) if manifest else root/split/f'r_{i}.png'
        if not file.is_file():continue
        rgba=cv2.imread(str(file),cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.shape[2]!=4:continue
        rgba=cv2.resize(rgba,(width,width),interpolation=cv2.INTER_AREA)
        c=np.array(frame['transform_matrix'])
        c[:3,1:3]*=-1
        w=torch.tensor(np.linalg.inv(c),dtype=torch.float32,device='cuda').T
        cam=MiniCam(width,width,fov,fov,.01,100.,w,w@proj)
        cam.image_name=file.name
        cam.info=dict(position=c[:3,3].tolist(),rotation=c[:3,:3].tolist(),width=width,height=width,fx=f,fy=f,img_name=file.name)
        cam.rgba=torch.from_numpy(rgba[:,:,[2,1,0,3]].copy()).permute(2,0,1).contiguous().cuda()
        views.append(cam)
    return views

@torch.no_grad()
def init_hull(views,side=144):
    # Carve away any voxel outside the training silhouettes. Only seed the surface.
    axis=torch.linspace(-1.38,1.38,side,device='cuda')
    xyz=torch.cartesian_prod(axis,axis,axis)
    ids=torch.arange(len(xyz),device='cuda')
    size=views[0].image_width
    for view in views if len(views)<=20 else views[::2]:
        M=view.world_view_transform
        p=xyz[ids]@M[:3,:3]+M[3,:3]
        uv=(p[:,:2]/p[:,2:]*view.info['fx']+size/2).long()
        ok=(uv>=0).all(1)&(uv<size).all(1)
        uv.clamp_(0,size-1)
        ids=ids[ok&(view.rgba[3,uv[:,1],uv[:,0]]>10)]
    grid=np.zeros(side**3,bool)
    grid[ids.cpu().numpy()]=True
    grid=grid.reshape((side,)*3)
    surface=grid & ~binary_erosion(grid)
    sel=np.flatnonzero(surface)
    if len(sel)<500:raise RuntimeError("Insufficient common silhouette")
    if len(sel)>48000:sel=np.random.choice(sel,48000,replace=False)
    xyz=xyz[sel]
    colors=[]
    for view in views[::5]:
        M=view.world_view_transform
        p=xyz@M[:3,:3]+M[3,:3]
        uv=(p[:,:2]/p[:,2:]*view.info['fx']+size/2).long().clamp_(0,size-1)
        colors.append(view.rgba[:3,uv[:,1],uv[:,0]].T.float()/255.)
    return SimpleNamespace(points=xyz.cpu().numpy(),colors=torch.stack(colors).median(0).values.cpu().numpy())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--steps',default=3600,type=int)
    ap.add_argument('--size',default=480,type=int)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    random.seed(23);torch.manual_seed(23);np.random.seed(23)
    root=Path('scratch/data')/args.name
    out=args.output or Path('scratch/objects')/args.name
    (out/'gs_output').mkdir(parents=True,exist_ok=True)
    manifest=json.loads(args.manifest.read_text()) if args.manifest else None
    train=read_frames(root,'train',args.size,manifest)
    if len(train)<(6 if manifest else 40):raise ValueError('Not enough usable posed RGBA views')
    if manifest and len(train)!=len(manifest['frames']):raise ValueError('Could not decode every calibrated upload')
    print('Training views',len(train),flush=True)
    (out/'gs_output'/'cameras.json').write_text(json.dumps([v.info for v in train]))
    parser=argparse.ArgumentParser()
    optim=OptimizationParams(parser)
    pipe=PipelineParams(parser)
    params=parser.parse_args([])
    opt=optim.extract(params)
    pipe=pipe.extract(params)
    opt.position_lr_max_steps=args.steps
    opt.feature_lr=.006
    opt.opacity_lr=.055
    model=GaussianModel(2)
    model.create_from_pcd(init_hull(train),train,3.)
    model.training_setup(opt)
    window=[]
    means=[]
    queue=[]
    for i in range(1,args.steps+1):
        if not queue:queue=random.sample(train,len(train))
        view=queue.pop()
        if i in [1300,2400]:model.oneupSHdegree()
        model.update_learning_rate(i)
        bg=torch.rand(3,device="cuda")
        rgba=view.rgba.float()/255.
        target=rgba[:3]*rgba[3:]+bg[:,None,None]*(1-rgba[3:])
        result=render(view,model,pipe,bg)
        rgb=result['render']
        loss=.8*(rgb-target).abs().mean()+.2*(1-fused_ssim(rgb[None],target[None]))
        loss.backward()
        with torch.no_grad():
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            if i<args.steps*.75 and len(model.get_xyz)<145000:
                visible=result['visibility_filter']
                radii=result['radii']
                model.max_radii2D[visible]=torch.maximum(model.max_radii2D[visible],radii[visible])
                model.add_densification_stats(result['viewspace_points'],visible)
                if i>=400 and i%150==0:
                    model.densify_and_prune(.0003,.018,3.,None,radii)
            if args.manifest:
                window.append(loss.detach())
                if len(window)==200:
                    means.append(float(torch.stack(window).mean()))
                    window.clear()
                    if i>=args.steps*.9 and len(means)>=4 and max(means[-4:])-min(means[-4:])<.003*max(means[-4:]):
                        print("Loss plateau at step",i,flush=True)
                        break
            if i%250==0:print(f'{i}/{args.steps} [training] Gaussians {len(model.get_xyz)} loss {loss.item():.5f}',flush=True)
    with torch.no_grad():
        model.save_ply(str(out/'model.ply'))
        elapsed=time.perf_counter()-start
        if manifest:
            points=model.get_xyz.detach().cpu().numpy()
            low,high=np.percentile(points,[.5,99.5],axis=0)
            center=(low+high)/2
            radius=float(np.percentile(np.linalg.norm(points-center,axis=1),99.8))
            config=dict(title=args.name.title(),center=center.tolist(),radius=radius,
                        up=[0,0,1],front=[-.59,-.81,0],elevation=.36,minPitch=-.025)
            (out/'object.json').write_text(json.dumps(config))
            (out/'training-report.json').write_text(json.dumps(dict(training_views=len(train),
                seconds=elapsed,steps=i,source=manifest['source'],evaluation='none')))
            print('Calibrated upload model exported',flush=True)
            return
        scores=[]
        for v in read_frames(root,'test',args.size):
            rgba=v.rgba.float()/255.
            target=rgba[:3]*rgba[3:]+1-rgba[3:]
            pred=render(v,model,pipe,torch.ones(3,device='cuda'))['render']
            scores.append([v.image_name,-10*math.log10((pred-target).square().mean().item()),fused_ssim(pred[None],target[None]).item()])
            cv2.imwrite(str(out/v.image_name), (pred.permute(1,2,0).cpu().numpy()[:,:,::-1]*255).astype('uint8'))
        report=dict(name=args.name,training_views=len(train),test_views=len(scores),seconds=elapsed,steps=args.steps,size=args.size,gaussians=len(model.get_xyz),per_view=scores)
        if scores:report.update(psnr=np.mean([i[1] for i in scores]),ssim=np.mean([i[2] for i in scores]))
        (out/'metrics.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)

if __name__=='__main__':main()
