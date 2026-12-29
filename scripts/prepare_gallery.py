"""Prepare the five local demonstration scenes. Preserve the original full scenes."""
from pathlib import Path
import sys,json,shutil,zipfile
import numpy as np
from plyfile import PlyData,PlyElement
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'worker'))
from export_web import export
from datetime import datetime, timezone

for name in sys.argv[1:]:
    source=Path('scratch/objects')/name
    dest=Path('scratch/gallery')/('job_'+name.title())
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'gs_output').mkdir(exist_ok=True)
    cameras=source/'gs_output/cameras.json'
    shutil.copyfile(cameras,dest/'gs_output/cameras.json')
    C=json.loads(cameras.read_text())
    cloud=PlyData.read(str(source/'model.ply'))['vertex'].data
    pts=np.column_stack([cloud[k] for k in 'xyz'])
    settings=dict(title={'lego':'Loader','mic':'Microphone'}.get(name,name.title()),up=[0,0,1],front=[-.59,-.81,0],elevation=.47,minPitch=.025)
    if name=='buddha':
        R=np.array(C[35]['rotation'])
        x,y,z=(pts@R).T
        valid=(abs(x)<1.26)&(z>-.94)&(z<1.47)&(y>.035)&(y-.12*z<2.99)
        cloud=cloud[valid].copy()
        settings.update(center=(R@np.array([-.035,1.57,.25])).tolist(),radius=1.79,up=(-R[:,1]+.12*R[:,2]).tolist(),front=(-R[:,2]-.3*R[:,0]).tolist(),elevation=.1,minPitch=-.045)
        credit='Buddha Dataset (2017), Simone Gasparini, Fabien Castan and Yann Lanthony. https://doi.org/10.5281/zenodo.1203283 | CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ | Reconstructed and isolated in Neo3D.'
    elif name=='truck':
        cloud=PlyData.read('scratch/scenes/job_Truck/model.ply')['vertex'].data
        X,Y,Z=(cloud[k] for k in 'xyz')
        x=.935*X-.355*Z
        z=.355*X+.935*Z
        y=Y-.06*x
        valid=(x>-3.04)&(x<4.69)&(z>1.91)&(z<4.13)&(y>-.58)&(y<1.32)&(cloud['opacity']>-3.75)
        cloud=cloud[valid].copy()
        settings.update(center=[1.86,.48,2.53],radius=4.38,up=[.058,-1,-.022],front=[-.92,0,-.45],elevation=.25,minPitch=.09)
        credit='Truck from Tanks and Temples by Arno Knapitsch, Jaesik Park, Qian-Yi Zhou and Vladlen Koltun. Reconstructed and spatially cropped. https://www.tanksandtemples.org/'
    else:
        lo,hi=np.percentile(pts,[.05,99.95],axis=0)
        center=(lo+hi)/2
        radius=np.percentile(np.linalg.norm(pts-center,axis=1),99.95)
        settings.update(center=center.tolist(),radius=float(radius),elevation=.55 if name=='lego' else .36)
        credit='NeRF Synthetic data, Mildenhall et al. (ECCV 2020). Scene '+name+'. Reconstructed in Neo3D. https://www.matthewtancik.com/nerf'
    if name in ('truck','buddha'):
        from scipy.spatial import cKDTree
        xyz=np.column_stack([cloud[k] for k in 'xyz'])
        scale=np.maximum.reduce([cloud['scale_'+str(i)] for i in range(3)])
        d=cKDTree(xyz).query(xyz,k=6,workers=2)[0][:,-1]
        cloud=cloud[(d<settings['radius']*.044)&(scale<np.log(settings['radius']*.08))].copy()
    PlyData([PlyElement.describe(cloud,'vertex')],text=False).write(str(dest/'model.ply'))
    (dest/'object.json').write_text(json.dumps(settings))
    (dest/'CREDITS.txt').write_text(credit)
    export(dest)
    with zipfile.ZipFile(dest/'web.zip','a') as z:z.write(dest/'CREDITS.txt','CREDITS.txt')
    now=datetime.now(timezone.utc).isoformat()
    state=dict(status='completed',stage='completed',input_image_count=len(C),registered=len(C),progress_percent=100,started_at=now,updated_at=now,mode='object',title=settings['title'],web_ready=True,gaussians=len(cloud))
    if (source/'metrics.json').exists():state['metrics']=json.loads((source/'metrics.json').read_text())
    (dest/'status.json').write_text(json.dumps(state,indent=2))
    print(name,len(cloud),flush=True)
