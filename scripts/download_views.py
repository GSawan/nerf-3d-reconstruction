"""Fetch a subset of the Blender NeRF benchmark. Only data files are saved."""
from pathlib import Path
import urllib.request as u
import time, json, sys, concurrent.futures as f

base='https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/resolve/main/'
def download(item):
    path = Path('scratch/data') / item
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): return
    for attempt in range(4):
        try:
            with u.urlopen(base+item,timeout=35) as r:
                raw=r.read()
            if item.endswith('.png'):
                if raw[:8]!=b'\x89PNG\r\n\x1a\n' or len(raw)<5000: raise ValueError('invalid PNG')
            else:
                assert 'frames' in json.loads(raw)
            path.write_bytes(raw)
            return
        except Exception as ex:
            if attempt==3: print(item,ex,flush=True)
            time.sleep(1+attempt)
if __name__=='__main__':
    for scene in sys.argv[1:]:
        assert scene in ('chair','lego','mic','drums','ficus','hotdog','ship','materials')
        todo=[scene+'/transforms_'+split+'.json' for split in ['train','test']]
        todo += [scene+'/train/r_%d.png'%i for i in range(100)]
        todo += [scene+'/test/r_%d.png'%i for i in range(0,200,20)]
        with f.ThreadPoolExecutor(10) as executor:
            for j,_ in enumerate(executor.map(download,todo)):
                if j%20==0:print(scene,j,flush=True)
        print(scene,"finished",flush=True)
