// Run with Node 22+ and Dawn. Use separate train/test folders, as in NeRF Synthetic.
import {createRequire} from 'node:module'
import {readdir,readFile} from 'node:fs/promises'
import path from 'node:path'
import assert from 'node:assert/strict'
import {photograph,calibrate,matchFrames} from '../docs/lab/photos.mjs'
import {carveGPU,carveCPU} from '../docs/lab/field.mjs'
import {extract,paint,render,ply} from '../docs/lab/mesh.mjs'
const deps=createRequire(path.resolve(process.env.NEO_DEPS||'scratch/labdeps','package.json'))
const {create,globals}=await import('node:url').then(({pathToFileURL})=>import(pathToFileURL(deps.resolve('webgpu'))))
Object.assign(globalThis,globals)
const sharp=createRequire(new URL('../frontend/package.json',import.meta.url))('sharp')
const size=320
async function load(dir,split,space){
  const info=JSON.parse(await readFile(path.join(dir,'transforms_'+split+'.json')))
  const files=(await readdir(path.join(dir,split))).filter(s=>/\.png$/.test(s)).map(name=>({name}))
  const frames=matchFrames(files,info)
  const photos=[]
  for(const {file} of frames){
    const rgba=await sharp(path.join(dir,split,file.name)).resize(size,size).ensureAlpha().raw().toBuffer()
    photos.push(photograph(rgba,size,file.name))
  }
  assert.ok(photos.length>0)
  return {photos,space:calibrate(photos,frames,info,space)}
}
const round=x=>+x.toFixed(4)
const gpu=create([])
for(const dir of process.argv.slice(2)){
  const start=performance.now(),{photos,space}=await load(dir,'train')
  const ready=performance.now()
  const {field,grid,...info}=await carveGPU(gpu,photos,128,0)
  const carved=performance.now()
  const mesh=extract(field,grid),stats=paint(mesh,photos,grid)
  const result=ply(mesh),done=performance.now()
  assert.ok(mesh.points.every(Number.isFinite)&&mesh.indices.every(i=>i<mesh.points.length/3))
  assert.ok(stats.fit>.6&&stats.coverage>.4)
  const {photos:test}=await load(dir,'test',space)
  let iou=0,psnr=0
  for(const p of test){
    const {rgb,depth}=render(mesh,p,true)
    let intersection=0,union=p.count,mse=0
    for(let j=0;j<size*size;j++){
      if(Number.isFinite(depth[j])){if(p.mask[j])intersection++;else union++}
      for(let k=0;k<3;k++){
        const alpha=p.rgba[4*j+3]/255
        mse+=(p.rgba[4*j+k]*alpha+255*(1-alpha)-rgb[3*j+k])**2
      }
    }
    iou+=intersection/union;psnr+=10*Math.log10(255**2*3*size*size/mse)
  }
  const cpu=carveCPU(photos,32,0),ref=await carveGPU(gpu,photos,32,0)
  const diff=cpu.field.reduce((s,v,i)=>s+Number((v>0)!==(ref.field[i]>0)),0)
  assert.ok(diff<10)
  console.log(JSON.stringify({scene:path.basename(dir),train:photos.length,test:test.length,size,grid,...info,
    decodeMs:Math.round(ready-start),gpuMs:Math.round(carved-ready),meshColorExportMs:Math.round(done-carved),
    totalMs:Math.round(done-start),vertices:mesh.points.length/3,faces:mesh.indices.length/3,plyBytes:result.length,
    trainIoU:round(stats.fit),observed:round(stats.coverage),testIoU:round(iou/test.length),
    testPSNR:round(psnr/test.length),cpuGpuDisagreementsAt32:diff}))
}
