import {calibrate} from './photos.mjs'
import {estimateOrbit} from './orbit.mjs'
import {carveGPU,carveCPU} from './field.mjs'
import {extract,paint} from './mesh.mjs'

export async function reconstruct(photos,frames,manifest,options,gpu,progress=()=>{}){
  const started=performance.now()
  if(photos.length<8||photos.length>160) throw Error('Choose 8–160 views of one object.')
  const hashes=new Set()
  for(const p of photos){
    let hash=2166136261
    for(let i=0;i<p.rgba.length;i++) hash=Math.imul(hash^p.rgba[i],16777619)
    hashes.add(hash)
  }
  if(hashes.size<8)throw Error('Fewer than 8 distinct views. Remove duplicate photos and capture more angles.')
  if(hashes.size<photos.length&&!manifest)throw Error('Repeated photos break the turntable spacing. Remove exact duplicates and try again.')
  progress(15,'Aligning cameras')
  let poses
  if(manifest)calibrate(photos,frames,manifest)
  else poses=estimateOrbit(photos,options,t=>progress(15+10*t,'Fitting camera angles'))
  const aligned=performance.now()
  const skip=(!manifest||photos.some(p=>p.extend))&&photos.length>=16?1:0
  const report=t=>progress(26+35*t,'Reconstructing shape')
  let volume,warning
  try{
    volume=await carveGPU(gpu,photos,options.detail?176:128,skip,report)
  }catch(error){
    warning=String(error.message||error)
    progress(26,'Switching to CPU preview')
    volume=carveCPU(photos,96,skip,t=>progress(26+35*t,'Reconstructing on CPU'))
  }
  const {grid,engine,field,vendor,architecture,isFallbackAdapter,bufferBytes}=volume
  const carved=performance.now()
  progress(62,'Building the surface')
  const mesh=extract(field,grid)
  const stats=paint(mesh,photos,grid,t=>progress(66+t*32,'Projecting photo colors'))
  if(stats.fit<.42) throw Error('The recovered shape covers too little of the subject. Check the turntable order and camera settings, or use calibrated views.')
  return {mesh,metrics:{engine,vendor,architecture,isFallbackAdapter,grid,warning,bufferBytes,
    count:photos.length,alpha:photos.filter(p=>p.alpha).length,poses,calibrated:!!manifest,
    alignmentMs:aligned-started,carveMs:carved-aligned,surfaceMs:performance.now()-carved,...stats}}
}
