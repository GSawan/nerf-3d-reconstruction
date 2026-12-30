import {photograph,matchFrames} from './photos.mjs'
import {reconstruct} from './reconstruct.mjs'

const report=(percent,label)=>self.postMessage({percent,label})
async function readPhoto(file,calibrated){
  const image=await createImageBitmap(file,{imageOrientation:'from-image'})
  try{
    const s=320,scale=s/Math.max(image.width,image.height)
    const w=Math.round(image.width*scale),h=Math.round(image.height*scale)
    if(Math.min(w,h)<48)throw Error('Use individual camera photos instead of panorama strips.')
    const ctx=new OffscreenCanvas(s,s).getContext('2d',{willReadFrequently:true})
    ctx.imageSmoothingQuality='high'
    ctx.drawImage(image,(s-w)>>1,(s-h)>>1,w,h)
    return photograph(ctx.getImageData(0,0,s,s).data,s,file.name,w,h,0,calibrated)
  }finally{image.close()}
}
self.onmessage=async({data})=>{
  try{
    const start=performance.now()
    let {files,manifest,options,sample}=data
    if(sample){
      const r=await fetch('./radio/transforms.json')
      if(!r.ok)throw Error('Cannot load the sample camera settings.')
      manifest=await r.json()
      files=manifest.frames.map(f=>({name:f.file_path}))
    }
    const frames=matchFrames(files,manifest),photos=[]
    if(frames.length<8||frames.length>160)throw Error('Choose 8–160 photos.')
    for(const [i,{file}] of frames.entries()){
      report(2+13*i/frames.length,'Reading view '+(i+1)+' of '+frames.length)
      let source=file
      if(sample){
        const res=await fetch('./radio/'+file.name)
        if(!res.ok)throw Error('The radio sample is missing a view.')
        source=new File([await res.blob()],file.name,{type:'image/webp'})
      }
      try{photos.push(await readPhoto(source,!!manifest))}
      catch(e){throw Error('Check '+file.name+'. '+e.message)}
    }
    const {mesh,metrics}=await reconstruct(photos,frames,manifest,options,navigator.gpu,report)
    metrics.totalMs=performance.now()-start
    self.postMessage({mesh,metrics},Object.values(mesh).map(a=>a.buffer))
  }catch(e){self.postMessage({error:e.message||String(e)})}
}
