import {distances} from './photos.mjs'

// Each invocation computes one distance sample, in parallel over the 3D grid.
// A second minimum permits one noisy silhouette in sufficiently long captures.
export const shader = `
struct Camera { u:vec4f, v:vec4f, z:vec4f, eye:vec4f, bounds:vec4f }
struct Settings { grid:u32, width:u32, count:u32, skip:u32, start:u32 }
@group(0) @binding(0) var<storage,read> cameras:array<Camera>;
@group(0) @binding(1) var<storage,read> fields:array<f32>;
@group(0) @binding(2) var<storage,read_write> result:array<f32>;
@group(0) @binding(3) var<uniform> cfg:Settings;
@compute @workgroup_size(4,4,4)
fn carve(@builtin(global_invocation_id) id:vec3u){
  let n=cfg.grid;
  let w=cfg.width;
  let cell=id+vec3u(0,0,cfg.start);
  if(any(cell>=vec3u(n))){return;}
  let idx=cell.x+n*(cell.y+cell.z*n);
  if(any(cell==vec3u(0))||any(cell==vec3u(n-1))){result[idx]=-1.; return;}
  let p=vec4f(vec3f(cell)*(2./f32(n-1))-1.,1.);
  var votes=0u;
  var first=1e5;
  var second=1e5;
  for(var j=0u;j<cfg.count;j++){
    let cam=cameras[j];
    let z=dot(cam.z,p);
    let uv=vec2f(dot(cam.u,p),dot(cam.v,p))/max(z,0.00001)+f32(w)*.5-.5;
    // Outside a cropped calibration view there is no negative evidence.
    if(cam.bounds.x>=0. && (z<=0. || any(uv<cam.bounds.xy)||any(uv>=cam.bounds.zw))){ continue; }
    votes++;
    var dist=-1000.;
    if(z>0.&&all(uv>=vec2f(0.))&&all(uv<vec2f(f32(w-1)))){
      let q=vec2u(uv);
      let a=(j*w+q.y)*w+q.x;
      let f=fract(uv);
      dist=mix(mix(fields[a],fields[a+1],f.x),mix(fields[a+w],fields[a+w+1],f.x),f.y);
    }
    second=min(second,max(first,dist));
    first=min(first,dist);
    if(select(first,second,cfg.skip==1u) < -4.){break;}
  }
  if(votes<max(3u,cfg.count/3u)){result[idx]=-4.;return;}
  result[idx]=clamp(select(first,second,cfg.skip==1u),-4.,4.);
}`

export async function carveGPU(gpu, photos, grid, skip, progress=()=>{}) {
  const adapter=await gpu?.requestAdapter({powerPreference:'high-performance'})
  if(!adapter) throw Error('No WebGPU adapter')
  const {vendor,architecture,isFallbackAdapter}=adapter.info??{}
  const device=await adapter.requestDevice()
  const n=photos.length,s=photos[0].size,bytes=grid**3*4
  const allocated=[]
  const make=(size,usage)=>{
    if(size>device.limits.maxBufferSize||size>device.limits.maxStorageBufferBindingSize)
      throw Error('Device buffer limit reached')
    const b=device.createBuffer({size,usage})
    allocated.push(b)
    return b
  }
  let lost=false, error
  device.lost.then(()=>lost=true)
  device.onuncapturederror=e=>{error=e.error}
  try {
    device.pushErrorScope('validation')
    device.pushErrorScope('out-of-memory')
    const module=device.createShaderModule({code:shader})
    const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'carve'}})
    const {STORAGE,COPY_DST,COPY_SRC,MAP_READ,UNIFORM}=GPUBufferUsage
    const cams=make(n*80,STORAGE|COPY_DST),fields=make(n*s*s*4,STORAGE|COPY_DST)
    const result=make(bytes,STORAGE|COPY_SRC),params=make(32,UNIFORM|COPY_DST)
    const read=make(bytes,MAP_READ|COPY_DST)
    const clipped=photos.some(p=>p.extend)
    for(const [i,photo] of photos.entries()){
      const left=(s-photo.width)>>1,top=(s-photo.height)>>1
      const bounds=clipped?[left,top,left+photo.width-1,top+photo.height-1]:[-1,-1,-1,-1]
      device.queue.writeBuffer(cams,i*80,new Float32Array([...photo.camera,...bounds]))
      device.queue.writeBuffer(fields,i*s*s*4,distances(photo))
    }
    const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
      entries:[cams,fields,result,params].map((buffer,binding)=>({binding,resource:{buffer}}))})
    // Bounded submissions keep the display responsive on integrated GPUs.
    for(let z=0;z<grid;z+=8){
      device.queue.writeBuffer(params,0,new Uint32Array([grid,s,n,skip,z]))
      const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass()
      pass.setPipeline(pipeline);pass.setBindGroup(0,bind)
      pass.dispatchWorkgroups(Math.ceil(grid/4),Math.ceil(grid/4),2)
      pass.end();device.queue.submit([encoder.finish()])
      await device.queue.onSubmittedWorkDone()
      if(lost||error) throw error||Error('GPU disconnected')
      progress(Math.min(1,(z+8)/grid))
    }
    const copy=device.createCommandEncoder()
    copy.copyBufferToBuffer(result,0,read,0,bytes)
    device.queue.submit([copy.finish()])
    for(let i=0;i<2;i++){
      const fault=await device.popErrorScope()
      if(fault) throw fault
    }
    await read.mapAsync(GPUMapMode.READ)
    const field=new Float32Array(read.getMappedRange().slice(0))
    read.unmap()
    return {field,grid,engine:'WebGPU',vendor,architecture,isFallbackAdapter,bufferBytes:2*bytes+n*s*s*4+80*n+32}
  } finally {
    for(const b of allocated)b.destroy()
    device.destroy()
  }
}

export function carveCPU(photos,grid,skip,progress=()=>{}) {
  const clipped=photos.some(p=>p.extend)
  const maps=photos.map(distances),s=photos[0].size,n=grid
  const field=new Float32Array(n**3).fill(-1)
  const minVotes=Math.max(3,Math.floor(photos.length/3))
  for(let k=1;k<n-1;k++){
    const z=2*k/(n-1)-1
    for(let j=1;j<n-1;j++) for(let i=1;i<n-1;i++){
      const x=2*i/(n-1)-1,y=2*j/(n-1)-1
      let first=1e5,second=1e5,votes=0
      for(let v=0;v<photos.length;v++){
        const m=photos[v].camera,d=x*m[8]+y*m[9]+z*m[10]+m[11]
        const u=(x*m[0]+y*m[1]+z*m[2]+m[3])/d+s/2-.5
        const w=(x*m[4]+y*m[5]+z*m[6]+m[7])/d+s/2-.5
        if(clipped){
          const {width,height}=photos[v],l=(s-width)>>1,t=(s-height)>>1
          if(d<=0||u<l||w<t||u>=l+width-1||w>=t+height-1)continue
        }
        votes++
        let dist=-1000
        if(d>0&&u>=0&&w>=0&&u<s-1&&w<s-1){
          const a=(w|0)*s+(u|0),fx=u%1,fy=w%1,f=maps[v]
          dist=(1-fy)*((1-fx)*f[a]+fx*f[a+1])+fy*((1-fx)*f[a+s]+fx*f[a+s+1])
        }
        second=Math.min(second,Math.max(first,dist));first=Math.min(first,dist)
        if((skip?second:first)<-4) break
      }
      field[i+n*(j+n*k)]=votes<minVotes?-4:Math.min(4,Math.max(-4,skip?second:first))
    }
    progress(k/(n-1))
  }
  return {field,grid,engine:'CPU'}
}
