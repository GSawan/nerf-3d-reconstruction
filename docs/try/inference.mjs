import { weights } from './weights.mjs';
import { attention, normalize, projection } from './kernels.mjs';

export const SIZE = 512;
const TOKENS = 4096, STRIDE = 1024 * 4;

// Convert white-composited RGBA frames to view / patch / channel / row / column.
export function patchify(frames) {
  if (frames.length < 2 || frames.length > 4) throw Error('Use two to four object views.');
  const pixels = SIZE*SIZE;
  const out = new Float32Array(frames.length*pixels*3);
  let i = 0;
  for (const rgba of frames) {
    if (rgba.length !== pixels*4) throw Error('Invalid input dimensions.');
    for (let py=0;py<SIZE;py+=8) for (let px=0;px<SIZE;px+=8)
      for (let c=0;c<3;c++) for (let y=py;y<py+8;y++) for (let x=px;x<px+8;x++)
        out[i++] = rgba[(y*SIZE + x)*4+c]/255;
  }
  return out;
}

export async function adapterFor(gpu) {
  const adapter = await gpu?.requestAdapter({powerPreference:'high-performance'});
  if (!adapter || adapter.info?.isFallbackAdapter) throw Error('Hardware WebGPU is unavailable. Try desktop Chrome or Edge with graphics acceleration enabled.');
  if (adapter.limits.maxStorageBufferBindingSize < 67108864 || adapter.limits.maxComputeWorkgroupStorageSize < 16384)
    throw Error('The GPU buffer limits are too low for this model.');
  return adapter;
}

// Each run owns its GPU device. One layer of weights + reused activation buffers,
// even when running all 24 transformer blocks on a small GPU.
export async function infer(gpu, file, frames, progress=()=>{}, signal) {
  const input = patchify(frames);
  const count = frames.length*TOKENS;
  const adapter = await adapterFor(gpu);
  const device = await adapter.requestDevice();
  let failure;
  device.lost.then(info=>{ failure=Error('GPU disconnected. Close other GPU apps and try again. '+info.message); });
  device.onuncapturederror = e=>{failure=Error(e.error.message);};
  const check = () => { signal?.throwIfAborted(); if (failure) throw failure; };
  const stop = () => device.destroy();
  signal?.addEventListener('abort', stop, {once:true});
  const {queue} = device;
  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  function alloc(size, usage=storage) {return device.createBuffer({size,usage});}
  function upload(tensors, reuse={}) {
    for (const [key,data] of Object.entries(tensors)) {
      reuse[key] ??= alloc(data.byteLength);
      queue.writeBuffer(reuse[key],0,data);
    }
    return reuse;
  }
  async function compile(label,code) {
    const module=device.createShaderModule({label,code});
    const {messages} = await module.getCompilationInfo();
    const errors=messages.filter(m=>m.type==='error');
    if(errors.length) throw Error(label+' '+errors.map(m=>m.lineNum+' '+m.message).join(' '));
    return device.createComputePipelineAsync({label,layout:'auto',compute:{module,entryPoint:'main'}});
  }
  function dispatch(encoder, pipeline, buffers, x, y=1) {
    const entries = buffers.map((b,binding)=>({binding,resource:b.buffer?b:{buffer:b}}));
    const pass=encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries}));
    pass.dispatchWorkgroups(x,y);
    pass.end();
  }
  async function run(cmd) {
    queue.submit([cmd.finish()]);
    await queue.onSubmittedWorkDone();
    check();
  }
  try {
    check();
    progress(0,'Compiling GPU programs');
    const [embed, norm, project, attend, residual, up, down, head] = await Promise.all([
      compile('patches',projection(192,1024,'patch')), compile('normalization',normalize),
      compile('qkv',projection(1024,1024)), compile('attention',attention(count)),
      compile('attention residual',projection(1024,1024,'residual')),
      compile('mlp up',projection(1024,4096,'gelu')),compile('mlp down',projection(4096,1024,'residual')),
      compile('gaussians',projection(1024,1472,'head'))
    ]);
    check();
    const shared = upload(await weights(file,-1));
    const {tokens}=upload({tokens:input});
    const [x,n,q,k,v,a]=Array.from({length:6},()=>alloc(count*STRIDE));
    const wide=alloc(TOKENS*4096*4);
    const cmd=device.createCommandEncoder();
    dispatch(cmd,embed,[tokens,shared.patch,x,shared.position,shared.views],32,count/32);
    await run(cmd);
    tokens.destroy();
    const layer={};
    for (let block=0; block<24; block++) {
      check();
      progress(block+1,'Reconstructing · layer '+(block+1)+' of 24');
      upload(await weights(file,block),layer);
      const enc=device.createCommandEncoder();
      dispatch(enc,norm,[x,layer.norm1,n],count);
      for (const [w,dst] of [[layer.q,q],[layer.k,k],[layer.v,v]])
        dispatch(enc,project,[n,w,dst],32,count/32);
      // Keep dispatches short on integrated GPUs. Split queries only: keys
      // and values still include every photo for every output token.
      const chunk = adapter.info?.vendor === 'nvidia' ? count : 1024;
      await run(enc);
      for(let start=0; start<count; start+=chunk){
        check();
        const cmd=device.createCommandEncoder();
        const part=buffer=>({buffer,offset:start*STRIDE,size:chunk*STRIDE});
        dispatch(cmd,attend,[part(q),k,v,part(a)],chunk/64,16);
        await run(cmd);
      }
      const ff=device.createCommandEncoder();
      dispatch(ff,residual,[a,layer.out,x],32,count/32);
      dispatch(ff,norm,[x,layer.norm2,n],count);
      // Slice the 4096-wide MLP by view to stay below the default binding limit.
      for (let i=0;i<frames.length;i++) {
        const part=buffer=>({buffer,offset:i*TOKENS*STRIDE,size:TOKENS*STRIDE});
        dispatch(ff,up,[part(n),layer.up,wide],128,TOKENS/32);
        dispatch(ff,down,[wide,layer.down,part(x)],32,TOKENS/32);
      }
      await run(ff);
    }
    progress(25,'Decoding Gaussian parameters');
    for(const b of [q,k,v,a,wide,...Object.values(layer)]) b.destroy();
    const bytes=count*1472*4;
    const logits=alloc(bytes,storage|GPUBufferUsage.COPY_SRC);
    const readback=alloc(bytes,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    const end=device.createCommandEncoder();
    dispatch(end,norm,[x,shared.norm,n],count);
    dispatch(end,head,[n,shared.head,logits,shared.bias],46,count/32);
    end.copyBufferToBuffer(logits,0,readback,0,bytes);
    await run(end);
    await readback.mapAsync(GPUMapMode.READ);
    const output=new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    check();
    return output;
  } finally {
    signal?.removeEventListener('abort',stop);
    device.destroy();
  }
}
