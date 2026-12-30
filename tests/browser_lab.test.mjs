import assert from 'node:assert/strict';
import {test} from 'node:test';
import {openAsBlob, existsSync} from 'node:fs';
import {adapterFor,patchify} from '../docs/try/inference.mjs';
import {pack} from '../docs/try/splats.mjs';
import {MODEL_SIZE, weights} from '../docs/try/weights.mjs';

test('unsupported devices fail before inference',async()=>{
  await assert.rejects(adapterFor(null),/WebGPU/);
  await assert.rejects(adapterFor({requestAdapter:async()=>({info:{isFallbackAdapter:true}})}),/WebGPU/);
  await assert.rejects(adapterFor({requestAdapter:async()=>({limits:{maxStorageBufferBindingSize:16384}})}),/buffer/);
});
test('reject incompatible or damaged checkpoints', async()=>{
  await assert.rejects(weights(new Blob(['corrupt']),0),/625 MB/);
  await assert.rejects(weights({size:MODEL_SIZE,slice:()=>new Blob(['bad'])},0),/verification/);
  await assert.rejects(weights({size:MODEL_SIZE},24),/625 MB/);
});
test('patches are ordered by view, tile and RGB channel',()=>{
  const a=new Uint8Array(512*512*4), b=a.slice();
  a[0]=255;a[1]=128;a[4*8]=255;b[2]=255;
  const out=patchify([a,b]);
  assert.equal(out[0],1);
  assert.equal(out[64],Math.fround(128/255));
  assert.equal(out[192],1);
  assert.equal(out[512*512*3+128],1);
  assert.throws(()=>patchify([a]),/views/);
  assert.throws(()=>patchify(Array(5).fill(a)),/views/);
  assert.throws(()=>patchify([a,a.slice(1)]),/dimensions/);
});
test('browser export is a finite 32-byte splat with viewer orientation and correct colour',()=>{
  const raw=new Float32Array(256*23);
  for(let j=0;j<256;j++) raw.set([j/256,2,3,0,0,1],j*23);
  for(let j=0;j<256;j++) raw[j*23+19]=1;
  raw[15]=-20;
  const {info,data}=pack(raw);
  assert.equal(info.count,255);
  assert.equal(data.byteLength,255*32);
  assert.deepEqual(Array.from(new Float32Array(data,0,3)),[1/256,-2,-3]);
  assert.deepEqual(Array.from(new Uint8Array(data,24,8)),[128,128,199,128,128,255,128,128]);
  assert.ok(info.object.radius>0);
  raw[23]=NaN;
  assert.throws(()=>pack(raw),/parameters/);
  assert.throws(()=>pack(new Float32Array(18)),/Incomplete/);
});
const path='scratch/browser-ml/object.gguf';
test('all 25 model sections match the pin',{skip:!existsSync(path)},async()=>{
  const model=await openAsBlob(path);
  for(let i=-1;i<24;i++) {
    const group=await weights(model,i);
    if(i===-1) assert.equal(group.head.byteLength,1024*1472*2);
    else assert.equal(group.up.byteLength,4096*1024*2);
  }
});
