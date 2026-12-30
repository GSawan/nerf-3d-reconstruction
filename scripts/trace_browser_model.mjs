// Optional diagnostic for developers. Uses Dawn to execute the browser kernels
// outside the UI. Writes input tensors and logits only under ignored scratch/.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { writeFileSync, openAsBlob } from 'node:fs';
import { infer, patchify } from '../docs/try/inference.mjs';

const require = createRequire(import.meta.url);
const {create,globals} = await import(pathToFileURL(require.resolve('webgpu')).href);
const sharp = createRequire(new URL('../frontend/package.json',import.meta.url))('sharp');
Object.assign(globalThis,globals);
const dir='scratch/browser-ml/';
const paths=process.argv.slice(2);
if(paths.length<2 || paths.length>4) throw Error('Pass 2–4 image paths.');
const input=await Promise.all(paths.map(path=>sharp(path).rotate()
  .resize(512,512,{fit:'contain',background:'white'}).flatten({background:'white'}).ensureAlpha().raw().toBuffer()));
writeFileSync(dir+'inputs.f32',patchify(input));
const model=await openAsBlob(dir+'object.gguf');
const gpu=create([]);
try{
  const out=await infer(gpu,model,input,(_layer,text)=>console.log(text));
  writeFileSync(dir+'logits.f32',out);
} catch(error) {
  console.error(error);
  process.exit(1);
}
// Dawn's Node binding keeps the event loop alive until the GPU is released.
process.exit(0);
