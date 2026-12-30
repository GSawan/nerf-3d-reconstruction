// Headless contract test. Real studio/worker modules and Dawn compute. JSDOM,
// sharp and an in-process worker shim stand in for the browser UI and decoding.
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import path from 'node:path'
import {readFile} from 'node:fs/promises'
import assert from 'node:assert/strict'
const deps=createRequire(path.resolve(process.env.NEO_DEPS||'scratch/labdeps','package.json'))
const {create,globals}=await import(pathToFileURL(deps.resolve('webgpu')))
const sharp=createRequire(new URL('../frontend/package.json',import.meta.url))('sharp')
const {JSDOM}=deps('jsdom')
const root=new URL('../docs/lab/',import.meta.url)
const {window}=new JSDOM(await readFile(new URL('index.html',root),'utf8'),{url:'http://localhost/lab/'})
Object.assign(globalThis,globals,{document:window.document,self:globalThis})
const adapter=create([])
Object.defineProperty(navigator,'gpu',{value:adapter,configurable:true})
const byId=id=>document.getElementById(id)
let requests=0,finished,mesh,run,download,results
const files=JSON.parse(await readFile(new URL('radio/transforms.json',root)))
globalThis.fetch=async url=>{
  assert.match(url,/^\.\/radio\/(view-\d\d\.webp|transforms\.json)$/)
  requests++
  return new Response(await readFile(new URL(url,root)))
}
globalThis.createImageBitmap=async file=>{
  const raw=await sharp(Buffer.from(await file.arrayBuffer())).resize(320,320).ensureAlpha().raw().toBuffer()
  return {data:raw,width:320,height:320,close(){}}
}
globalThis.OffscreenCanvas=class{
  getContext(){return {drawImage(photo){this.photo=photo},getImageData(){return this.photo}}}
}
window.HTMLCanvasElement.prototype.getContext=function(type){
  if(type==='webgl2')return null
  return {createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData(){}}
}
globalThis.ResizeObserver=class{observe(){} disconnect(){}}
globalThis.cancelAnimationFrame=()=>{}
Object.defineProperties(byId('display'),{clientWidth:{value:550},clientHeight:{value:480}})
const make=URL.createObjectURL
URL.createObjectURL=b=>{if(b.type==='application/octet-stream')download=b;return make(b)}
window.HTMLAnchorElement.prototype.click=function(){assert.ok(this.download.endsWith('.ply'))}
globalThis.Worker=class{
  constructor(url){assert.equal(url.href,new URL('worker.mjs',root).href)}
  postMessage(data){
    this.active=true
    const job=this
    run=Promise.resolve().then(async()=>{
      if(!job.active)return
      globalThis.postMessage=(data,transfer=[])=>{
        if(!job.active)return
        const value=structuredClone(data,{transfer})
        if(value.mesh){mesh=value.mesh;results=value.metrics;finished++}
        job.onmessage({data:value})
      }
      await self.onmessage({data})
    })
  }
  terminate(){this.active=false}
}
await import('../docs/lab/worker.mjs')
await import('../docs/lab/app.mjs')
const click=id=>byId(id).click()
const build=async()=>{
  finished=0;click('build');await run
  assert.equal(finished,1,byId('error').textContent)
  assert.ok(!byId('results').hidden)
  assert.equal(document.querySelectorAll('canvas').length,1)
  assert.ok(mesh.indices.every(i=>i<mesh.points.length/3))
  assert.ok(mesh.points.every(Number.isFinite))
  assert.ok(results.fit>.85)
  console.log(results.engine,results.grid,results.count,'views',mesh.indices.length/3,'faces',
    'input IoU',results.fit.toFixed(4),'duration ms',Math.round(results.totalMs))
}
click('build');click('cancel');await run
assert.equal(requests,0);assert.ok(byId('loading').hidden)
await build()
assert.equal(requests,37);assert.equal(results.engine,'WebGPU')
click('save')
const bytes=Buffer.from(await download.arrayBuffer()),end=bytes.indexOf('end_header\n')+11
assert.ok(bytes.toString('ascii',0,end).includes('element vertex '+mesh.points.length/3+'\n'))
assert.equal(bytes.length,end+27*mesh.points.length/3+13*mesh.indices.length/3)
const {render}=await import('../docs/lab/mesh.mjs')
const {calibrate}=await import('../docs/lab/photos.mjs')
const fake=files.frames.map(()=>({width:320,x0:0,x1:240,y0:0,y1:220}))
calibrate(fake,files.frames.map(frame=>({frame})),files)
const {rgb}=render(mesh,{size:512,camera:fake[2].camera.map((v,i)=>i<8?v*512/320:v)},true)
await sharp(rgb,{raw:{width:512,height:512,channels:3}}).png().toFile('scratch/radio-result.png')
click('again')
assert.equal(document.querySelectorAll('canvas').length,0)
click('own')
const photos=await Promise.all(files.frames.slice(0,24).map(async({file_path:name})=>
  new File([await readFile(new URL('radio/'+name,root))],name,{type:'image/webp'})))
const drop=photos=>byId('pick').ondrop({preventDefault(){},dataTransfer:{files:photos}})
drop(photos.slice(0,3));assert.ok(byId('build').disabled)
drop(Array(9).fill(photos[0]));assert.match(byId('error').textContent,/unique/)
drop([...photos].reverse())
byId('quality').value='fine'
await build()
assert.equal(results.grid,176)
assert.equal(results.poses.fov,30)
assert.equal(results.calibrated,false)
assert.equal(requests,37)
click('again')
drop([...photos,new File([JSON.stringify(files)],'transforms.json')])
await new Promise(resolve=>setTimeout(resolve,10))
Object.defineProperty(navigator,'gpu',{value:undefined})
await build()
assert.equal(results.calibrated,true)
assert.equal(results.engine,'CPU')
assert.equal(results.grid,96)
assert.equal(requests,37)
console.log('Passed sample, cancellation, photo order, validation, export, orbit, calibration and CPU fallback')
// A close-up cut off by the original sensor boundary must not remove the
// mesh outside that view. Compare both implementations on cropped masks.
const {photograph}=await import('../docs/lab/photos.mjs')
const {carveCPU,carveGPU}=await import('../docs/lab/field.mjs')
const cropped=[]
for(const item of photos){
  const image=await sharp(Buffer.from(await item.arrayBuffer())).resize(128).ensureAlpha().raw().toBuffer()
  for(let y=0;y<128;y++)if(y<24||y>=104)for(let x=0;x<128;x++)image[4*(y*128+x)+3]=0
  cropped.push(photograph(image,128,item.name,128,80,0,true))
}
assert.ok(cropped.some(p=>p.extend))
calibrate(cropped,files.frames.slice(0,24).map(frame=>({frame})),files)
const cpu=carveCPU(cropped,40,1)
const hw=await carveGPU(adapter,cropped,40,1)
assert.ok(hw.field.some(f=>f>0))
const differences=cpu.field.reduce((n,f,i)=>n+Number((f>0)!==(hw.field[i]>0)),0)
assert.ok(differences<10)
console.log('Cropped-view CPU/GPU sign disagreements',differences,'of',cpu.field.length)
window.close()
process.exit(0)
