import { adapterFor, infer, SIZE } from './inference.mjs';
import { MODEL_URL, MODEL_SIZE } from './weights.mjs';
import { pack } from './splats.mjs';

const $ = id=>document.getElementById(id);
const loopback=['127.0.0.1','localhost'].includes(location.hostname);
const cacheName='neo3d-freesplatter-o-v1';
let ready=false, controller, frames=[], local=false, selecting=false, example=false;
if (loopback && location.pathname.startsWith('/gallery/')) {
  const port=Number(location.port);
  // The normal studio serves its gallery on the API port; preview is same-origin.
  $('studio').href = location.protocol+'//'+location.hostname+':'+(port>=8000 ? port-5000 : port)+'/upload';
  $('studio').hidden=false;
}
function status(text,error=false){
  $('status').textContent=text;
  $('status').classList.toggle('error',error);
}
function controls(){
  const busy=!!controller;
  $('photos').disabled=$('sample').disabled=busy||selecting;
  $('run').disabled=!ready||frames.length<2||busy||selecting;
  $('progress').hidden=$('cancel').hidden=!busy;
  $('run').hidden=busy;
}
async function check(){
  try {
    if(!window.isSecureContext) throw Error('Open this page over HTTPS or localhost.');
    const adapter=await adapterFor(navigator.gpu);
    const vendor=adapter.info?.vendor;
    $('device').textContent='WebGPU ready · '+(vendor?.toUpperCase() || 'hardware adapter');
    if (vendor==='intel') {
      $('advice').hidden=false;
      $('advice').textContent='Your browser chose Intel graphics. On dual-GPU laptops, select the high-performance GPU for your browser in system settings and restart it for faster reconstruction.';
    }
  } catch(e) {
    $('device').textContent=e.message;
    $('device').className='device error';
    return;
  }
  if(loopback) {
    try {
      const response=await fetch('object.gguf',{method:'HEAD',cache:'no-store'});
      local=response.ok && Number(response.headers.get('content-length'))===MODEL_SIZE && response.headers.get('accept-ranges')==='bytes';
      if(local) $('storage').textContent='FreeSplatter-O · 625 MB model available on this computer.';
    }catch{ /* Use the pinned download instead. */ }
  }
  ready=true;
  controls();
}
async function getModel(signal) {
  if(local){
    return {size:MODEL_SIZE,slice(start,end){return {async arrayBuffer(){
      const response=await fetch('object.gguf',{headers:{Range:'bytes='+start+'-'+(end-1)},signal,cache:'no-store'});
      if(response.status!==206 || Number(response.headers.get('content-length'))!==end-start)
        throw Error('Local model incomplete. Restart the lab and try again.');
      return response.arrayBuffer();
    }}}};
  }
  let cache;
  try {cache=await window.caches?.open(cacheName);}catch{ /* Private storage may be disabled. */ }
  const cached=await cache?.match(MODEL_URL);
  if(cached) {
    const blob=await cached.blob();
    if(blob.size===MODEL_SIZE) return blob;
    await cache.delete(MODEL_URL);
  }
  status('Downloading the object model…');
  const response=await fetch(MODEL_URL,{signal,credentials:'omit',cache:'no-store'}).catch(err=>{
    if(signal.aborted) throw err;
    throw Error('The browser could not download the model. Check access to Hugging Face. For a local clone, run python scripts/browser_lab.py --cache-model.');
  });
  if(!response.ok || !response.body) throw Error('The model host did not return the object model.');
  let total=0;
  const stream = response.body.pipeThrough(new TransformStream({transform(data,out){
    total+=data.length;
    if(total>MODEL_SIZE) throw Error('Unexpected model size.');
    status('Downloading model · '+Math.floor(total/1e6)+' of 625 MB');
    $('progress').value=26*total/MODEL_SIZE;
    out.enqueue(data);
  }}));
  const blob=await new Response(stream).blob();
  if(blob.size!==MODEL_SIZE) throw Error('Incomplete model download. Retry to continue.');
  if(cache) await cache.put(MODEL_URL,new Response(blob)).catch(()=>{});
  return blob;
}

async function prepare(file) {
  if(!['image/jpeg','image/png','image/webp'].includes(file.type) || file.size>50*1024**2)
    throw Error('Use JPEG, PNG or WebP photos up to 50 MB each.');
  const image=await createImageBitmap(file,{imageOrientation:'from-image'});
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=SIZE;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  try {
    const scale=SIZE/Math.max(image.width,image.height);
    const w=image.width*scale,h=image.height*scale;
    ctx.fillStyle='white';ctx.fillRect(0,0,SIZE,SIZE);
    ctx.imageSmoothingQuality='high';
    ctx.drawImage(image,(SIZE-w)/2,(SIZE-h)/2,w,h);
  } finally { image.close(); }
  const rgba=ctx.getImageData(0,0,SIZE,SIZE).data;
  const img=new Image();
  img.src=canvas.toDataURL('image/webp',.8);
  return {rgba,img};
}
async function select(files) {
  if(controller || selecting)return;
  selecting=true; controls(); status('');
  try {
    example=!files;
    if(!files) {
      files=await Promise.all([40,60,180].map(async i=>{
        const r=await fetch('loader-'+i+'.webp');
        if(!r.ok) throw Error('The example photos are unavailable.');
        return r.blob();
      }));
    }
    if(files.length<2 || files.length>4) throw Error('Choose 2–4 views. For larger sets use Studio. No photos were dropped.');
    const next=[], images=[], hashes=new Set();
    for (const file of files) {
      const {rgba,img}=await prepare(file);
      const key=new Uint8Array(await crypto.subtle.digest('SHA-256',rgba)).join('.');
      if(hashes.has(key))throw Error('Duplicate views detected. Choose distinct angles.');
      hashes.add(key);
      img.alt='Object view '+(next.length+1);
      images.push(img);next.push(rgba);
    }
    frames=next;
    $('thumbnails').replaceChildren(...images);
    $('caption').textContent=frames.length+' views selected';
    $('files').textContent='Click to replace selection';
    if(frames.length===2)status('Two views can leave gaps. Three or four are recommended.');
  } catch(e) {
    frames=[];$('thumbnails').replaceChildren();
    $('caption').textContent='Drop photos or browse';$('files').textContent='JPG, PNG or WebP';
    status(e.message,true);
  } finally { selecting=false;controls(); }
}
function clearResult() {
  $('viewport').replaceChildren();
  if(window.neo3dResult) {
    for (const url of Object.values(window.neo3dResult)) URL.revokeObjectURL(url);
    delete window.neo3dResult;
  }
  $('save').removeAttribute('href');
  $('setup').hidden=false;$('result').hidden=true;
}
function present({info,data},elapsed){
  clearResult();
  // The loader's known first camera was above the platform. Set its orbit
  // axis from the source camera, without modifying any predicted geometry.
  if(example){
    info.object.title='Loader';
    info.object.up=[0,0.829316318,0.558779359];
    info.object.elevation=Math.asin(info.object.up[2]);
  }
  const modelURL=URL.createObjectURL(new Blob([data],{type:'application/octet-stream'}));
  const infoURL=URL.createObjectURL(new Blob([JSON.stringify(info)],{type:'application/json'}));
  window.neo3dResult={modelURL,infoURL};
  $('save').href=modelURL;
  $('metrics').textContent=frames.length+' views · '+info.count.toLocaleString()+' splats · '+elapsed.toFixed(1)+' s after model setup';
  $('setup').hidden=true;$('result').hidden=false;
  const viewer=document.createElement('iframe');
  viewer.allowFullscreen=true;viewer.title='Your local 3D reconstruction';
  viewer.src='../viewer/?scene=browser';
  $('viewport').append(viewer);
  window.scrollTo(0,0);
}
async function reconstruct(){
  if(!ready || controller || selecting || frames.length<2) return;
  controller=new AbortController();
  const {signal}=controller;
  $('progress').value=0; controls();
  try {
    status('Opening object model…');
    const model=await getModel(signal);
    signal.throwIfAborted();
    const start=performance.now();
    let layersStarted;
    const raw=await infer(navigator.gpu,model,frames,(n,label)=>{
      if(n===1) layersStarted=performance.now();
      const seconds=n>2 && n<=24 ? Math.round((performance.now()-layersStarted)*(25-n)/(n-1)/1000) : 0;
      $('progress').value=n;status(label+(seconds>0?' · ~'+seconds+' s left':''));
    },signal);
    signal.throwIfAborted();
    const result=pack(raw);
    present(result,(performance.now()-start)/1000);status('');
  } catch(e) {
    if(e.message.includes('verification failed') && !local) await window.caches?.delete(cacheName).catch(()=>{});
    status(signal.aborted?'Reconstruction cancelled. Your views are ready to retry.':e.message,!signal.aborted);
  } finally { controller=null;controls(); }
}
$('again').onclick=clearResult;
$('run').onclick=reconstruct;
$('cancel').onclick=()=>controller?.abort();
$('photos').onchange=e=>{const files=[...e.target.files];e.target.value='';if(files.length)select(files);};
$('sample').onclick=()=>select();
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over');};
$('drop').ondragleave=()=>$('drop').classList.remove('over');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');select([...e.dataTransfer.files]);};
check();
