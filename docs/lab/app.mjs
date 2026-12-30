import {preview} from './preview.mjs'
import {ply} from './mesh.mjs'
import {matchFrames} from './photos.mjs'

const $=id=>document.getElementById(id)
const pressed=(id,value)=>$(id).setAttribute('aria-pressed',String(value))
const toggle=id=>{const on=$(id).getAttribute('aria-pressed')!=='true';pressed(id,on);return on}
const sampleAngles=[0,2,5,9,13,18,25,30]
let sample=true,files=[],manifest=null,worker,viewer,urls=[],selectionId=0
let availability='Checking graphics support…'
async function check(){
  try{
    const a=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
    availability=a?'WebGPU available on this device.':'CPU preview · 96³ grid. WebGPU unavailable.'
  }catch{availability='WebGPU unavailable. CPU preview · 96³ grid.'}
  $('capability').textContent=availability
}
check()
function message(error=''){
  $('error').hidden=!error
  $('error').textContent=error
}
function rail(){
  urls.forEach(url=>URL.revokeObjectURL(url));urls=[]
  $('angles').replaceChildren()
  const count=sample?8:Math.min(files.length,8)
  $('photo').hidden=count===0
  $('angles').hidden=count===0
  $('stageName').textContent=sample?'Pocket radio':count?files.length+' photos':'Choose your photos'
  $('stageLabel').textContent=sample?'Sample input':'Input views'
  if(!count){$('photo').removeAttribute('src');return}
  for(let i=0;i<count;i++){
    const idx=sample?sampleAngles[i]:Math.round(i*(files.length-1)/Math.max(1,count-1))
    const url=sample?'./radio/view-'+String(idx).padStart(2,'0')+'.webp':URL.createObjectURL(files[idx])
    if(!sample)urls.push(url)
    const button=document.createElement('button'),thumb=document.createElement('img')
    thumb.alt='Preview view '+(idx+1);thumb.src=url;button.append(thumb)
    $('angles').append(button)
    button.onclick=()=>{
      for(const b of $('angles').children)b.setAttribute('aria-pressed',String(b===button))
      $('photo').alt=sample?'Pocket radio, angle '+(idx+1):files[idx].name
      $('photo').src=url
    }
    button.setAttribute('aria-pressed','false')
  }
  $('angles').children[sample?1:0].click()
}
function busy(active){
  for(const id of ['demo','own','pick','quality','elevation','fov','reverse'])$(id).disabled=active
  $('build').hidden=active
  $('cancel').hidden=$('loading').hidden=!active
  $('angles').hidden=active
  if(!active)$('build').disabled=!sample&&files.length<8
}
function settings(demo){
  selectionId++
  viewer?.dispose();viewer=null
  $('display').querySelector('canvas')?.remove()
  sample=demo
  pressed('demo',sample);pressed('own',!sample)
  pressed('spin',false);pressed('style',false)
  $('sampleText').hidden=!sample;$('upload').hidden=sample
  $('settings').hidden=false
  for(const id of ['actions','fullscreen','results'])$(id).hidden=true
  $('save').onclick=$('report').onclick=null
  $('results').querySelector('details').open=false
  message();busy(false);rail()
}
async function select(list){
  if(worker)return
  const id=++selectionId
  files=[];manifest=null
  $('build').disabled=true
  $('selection').textContent='Checking selection…'
  message()
  try{
    const json=list.filter(f=>/\.json$/i.test(f.name))
    const images=list.filter(f=>/\.(jpe?g|png|webp)$/i.test(f.name))
    if(images.length+json.length!==list.length)throw Error('Use JPG, PNG or WebP images and an optional JSON file.')
    if(images.length<8||images.length>160)throw Error('Choose 8–160 images in one selection.')
    if(json.length>1||json[0]?.size>5*1024*1024)throw Error('Include one transforms JSON under 5 MB.')
    const config=json.length?JSON.parse(await json[0].text()):null
    if(json.length&&(!config||!Array.isArray(config.frames)))throw Error('Use a calibration file containing a frames array.')
    if(id!==selectionId)return
    files=matchFrames(images,config).map(entry=>entry.file)
    manifest=config
    $('selection').textContent=files.length+' photos · '+(manifest?'Camera file included':'Ordered by filename · one full turn')
    $('turntable').hidden=!!manifest
    $('build').disabled=false
  }catch(e){
    if(id!==selectionId)return
    $('selection').textContent='Select the images and optional camera file together.'
    message(e.message)
  }
  rail()
}
function download(name,bytes,type){
  const link=document.createElement('a')
  link.download=name;link.href=URL.createObjectURL(new Blob([bytes],{type}))
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),30000)
}
function result(mesh,m){
  busy(false)
  $('angles').hidden=$('photo').hidden=$('settings').hidden=true
  $('results').hidden=false
  $('stageLabel').textContent='Reconstruction · '+m.engine
  $('stageName').textContent=sample?'Pocket radio':'My object'
  const percent=x=>(100*x).toFixed(1)+'%'
  const seconds=x=>(x/1000).toFixed(2)+' s'
  $('resultInfo').textContent=(mesh.indices.length/3).toLocaleString()+' triangles · '+seconds(m.totalMs)+' · '+m.engine
  $('qualityNote').textContent=[m.isFallbackAdapter?'The browser provided a software GPU adapter.':'',m.warning?'WebGPU could not finish. Showing a CPU preview.':'',
    m.fit<.80?'Weak outline match. Inspect for missing parts.':'',
    m.coverage<.65?'Some surfaces have little color coverage.':''].filter(Boolean).join(' ')
  const items={'Input views':m.count,'Camera source':m.calibrated?'Calibration file':'Estimated orbit',
    'Grid':m.grid+'³','Alpha masks':m.alpha,'Outline overlap':percent(m.fit),
    'Directly colored vertices':percent(m.coverage),'Alignment':seconds(m.alignmentMs),
    'Shape reconstruction':seconds(m.carveMs),'Surface and color':seconds(m.surfaceMs)}
  if(m.poses)items['Horizontal field of view']=m.poses.fov+'°'
  $('metrics').replaceChildren()
  for(const [key,value] of Object.entries(items)){
    const dt=document.createElement('dt'),dd=document.createElement('dd')
    dt.textContent=key;dd.textContent=value;$('metrics').append(dt,dd)
  }
  const filename=sample?'neo3d-radio':'neo3d-object'
  $('save').onclick=()=>download(filename+'.ply',ply(mesh),'application/octet-stream')
  $('report').onclick=()=>download(filename+'.json',JSON.stringify({...m,triangles:mesh.indices.length/3,vertices:mesh.points.length/3},null,2),'application/json')
  $('status').textContent='Reconstruction ready for download.'
  try{
    viewer=preview($('display'),mesh,message)
    $('fullscreen').hidden=!document.fullscreenEnabled
    $('actions').hidden=false;$('style').hidden=!viewer.webgl
  }catch(e){message('Preview unavailable. You can still download the mesh. '+e.message)}
}
function stop(error){
  worker?.terminate();worker=null;busy(false);message(error)
}
function run(){
  if(worker)return
  busy(true);message()
  $('operation').textContent='Starting reconstruction…'
  $('loading').querySelector('progress').value=0
  try{
    const w=new Worker(new URL('./worker.mjs',import.meta.url),{type:'module'})
    worker=w
    w.onerror=e=>{if(worker===w)stop(e.message||'Cannot start the worker. Open the studio over HTTPS or localhost.')}
    w.onmessage=({data})=>{
      if(worker!==w)return
      if(data.error)return stop(data.error)
      if(data.mesh){stop();result(data.mesh,data.metrics);return}
      $('operation').textContent=data.label
      $('loading').querySelector('progress').value=data.percent
    }
    w.postMessage({sample,files:sample?[]:files,manifest:sample?null:manifest,options:{
      detail:$('quality').value==='fine',fov:Number($('fov').value),elevation:Number($('elevation').value),reverse:$('reverse').checked
    }})
  }catch(e){stop(e.message)}
}
$('demo').onclick=()=>settings(true)
$('own').onclick=()=>settings(false)
$('again').onclick=()=>settings(sample)
$('guideOpen').onclick=()=>$('guide').showModal()
$('build').onclick=run
$('cancel').onclick=()=>{stop();$('status').textContent='Canceled'}
$('pick').onclick=()=>$('files').click()
$('files').onchange=e=>{select([...e.target.files]);e.target.value=''}
$('pick').ondragover=e=>{e.preventDefault();$('pick').classList.add('over')}
$('pick').ondragleave=()=>$('pick').classList.remove('over')
$('pick').ondrop=e=>{e.preventDefault();$('pick').classList.remove('over');select([...e.dataTransfer.files])}
$('spin').onclick=()=>viewer.spin(toggle('spin'))
$('style').onclick=()=>viewer.clay(toggle('style'))
$('reset').onclick=()=>{viewer.spin(false);pressed('spin',false);viewer.reset()}
$('fullscreen').onclick=async()=>{
  try{
    if(document.fullscreenElement)await document.exitFullscreen()
    else await document.querySelector('.scene').requestFullscreen()
  }catch{message('Full screen is unavailable in this browser.')}
}
settings(true)
