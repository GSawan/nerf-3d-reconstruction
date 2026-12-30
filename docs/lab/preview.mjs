import * as T from '../viewer/three.module.js'
import {render} from './mesh.mjs'

// The same geometry is sent to the viewport and the binary PLY exporter.
export function preview(container,mesh,onWarning){
  const canvas=document.createElement('canvas')
  canvas.setAttribute('aria-label','Reconstructed mesh. Drag or use arrow keys to orbit. Scroll or pinch to zoom.')
  canvas.tabIndex=0
  container.append(canvas)
  const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.01,20)
  const geometry=new T.BufferGeometry()
  geometry.setAttribute('position',new T.BufferAttribute(mesh.points,3))
  geometry.setAttribute('normal',new T.BufferAttribute(mesh.normals,3))
  const color=new T.BufferAttribute(mesh.colors,3,true)
  const temp=new T.Color()
  const linear=new Float32Array(mesh.colors.length)
  for(let i=0;i<color.count;i++)temp.fromBufferAttribute(color,i).convertSRGBToLinear().toArray(linear,3*i)
  geometry.setAttribute('color',new T.BufferAttribute(linear,3))
  geometry.setIndex(new T.BufferAttribute(mesh.indices,1))
  geometry.computeBoundingBox()
  const center=geometry.boundingBox.getCenter(new T.Vector3())
  const size=geometry.boundingBox.getSize(new T.Vector3())
  const normal=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide})
  const clay=new T.MeshStandardMaterial({color:0xffedd2,roughness:.85,side:T.DoubleSide})
  const object=new T.Mesh(geometry,normal),light=new T.DirectionalLight(0xfff8ec,2.4)
  light.position.set(2,4,3)
  scene.add(object,new T.HemisphereLight(0xffffff,0xac9374,1.25),light)
  let renderer,ctx
  const gl=canvas.getContext('webgl2',{alpha:true,antialias:true})
  if(gl){
    renderer=new T.WebGLRenderer({canvas,context:gl,alpha:true,antialias:true})
    renderer.setPixelRatio(Math.min(devicePixelRatio||1,2))
  }else{
    ctx=canvas.getContext('2d')
    onWarning('Software preview active. Full resolution is available in the PLY.')
  }
  let yaw=.46,pitch=.19,zoom=1,spinning=false,frame,last=0,closed=false
  function draw(){
    const w=container.clientWidth,h=container.clientHeight
    if(!(w*h)||closed)return
    const ratio=w/h
    const half=.61*Math.max(size.y,Math.hypot(size.x,size.z)/ratio)/zoom
    const back=new T.Vector3(Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch))
    if(renderer){
      camera.position.copy(center).addScaledVector(back,4)
      camera.lookAt(center)
      camera.left=-half*ratio;camera.right=half*ratio;camera.top=half;camera.bottom=-half
      camera.updateProjectionMatrix()
      renderer.setSize(w,h,false)
      renderer.render(scene,camera)
    }else if(ctx){
      const s=480,right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),up=back.clone().cross(right)
      const f=s/(2*half*Math.max(ratio,1))
      const row=(axis,k)=>[...axis.toArray().map(x=>k*x),-axis.dot(center)*k]
      const m=[...row(right,f),...row(up,-f),...row(back,-1),...back.toArray(),0]
      // Perspective divide with a distant camera approximates orthographic projection.
      m[11]+=100
      for(let i=0;i<8;i++)m[i]*=100
      const {rgb,depth}=render(mesh,{camera:m,size:s},true)
      const image=ctx.createImageData(s,s)
      for(let j=0;j<s*s;j++)if(depth[j]<Infinity){
        for(let k=0;k<3;k++)image.data[j*4+k]=rgb[j*3+k]
        image.data[j*4+3]=255
      }
      canvas.width=ratio>1?s:Math.round(s*ratio)
      canvas.height=ratio>1?Math.round(s/ratio):s
      ctx.putImageData(image,(canvas.width-s)/2,(canvas.height-s)/2)
    }
  }
  const resize=new ResizeObserver(draw)
  resize.observe(container)
  const pointers=new Map()
  const distance=()=>{const [a,b]=pointers.values();return Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)}
  function move(dx,dy,factor=1){
    yaw-=dx*.009;pitch=T.MathUtils.clamp(pitch+dy*.009,-1.54,1.54)
    zoom=T.MathUtils.clamp(zoom*factor,.4,5);draw()
  }
  canvas.onpointerdown=e=>{pointers.set(e.pointerId,e);canvas.setPointerCapture(e.pointerId)}
  canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=e=>pointers.delete(e.pointerId)
  canvas.onpointermove=e=>{
    const old=pointers.get(e.pointerId)
    if(!old)return
    const before=pointers.size===2?distance():0
    pointers.set(e.pointerId,e)
    if(before)move(0,0,distance()/before)
    else move(e.clientX-old.clientX,e.clientY-old.clientY)
  }
  canvas.addEventListener('wheel',e=>{e.preventDefault();move(0,0,Math.exp(-e.deltaY*.001))},{passive:false})
  canvas.onkeydown=e=>{
    const v={ArrowUp:[0,10],ArrowDown:[0,-10],ArrowLeft:[10,0],ArrowRight:[-10,0],'+':[0,0,1.1],'-':[0,0,.9]}[e.key]
    if(v){e.preventDefault();move(...v)}
  }
  function tick(now){
    if(!spinning||closed)return
    yaw+=.00042*Math.min(80,now-last);last=now;draw()
    frame=requestAnimationFrame(tick)
  }
  draw()
  return {
    webgl:!!gl,
    spin(value){spinning=value;cancelAnimationFrame(frame);if(value)tick(performance.now())},
    clay(enabled){object.material=enabled?clay:normal;draw()},
    reset(){yaw=.46;pitch=.19;zoom=1;draw()},
    dispose(){closed=true;cancelAnimationFrame(frame);resize.disconnect();geometry.dispose()
      normal.dispose();clay.dispose();renderer?.dispose();canvas.remove()}
  }
}
