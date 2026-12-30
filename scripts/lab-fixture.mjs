// Reproducible synthetic camera target. Only the raster views and calibration
// are served by the app. The reconstruction never receives the source mesh.
import * as T from '../docs/viewer/three.module.js'
import {mkdir,writeFile} from 'node:fs/promises'
import {createRequire} from 'node:module'
import {render} from '../docs/lab/mesh.mjs'
const sharp=createRequire(new URL('../frontend/package.json',import.meta.url))('sharp')
const out='docs/lab/radio'
await mkdir(out,{recursive:true})
const points=[],colors=[],indices=[]
const enamel=0xf86126, ink=0x213330,cream=0xffebb7, metal=0xd7dacb
function part(geo,x,y,z,c){
  const start=points.length/3
  const base=[c>>16,(c>>8)&255,c&255]
  const a=geo.attributes
  for(let i=0;i<a.position.count;i++){
    const n=new T.Vector3().fromBufferAttribute(a.normal,i)
    const light=.75+.21*n.y+.11*n.z-.09*n.x
    const shine=48*Math.pow(Math.max(0,.78*n.y+.6*n.z-.15*n.x),12)
    points.push(x+a.position.getX(i),y+a.position.getY(i),z+a.position.getZ(i))
    colors.push(...base.map(v=>Math.min(255,v*light+shine)))
  }
  for(const id of geo.index.array)indices.push(start+id)
}
function box(x,y,z,w,h,d,c,r=.01){
  const g=new T.BoxGeometry(w,h,d,22,16,10)
  const p=g.attributes.position,n=g.attributes.normal
  const limit=new T.Vector3(w/2-r,h/2-r,d/2-r)
  for(let i=0;i<p.count;i++){
    const v=new T.Vector3().fromBufferAttribute(p,i)
    const center=v.clone().clamp(limit.clone().negate(),limit)
    const normal=v.sub(center).normalize()
    center.addScaledVector(normal,r)
    n.setXYZ(i,...normal.toArray());p.setXYZ(i,...center.toArray())
  }
  part(g,x,y,z,c)
}
const disk=(x,y,z,r,h,c)=>part(new T.CylinderGeometry(r,r,h,64).rotateX(Math.PI/2),x,y,z,c)
const ring=(x,y,z,r,t,c)=>part(new T.TorusGeometry(r,t,12,72),x,y,z,c)
box(0,-.115,0,1.44,.92,.56,enamel,.12)
for(const x of [-.515,.515]){
  box(x,-.593,0,.18,.085,.34,ink,.035)
  box(x,.49,0,.062,.37,.086,metal,.025)
  box(x,.347,0,.14,.058,.16,ink,.021)
}
box(0,.683,0,1.096,.091,.103,ink,.039)
box(0,.683,0,.81,.118,.13,0x353e37,.05)
disk(-.256,-.115,.283,.356,.04,ink)
ring(-.256,-.115,.306,.352,.019,cream)
ring(-.256,-.115,.31,.315,.009,0x976437)
for(let j=-10;j<=10;j++){
  const h=2*Math.sqrt(.303**2-(j*.029)**2)
  box(-.256+j*.029,-.115,.31,.012,h,.013,0xbd895c,.005)
}
box(.375,.076,.285,.448,.20,.042,ink,.019)
box(.375,.076,.309,.393,.146,.014,cream,.006)
for(let j=-8;j<=8;j++)box(.375+j*.021,.100,.318,.005,j%4?.029:.063,.008,ink,.002)
box(.294,.076,.324,.012,.128,.008,enamel,.003)
for(const x of [.248,.503]){
  disk(x,-.23,.299,.101,.081,ink)
  ring(x,-.23,.342,.089,.009,metal)
  disk(x,-.23,.346,.079,.013,cream)
  box(x,-.184,.355,.012,.048,.007,ink,.002)
}
for(let j=-6;j<=6;j++)box(j*.069,-.11,-.281,.022,.40,.012,ink,.005)
box(0,-.405,-.28,.6,.099,.01,0xb94621,.004)
const distance=4,angle=.53,size=960,f=size/(2*Math.tan(angle/2))
const frames=[]
for(let i=0;i<36;i++){
  const yaw=(i%24)*Math.PI/(i<24?12:6),el=(i<24?10:48)*Math.PI/180
  const back=new T.Vector3(Math.sin(yaw)*Math.cos(el),Math.sin(el),Math.cos(yaw)*Math.cos(el))
  const right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),up=back.clone().cross(right)
  const eye=back.clone().multiplyScalar(distance)
  const row=(v,k)=>[...v.toArray().map(x=>x*k),-eye.dot(v)*k]
  const camera=[...row(right,f),...row(up,-f),...row(back,-1),...eye.toArray(),1]
  const {rgb,depth}=render({points,indices,colors},{size,camera},true)
  const rgba=Buffer.alloc(size*size*4)
  for(let j=0;j<depth.length;j++)if(isFinite(depth[j])){
    for(let k=0;k<3;k++)rgba[j*4+k]=rgb[j*3+k]
    rgba[j*4+3]=255
  }
  const file_path='view-'+String(i).padStart(2,'0')+'.webp'
  const matrix=[right,up,back,eye].map(({x,y,z})=>[x,-z,y])
  frames.push({file_path,transform_matrix:[...[0,1,2].map(j=>matrix.map(v=>v[j])),[0,0,0,1]]})
  await sharp(rgba,{raw:{width:size,height:size,channels:4}}).resize(384).webp({quality:94}).toFile(out+'/'+file_path)
}
await writeFile(out+'/transforms.json',JSON.stringify({camera_angle_x:angle,frames})+'\n')
