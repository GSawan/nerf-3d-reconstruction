import {median,distances} from './photos.mjs'
import {carveCPU} from './field.mjs'
import {extract,render} from './mesh.mjs'

// Constrained turntable calibration. The filenames determine the cyclic order.
// Optimise pose corrections against silhouettes predicted by the other views.
// The user supplies direction since silhouette-only orbits can be mirrored.
const rad=Math.PI/180
function camera(p,yaw,pitch,scale,dx,dy){
  const s=Math.sin(yaw),c=Math.cos(yaw),h=Math.sin(pitch),k=Math.cos(pitch)
  const back=[s*k,h,c*k],right=[c,0,-s],up=[-s*h,k,-c*h]
  const f=p.width/(2*Math.tan(p.angle/2)),d=f/scale
  const row=(axis,a,b)=>[...axis.map((x,j)=>a*x-b*back[j]),b*d]
  return new Float32Array([...row(right,f,dx),...row(up,-f,dy),...back.map(x=>-x),d,...back.map(x=>x*d),1])
}
function estimate(mesh,photo,pose,scale,step,refine){
  const {depth,screen}=render(mesh,photo),s=photo.size
  const samples=[]
  // Collect visible contour vertices in the current projection.
  for(let i=0;i<screen.length;i+=3){
    const x=Math.round(screen[i]),y=Math.round(screen[i+1]),j=x+y*s
    if(x<2||y<2||x>=s-2||y>=s-2)continue
    if(depth[j-2]===Infinity||depth[j+2]===Infinity||depth[j-2*s]===Infinity||depth[j+2*s]===Infinity)
      samples.push(i)
  }
  const sdf=distances(photo),points=mesh.points
  function cost(q){
    const m=camera(photo,q[0],q[1],scale,q[2],q[3])
    let score=0
    for(const i of samples){
      const x=points[i],y=points[i+1],z=points[i+2]
      const d=m[8]*x+m[9]*y+m[10]*z+m[11]
      const u=Math.floor((x*m[0]+y*m[1]+z*m[2]+m[3])/d+s*.5)
      const v=Math.floor((x*m[4]+y*m[5]+z*m[6]+m[7])/d+s*.5)
      const dist=(u>=0&&v>=0&&u<s&&v<s)?sdf[v*s+u]:s
      score+=Math.min(15,Math.abs(dist))
    }
    return score/Math.max(1,samples.length)+.8*((q[0]-pose[0])/step)**2+
      .2*((q[1]-pose[1])/(6*rad))**2+.002*(q[2]**2+q[3]**2)
  }
  let best=pose.slice(),loss=cost(best)
  if(refine&&samples.length>=20){
    for(const mult of [1,.5,.25]) for(const j of [2,3,0,1]){
      const base=best.slice()
      for(const sign of [-1,1]){
        const q=base.slice()
        q[j]+=sign*mult*[Math.min(.19*step,4*rad),3*rad,.012*s,.012*s][j]
        const score=cost(q)
        if(score<loss){loss=score;best=q}
      }
    }
  }
  return best
}

// Score reprojections on a coarse grid. This is a consistency check on the
// input masks, not an independent accuracy estimate.
function score(photos){
  try{
    const {field,grid}=carveCPU(photos,44,photos.length>=16?1:0)
    const mesh=extract(field,grid)
    let overlap=0
    for(const p of photos){
      const {depth}=render(mesh,p)
      let common=0,union=p.count
      for(let k=0;k<depth.length;k++)if(depth[k]<Infinity){
        if(p.mask[k])common++
        else union++
      }
      overlap+=common/union
    }
    return overlap/photos.length
  }catch{return 0}
}

export function estimateOrbit(photos,{reverse=false,elevation=10,fov=0,refine=true}={},progress=()=>{}){
  if(photos.length<8)throw Error('Use at least 8 evenly spaced views around a full circle.')
  if(!Number.isFinite(elevation)||Math.abs(elevation)>50||!Number.isFinite(fov)||(fov!==0&&(fov<15||fov>90)))
    throw Error('Check the camera elevation and horizontal field of view.')
  const step=2*Math.PI/photos.length
  const scale=.625*median(photos.map(p=>Math.max(p.x1-p.x0,p.y1-p.y0)))
  const poses=photos.map((_,i)=>[(reverse?-1:1)*i*step,elevation*rad,0,0])
  function apply(parameters,angle){
    photos.forEach((p,i)=>{
      p.angle=angle*rad
      const [a,b,dx,dy]=parameters[i]
      p.camera=camera(p,a,b,scale,dx,dy)
    })
  }
  // Limit coarse scoring to a uniformly spaced subset. Every view is used in
  // the full solve and the final reconstruction.
  const sample=photos.filter((_,i)=>Math.floor(i*20/photos.length)!==Math.floor((i-1)*20/photos.length))
  const candidates=fov?[fov]:[42,30,55,70,22]
  let best=-1,angle
  for(const [i,trial] of candidates.entries()){
    apply(poses,trial)
    const fit=score(sample)
    if(fit>best){best=fit;angle=trial}
    progress(.5*(i+1)/candidates.length)
  }
  apply(poses,angle)
  if(!refine)return {poses,fov:angle,refined:false}
  const fitted=poses.slice()
  // Separate odd/even groups so a camera cannot carve the hull it is fitted to.
  for(let group=0;group<2;group++){
    const other=photos.filter((_,i)=>i%2!==group)
    const {field,grid}=carveCPU(other,48,other.length>=18?1:0)
    let mesh
    try{mesh=extract(field,grid)}catch{continue}
    for(let i=group;i<photos.length;i+=2){
      fitted[i]=estimate(mesh,photos[i],poses[i],scale,step,true)
      progress(.5+(group+i/photos.length)*.25)
    }
  }
  apply(fitted,angle)
  const improved=score(sample)>best+.001
  if(!improved)apply(poses,angle)
  return {poses:improved?fitted:poses,fov:angle,refined:improved}
}
