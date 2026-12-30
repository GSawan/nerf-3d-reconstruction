// Surface nets. Place one vertex at the average of all zero crossings of a
// mixed cell and connect the four cells around each sign-changing grid edge.
export function extract(field,n) {
  const stride=[1,n,n*n], corners=[0,1,n,n+1,n*n,n*n+1,n*n+n,n*n+n+1]
  const ids=new Int32Array(field.length).fill(-1),vertices=[],faces=[]
  const edges=[]
  for(let c=0;c<8;c++)for(let d=1;d<=4;d*=2)if(!(c&d))edges.push([c,c+d])
  for(let z=0;z<n-1;z++)for(let y=0;y<n-1;y++)for(let x=0;x<n-1;x++){
    const p=x+n*(y+n*z)
    let code=0
    for(let j=0;j<8;j++) if(field[p+corners[j]]>0) code|=1<<j
    if(code===0||code===255)continue
    let vx=0,vy=0,vz=0,count=0
    for(const [a,b] of edges){
      if(((code>>a)^(code>>b))&1){
        const f=field[p+corners[a]],t=f/(f-field[p+corners[b]])
        vx+=(a&1)+(b-a===1?t:0)
        vy+=((a>>1)&1)+(b-a===2?t:0)
        vz+=(a>>2)+(b-a===4?t:0)
        count++
      }
    }
    const id=vertices.length/3
    if(id>450000) throw Error('Too many surface fragments. Try a simpler background or transparent PNG images.')
    ids[p]=id
    vertices.push(2*(x+vx/count)/(n-1)-1,2*(y+vy/count)/(n-1)-1,2*(z+vz/count)/(n-1)-1)
    for(let axis=0;axis<3;axis++){
      if(!(((code>>(1<<axis))^code)&1))continue
      const u=stride[(axis+1)%3],v=stride[(axis+2)%3]
      const a=ids[p-u],b=ids[p-u-v],c=ids[p-v]
      if(a<0||b<0||c<0)throw Error('Broken mesh boundary')
      if(code&1) faces.push(id,a,b,id,b,c)
      else faces.push(id,c,b,id,b,a)
    }
  }
  if(vertices.length<300) throw Error('The outlines do not line up. Check the photo order, background and camera settings.')
  const points=Float32Array.from(vertices),indices=Uint32Array.from(faces)
  const normals=new Float32Array(points.length)
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i]*3,b=indices[i+1]*3,c=indices[i+2]*3
    const x=points[b]-points[a],y=points[b+1]-points[a+1],z=points[b+2]-points[a+2]
    const u=points[c]-points[a],v=points[c+1]-points[a+1],w=points[c+2]-points[a+2]
    for(const j of [a,b,c]){
      normals[j]+=y*w-z*v;normals[j+1]+=z*u-x*w;normals[j+2]+=x*v-y*u
    }
  }
  for(let i=0;i<normals.length;i+=3){
    const len=Math.hypot(normals[i],normals[i+1],normals[i+2])||1
    for(let a=i;a<i+3;a++)normals[a]/=len
  }
  return {points,indices,normals}
}

// Z-buffer used for both visibility and evaluation. Do not blend colors
// from a foreground occluder onto surfaces behind it.
export function render(mesh,photo,withColor=false) {
  const {points,indices,colors}=mesh,{camera:m,size:s}=photo
  const depth=new Float32Array(s*s).fill(Infinity),screen=new Float32Array(points.length)
  const rgb=withColor?new Uint8ClampedArray(s*s*3).fill(255):null
  for(let i=0;i<points.length;i+=3){
    const x=points[i],y=points[i+1],z=points[i+2]
    const d=m[8]*x+m[9]*y+m[10]*z+m[11]
    screen[i]=(m[0]*x+m[1]*y+m[2]*z+m[3])/d+s*.5-.5
    screen[i+1]=(m[4]*x+m[5]*y+m[6]*z+m[7])/d+s*.5-.5
    screen[i+2]=d
  }
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i]*3,b=indices[i+1]*3,c=indices[i+2]*3
    const ax=screen[a],ay=screen[a+1],bx=screen[b],by=screen[b+1],cx=screen[c],cy=screen[c+1]
    if(Math.min(screen[a+2],screen[b+2],screen[c+2])<=0)continue
    const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
    if(Math.abs(det)<1e-9)continue
    const l=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),r=Math.min(s-1,Math.max(ax,bx,cx))
    const t=Math.max(0,Math.ceil(Math.min(ay,by,cy))),end=Math.min(s-1,Math.max(ay,by,cy))
    for(let y=t;y<=end;y++)for(let x=l;x<=r;x++){
      const u=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det,v=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det,w=1-u-v
      if(u<0||v<0||w<0) continue
      const d=u*screen[a+2]+v*screen[b+2]+w*screen[c+2],p=y*s+x
      if(d>=depth[p])continue
      depth[p]=d
      if(rgb)for(let j=0;j<3;j++)rgb[3*p+j]=u*colors[a+j]+v*colors[b+j]+w*colors[c+j]
    }
  }
  return {depth,screen,rgb}
}

export function paint(mesh,photos,grid,progress=()=>{}){
  const {points,normals,indices}=mesh
  const sums=new Float32Array(points.length),weights=new Float32Array(points.length/3)
  let fit=0
  for(const [view,p] of photos.entries()){
    const {depth,screen}=render(mesh,p)
    const {camera:m,size:s,rgba,mask}=p
    const left=(s-p.width)>>1,top=(s-p.height)>>1
    let intersection=0,union=p.count
    for(let j=0;j<depth.length;j++)if(depth[j]<Infinity){
      // Letterbox pixels carry no ground truth.
      if(j%s<left||j%s>=left+p.width||j<top*s||j>=(top+p.height)*s)continue
      if(mask[j])intersection++;else union++
    }
    fit+=intersection/union
    for(let i=0;i<points.length;i+=3){
      const x=Math.round(screen[i]),y=Math.round(screen[i+1]),j=y*s+x
      if(x<0||y<0||x>=s||y>=s||!mask[j]||screen[i+2]<=0||screen[i+2]>depth[j]+3/grid)continue
      const dx=m[12]-points[i]*m[15],dy=m[13]-points[i+1]*m[15],dz=m[14]-points[i+2]*m[15]
      const dot=(normals[i]*dx+normals[i+1]*dy+normals[i+2]*dz)/Math.hypot(dx,dy,dz)
      if(dot<=0)continue
      const w=dot**5
      weights[i/3]+=w
      for(let k=0;k<3;k++)sums[i+k]+=w*rgba[j*4+k]
    }
    progress((view+1)/photos.length)
  }
  const colors=new Uint8Array(points.length)
  let seen=0
  for(let i=0;i<weights.length;i++)if(weights[i]>0){
    seen++
    for(let k=0;k<3;k++)colors[3*i+k]=Math.round(sums[3*i+k]/weights[i])
  }
  // Spread neighboring colors only into unsampled vertices. Keep the original
  // coverage measurement so unseen surfaces aren't reported as observed.
  for(let step=0;step<12;step++){
    let changed=false
    for(let j=0;j<indices.length;j++){
      const a=indices[j],b=indices[j%3===2?j-2:j+1]
      if(weights[a]||!weights[b]||weights[b]===-step-1)continue
      for(let k=0;k<3;k++)colors[3*a+k]=colors[3*b+k]
      weights[a]=-step-1;changed=true
    }
    if(!changed)break
  }
  for(let i=0;i<weights.length;i++)if(!weights[i])colors.fill(184,i*3,i*3+3)
  mesh.colors=colors
  return {fit:fit/photos.length,coverage:seen/weights.length}
}

export function ply({points,colors,normals,indices}){
  const head=new TextEncoder().encode(['ply','format binary_little_endian 1.0','element vertex '+points.length/3,
    ...['x','y','z','nx','ny','nz'].map(k=>'property float '+k),
    ...['red','green','blue'].map(k=>'property uchar '+k),'element face '+indices.length/3,
    'property list uchar int vertex_indices','end_header',''].join('\n'))
  const bytes=new Uint8Array(head.length+points.length/3*27+indices.length/3*13),d=new DataView(bytes.buffer)
  bytes.set(head)
  let pos=head.length
  for(let i=0;i<points.length;i+=3){
    for(const arr of [points,normals])for(let j=i;j<i+3;j++){d.setFloat32(pos,arr[j],true);pos+=4}
    for(let j=i;j<i+3;j++)bytes[pos++]=colors[j]
  }
  for(let i=0;i<indices.length;i+=3){
    bytes[pos++]=3
    for(let j=i;j<i+3;j++){d.setInt32(pos,indices[j],true);pos+=4}
  }
  return bytes
}
