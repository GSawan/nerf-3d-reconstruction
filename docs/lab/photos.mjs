// All projections map the same Y-up cube onto square, letterboxed working images.
export const clamp = (x,lo,hi) => Math.max(lo,Math.min(hi,x))
export const median = xs => xs.slice().sort((a,b)=>a-b)[xs.length>>1]
const fail = msg => { throw new Error(msg) }
export const stem = s => s.split(/[\\/]/).pop().replace(/\.(png|jpe?g|webp)$/i,'').toLowerCase()

export function matchFrames(files, manifest) {
  const lookup = new Map()
  for(const file of files) {
    const key = stem(file.name)
    if(lookup.has(key)) fail('Use unique photo names from a single capture.')
    lookup.set(key,file)
  }
  if(!manifest) return files.slice().sort((a,b)=>a.name.localeCompare(b.name,'en',{numeric:true})).map(file=>({file}))
  if(!Array.isArray(manifest.frames)) fail('The calibration file needs a frames array.')
  const ordered = []
  for(const f of manifest.frames) {
    const key = stem(String(f.file_path))
    if(!lookup.has(key)) continue
    ordered.push({file:lookup.get(key),frame:f})
    lookup.delete(key)
  }
  if(lookup.size) fail('No camera data for '+lookup.values().next().value.name+'. Choose the matching transforms JSON.')
  return ordered
}

// Use supplied alpha when present. Otherwise estimate the plain background from
// the border, preserving enclosed gaps such as a handle or chair back.
export function photograph(rgba, size, name, width=size, height=size, threshold=0, calibrated=false) {
  const n=size*size, mask=new Uint8Array(n)
  const l=(size-width)>>1, t=(size-height)>>1
  const channels=[[],[],[]]
  let transparent=0
  for(let y=t;y<t+height;y++) for(let x=l;x<l+width;x++) {
    const p=(x+y*size)*4
    if(rgba[p+3]<30) transparent++
    if(x===l||y===t||x===l+width-1||y===t+height-1)
      for(let j=0;j<3;j++) channels[j].push(rgba[p+j])
  }
  const alpha=transparent>.01*width*height, bg=channels.map(median)
  const diff=p=>Math.hypot(rgba[p]-bg[0],rgba[p+1]-bg[1],rgba[p+2]-bg[2])
  const border=channels[0].map((_,i)=>Math.hypot(...channels.map((c,j)=>c[i]-bg[j]))).sort((a,b)=>a-b)
  const cutoff=threshold||clamp(12+border[Math.floor(.90*border.length)]*1.45,28,95)
  let count=0, x0=size, x1=0, y0=size, y1=0, edge=0
  for(let y=t;y<t+height;y++) for(let x=l;x<l+width;x++){
    const i=x+y*size
    if(alpha?rgba[4*i+3]<128:diff(4*i)<=cutoff) continue
    mask[i]=1; count++
    if(x===l||y===t||x===l+width-1||y===t+height-1) edge++
    x0=Math.min(x0,x); x1=Math.max(x1,x); y0=Math.min(y0,y); y1=Math.max(y1,y)
  }
  if(count<.004*width*height||count>(alpha&&calibrated ? .99 : .91)*width*height||(!(alpha&&calibrated)&&edge>.18*border.length))
    fail(name+' has no reliable outline. Use an isolated subject on a plain, contrasting background or a transparent PNG.')
  return {rgba,size,name,width,height,mask,alpha,count,x0,y0,x1,y1,extend:alpha&&calibrated&&edge>0}
}

// NeRF synthetic camera-to-world poses, OpenGL coordinates, square pixels.
export function calibrate(photos,frames,manifest,space) {
  const cameras=frames.map(({frame:f},i)=>{
    const m=f.transform_matrix
    if(!Array.isArray(m)||m.length!==4||!m.every(r=>Array.isArray(r)&&r.length===4&&r.every(Number.isFinite)))
      fail('Invalid camera matrix for '+photos[i].name)
    const axis=j=>[m[0][j],m[2][j],-m[1][j]]
    const right=axis(0), up=axis(1), back=axis(2), position=axis(3)
    if([right,up,back].some(a=>Math.abs(Math.hypot(...a)-1)>.01)||
      Math.abs(dot(right,up))+Math.abs(dot(right,back))+Math.abs(dot(up,back))>.02)
      fail('Camera transforms must have orthonormal axes.')
    const angle=f.camera_angle_x??manifest.camera_angle_x
    if(!Number.isFinite(angle)||angle<=.05||angle>=3.1) fail('Use camera_angle_x in radians with centred pinhole cameras.')
    return {right,up,back,position,focal:photos[i].width/(2*Math.tan(angle/2))}
  })
  // Find the point closest to the camera axes. Require several distinct directions.
  const A=Array.from({length:3},()=>[0,0,0,0])
  for(const {position,back} of cameras) for(let i=0;i<3;i++){
    for(let j=0;j<3;j++) A[i][j]+=Number(i===j)-back[i]*back[j]
    A[i][3]+=position[i]-back[i]*dot(position,back)
  }
  const center=space?.center??solve(A)
  if(!center) fail('Camera angles are too similar to recover a volume.')
  const radius=space?.radius??median(cameras.map(({position,back,focal},i)=>{
    const d=dot(position.map((x,j)=>x-center[j]),back)
    const a=photos[i]
    return d*Math.max(a.x1-a.x0,a.y1-a.y0)*.64/focal
  }))
  if(!Number.isFinite(radius)||radius<1e-7) fail('Camera positions must surround the same subject.')
  for(const [i,{right,up,back,position,focal}] of cameras.entries()){
    const p=position.map((x,j)=>(x-center[j])/radius)
    if(dot(p,back)<=0) fail('The selected cameras point away from the object.')
    const row=(axis,k)=>[...axis.map(x=>k*x),-dot(axis,p)*k]
    photos[i].camera=new Float32Array([...row(right,focal),...row(up,-focal),...row(back,-1),...p,1])
  }
  return {center,radius}
}
export const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
export function solve(rows) {
  const n=rows.length
  for(let i=0;i<n;i++){
    let k=i
    for(let j=i+1;j<n;j++) if(Math.abs(rows[j][i])>Math.abs(rows[k][i])) k=j
    if(Math.abs(rows[k][i])<1e-7) return null
    ;[rows[k],rows[i]]=[rows[i],rows[k]]
    const pivot=rows[i][i]
    for(let j=i;j<=n;j++) rows[i][j]/=pivot
    for(let h=0;h<n;h++) if(h!==i) {
      const factor=rows[h][i]
      for(let j=i;j<=n;j++) rows[h][j]-=factor*rows[i][j]
    }
  }
  return rows.map(r=>r[n])
}

// Signed chamfer distance, in working pixels, for sub-voxel surface interpolation.
export function distances({mask,size:s}) {
  const d=new Float32Array(mask.length).fill(s)
  for(let i=0;i<d.length;i++) {
    if(i%s===0||i%s===s-1||i<s||i>=d.length-s||mask[i]!==mask[i-1]||mask[i]!==mask[i+1]||
       mask[i]!==mask[i-s]||mask[i]!==mask[i+s]) d[i]=.5
    else d[i]=Math.min(d[i-1]+1,d[i-s]+1,d[i-s-1]+1.414,d[i-s+1]+1.414)
  }
  for(let i=d.length-s-2;i>=s+1;i--) if(d[i]>.5)
    d[i]=Math.min(d[i],d[i+1]+1,d[i+s]+1,d[i+s+1]+1.414,d[i+s-1]+1.414)
  for(let i=0;i<d.length;i++) if(!mask[i]) d[i]=-d[i]
  return d
}
