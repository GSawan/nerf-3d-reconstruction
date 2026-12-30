// Neo3D's compact viewer expects 32-byte, little-endian records.
// The model predicts an 8x8 block of 23 channels per token. Pixel order within
// the output is immaterial here since no image-space indexing follows.
const sigmoid = z=>1/(1+Math.exp(-z));
const byte = x=>Math.max(0,Math.min(255,Math.round(x)));
export function pack(logits) {
  if (!logits.length || logits.length%23) throw Error('Incomplete neural output.');
  const buffer = new ArrayBuffer(logits.length/23*32);
  const f=new Float32Array(buffer), u=new Uint8Array(buffer);
  let count=0;
  const bounds=[[],[],[]];
  for(let j=0;j<logits.length;j+=23){
    const alpha=sigmoid(logits[j+15]);
    if (alpha<=0.005) continue;
    const w=logits[j+19], x=logits[j+20], y=logits[j+21], z=logits[j+22];
    const length=Math.hypot(w,x,y,z);
    if (!(length>1e-10) || !Number.isFinite(length+alpha)) throw Error('Invalid Gaussian orientation or opacity.');
    const offset=count*8, rgba=count*32+24;
    for(let c=0;c<3;c++){
      const position=logits[j+c]*(c===0?1:-1);
      const scale=0.0001+0.0199*sigmoid(logits[j+16+c]);
      const color=0.5+0.28209479177387814*logits[j+3+c];
      if(!Number.isFinite(position+scale+color)) throw Error('Invalid Gaussian parameters.');
      f[offset+c]=position;
      f[offset+c+3]=scale;
      u[rgba+c]=byte(color*255);
      // Ignore outliers only for camera fitting. The actual splats are preserved.
      if(alpha>.1 && count%4===0) bounds[c].push(position);
    }
    u[rgba+3]=byte(255*alpha);
    // Change OpenCV camera coordinates to Y up and -Z forward.
    const s=128/length;
    u[rgba+4]=byte(128-x*s);u[rgba+5]=byte(128+w*s);
    u[rgba+6]=byte(128-z*s);u[rgba+7]=byte(128+y*s);
    count++;
  }
  if (bounds[0].length<30) throw Error('Too little visible geometry. Use sharp, centered views of one object on white.');
  const spans=[],center=[];
  for(const points of bounds){
    points.sort((a,b)=>a-b);
    const low=points[Math.floor(.005*points.length)],high=points[Math.floor(.995*points.length)];
    spans.push(high-low);center.push((high+low)*.5);
  }
  const radius=Math.max(...spans)*.56;
  if(!(radius>0)) throw Error('Could not determine the 3D extent of this object.');
  const object={title:'Browser reconstruction',center,radius,front:[0,0,1],up:[0,1,0],elevation:0,minPitch:-1.48};
  return {info:{object,cameras:[],count},data:buffer.slice(0,count*32)};
}
