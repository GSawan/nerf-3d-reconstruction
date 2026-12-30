// FreeSplatter-O. Activations stay in f32. FP16 matrices are unpacked on load,
// so the shader-f16 extension is optional. All dimensions are multiples of 32.
export function projection(inputs, outputs, mode) {
  const patch = mode === 'patch';
  const residual = mode === 'residual';
  const code = `
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read> weights: array<${patch?'vec4f':'vec2u'}>;
@group(0) @binding(2) var<storage,read_write> y: array<vec4f>;
${patch || mode==='head'?'@group(0) @binding(3) var<storage,read> bias: array<vec4f>;':''}
${patch?'@group(0) @binding(4) var<storage,read> views: array<vec4f>;':''}
var<workgroup> a: array<vec4f,128>;
var<workgroup> b: array<vec4f,128>;
const K = ${inputs/4}u;
const N = ${outputs/4}u;
fn activate(v:vec4f) -> vec4f {
  // GELU with a polynomial approximation to erf.
  let z = abs(v) * 0.70710678118655;
  let t = 1.0 / (1.0 + z * 0.3275911);
  let p = (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;
  return v * 0.5 * (1.0 + sign(v) * (1.0 - p * exp(-z*z)));
}
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) lid:vec3u,
        @builtin(local_invocation_index) thread:u32){
  let row = g.y * 32u;
  let col = g.x * 32u;
  var sum: array<vec4f,4>;
  for(var k=0u; k<K; k+=4u){
    for(var i=thread; i<128u; i+=64u){
      let m=i/4u; let off=k+i%4u;
      a[i]=x[(row+m)*K+off];
      let w=weights[(col+m)*K+off];
      b[i]=${patch?'w':'vec4f(unpack2x16float(w.x),unpack2x16float(w.y))'};
    }
    workgroupBarrier();
    for(var j=0u; j<4u; j++){
      let s=lid.x*16u+j;
      let w0=b[s];let w1=b[s+4u];let w2=b[s+8u];let w3=b[s+12u];
      for(var r=0u;r<4u;r++){
        let v=a[(lid.y*4u+r)*4u+j];
        sum[r]+=vec4f(dot(v,w0),dot(v,w1),dot(v,w2),dot(v,w3));
      }
    }
    workgroupBarrier();
  }
  for(var r=0u;r<4u;r++){
    let i=row+lid.y*4u+r; let j=col/4u+lid.x; let idx=i*N+j;
    var value=sum[r];
    ${patch?'value += bias[(i%4096u)*N+j] + views[select(0u,N,i>=4096u)+j];':''}
    ${mode==='head'?'value += bias[j];':''}
    ${mode==='gelu'?'value=activate(value);':''}
    ${residual?'value+=y[idx];':''}
    y[idx]=value;
  }
}`;
  return code;
}

export const normalize = `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
var<workgroup> partial:array<f32,256>;
fn reduce(i:u32,v:vec4f)->f32{
  partial[i]=dot(v,vec4f(1.0)); workgroupBarrier();
  for(var n=128u;n>0u;n/=2u){
    if(i<n){partial[i]+=partial[i+n];}
    workgroupBarrier();
  }
  return partial[0]/1024.0;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) i:u32){
   let j=g.x*256u+i;
   let x0=x[j]; let v=x0-reduce(i,x0);
   workgroupBarrier();
   let variance=reduce(i,v*v);
   y[j]=v*inverseSqrt(variance+0.00001)*w[i];
}`;

// Exact global attention with online softmax. A workgroup owns 64 queries
// in one head and reuses each 32-key tile. No sequence-squared GPU buffer.
// Generate the fixed 64-channel loops explicitly to avoid array spills.
export function attention(tokens) {
  const lanes = Array.from({length:16},(_,i)=>i);
  return `
@group(0) @binding(0) var<storage,read> Q:array<vec4f>;
@group(0) @binding(1) var<storage,read> K:array<vec4f>;
@group(0) @binding(2) var<storage,read> V:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> result:array<vec4f>;
var<workgroup> keys:array<vec4f,512>;
var<workgroup> values:array<vec4f,512>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) i:u32){
  let row=(64u*g.x+i)*256u+g.y*16u;
  ${lanes.map(j=>'let q'+j+'=Q[row+'+j+'u]; var a'+j+'=vec4f(0.);').join('\n')}
  var high=-1e30; var denom=0.;
  for(var k=0u;k<${tokens}u;k+=32u){
    for(var j=i;j<512u;j+=64u){
      let at=(k+j/16u)*256u+g.y*16u+j%16u;
      keys[j]=K[at]; values[j]=V[at];
    }
    workgroupBarrier();
    var localBest=-1e30; var localDenom=0.;
    ${lanes.map(j=>'var b'+j+'=vec4f(0.);').join('\n')}
    for(var off=0u;off<512u;off+=16u){
      let score=(${lanes.map(j=>'dot(q'+j+',keys[off+'+j+'u])').join('+')})*0.125;
      let top=max(localBest,score);
      let fade=exp(localBest-top); let prob=exp(score-top);
      localDenom=localDenom*fade+prob;
      ${lanes.map(j=>'b'+j+'=b'+j+'*fade+prob*values[off+'+j+'u];').join('\n')}
      localBest=top;
    }
    let upper=max(high,localBest);
    let old=exp(high-upper); let ratio=exp(localBest-upper);
    denom=denom*old+localDenom*ratio;
    ${lanes.map(j=>'a'+j+'=a'+j+'*old+b'+j+'*ratio;').join('\n')}
    high=upper;
    workgroupBarrier();
  }
  ${lanes.map(j=>'result[row+'+j+'u]=a'+j+'/denom;').join('\n')}
}`;
}
