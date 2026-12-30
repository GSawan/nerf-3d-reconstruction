"""Independent CUDA / PyTorch reference for the pinned FreeSplatter-O GGUF.

Pass the verified GGUF, patchified f32 inputs and WebGPU f32 logits. Compares
the entire network before conversion to splats. Does not measure visual fidelity.
"""
import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

CHECKSUM = '6764f1e0352e05ada6175b8549e77ce1281bbe03882ce1369df1b0e2134fe0f9'


def read_weights(path):
    with path.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b''):
            digest.update(block)
        if digest.hexdigest() != CHECKSUM:
            raise ValueError('This check only supports the pinned object model')
        f.seek(0)

        def integer(fmt):
            return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]

        def string():
            return f.read(integer('Q')).decode()

        f.seek(8)
        count = integer('Q')
        for _ in range(integer('Q')):
            string()
            kind = integer('I')
            string() if kind == 8 else integer({4: 'I', 6: 'f', 7: '?'}[kind])
        layout = {}
        for _ in range(count):
            name = string()
            dims = [integer('Q') for _ in range(integer('I'))][::-1]
            layout[name] = (dims, integer('I'), integer('Q'))
        base = (f.tell()+31)//32*32
    return {k: torch.from_numpy(np.memmap(path, dtype=[np.float32, np.float16][t],
            mode='c', offset=base+off, shape=tuple(shape))) for k, (shape, t, off) in layout.items()}


@torch.inference_mode()
def reference(path, patches):
    weights = read_weights(path)
    def w(key):
        return weights[key].to('cuda', torch.float32)
    x = F.linear(patches, w('patch_embed.weight').flatten(1))
    x += w('pos_embed')
    x[0] += w('view_embed.ref')
    x[1:] += w('view_embed.src')
    x = x.reshape(-1, 1024)
    for i in range(24):
        prefix = f'blk.{i}.'
        def layer(key):
            return w(prefix+key+'.weight')
        xn = F.layer_norm(x, (1024,), layer('attn_norm'))
        q, k, v = (F.linear(xn, layer('attn_'+p)).view(-1,16,64).transpose(0,1) for p in 'qkv')
        # Slice only queries. Each query attends to all keys in all views.
        a = torch.cat([torch.bmm(torch.softmax(torch.bmm(chunk,k.transpose(1,2))/8,-1),v)
                       for chunk in q.split(256,dim=1)],dim=1)
        x += F.linear(a.transpose(0,1).reshape(-1,1024),layer('attn_out'))
        xn = F.layer_norm(x, (1024,), layer('ffn_norm'))
        x += F.linear(F.gelu(F.linear(xn,layer('ffn_up'))),layer('ffn_down'))
    return F.linear(F.layer_norm(x,(1024,),w('output_norm.weight')),
                    w('unpatch.weight'), w('unpatch.bias')).cpu().numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model','inputs','logits'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    inp = torch.from_numpy(np.fromfile(args.inputs,dtype='<f4')).cuda().reshape(-1,4096,192)
    ref = reference(args.model,inp)
    result = np.fromfile(args.logits,dtype='<f4').reshape(ref.shape)
    delta = np.abs(ref-result)
    print('values',ref.size,'mean absolute error',delta.mean(),'max error',delta.max())
    ref, result = ref.reshape(-1,23), result.reshape(-1,23)
    # Sigmoid(logit) > .005 is the viewer's opacity cutoff.
    threshold = np.log(.005/.995)
    a, b = ref[:,15]>threshold, result[:,15]>threshold
    visible = a | b
    print('reference splats',a.sum(),'WebGPU splats',b.sum(),'cutoff disagreements',(a!=b).sum())
    if visible.any():
        distance = np.linalg.norm(ref[visible,:3]-result[visible,:3],axis=1)
        print('visible position error (p99, max)', np.percentile(distance,[99,100]))
    if not (delta.mean() < 0.0001 and delta.max() < 0.005):
        raise SystemExit('Reference mismatch')
