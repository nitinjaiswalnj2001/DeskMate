from base import *
import bitsandbytes as bnb
from transformers import Qwen3_5ForConditionalGeneration,Qwen3_5Config
def skeleton():
    cfg=Qwen3_5Config.from_pretrained('model',local_files_only=True)
    cfg._attn_implementation='sdpa'
    old=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device('meta'):m=Qwen3_5ForConditionalGeneration(cfg)
    finally:torch.set_default_dtype(old)
    return m.eval().requires_grad_(False)
if __name__=='__main__':
    print(guard('probe'),torch.__version__,bnb.__version__,flush=True)
    a=torch.randn(2560,2560,device='cuda',dtype=torch.bfloat16)
    q,state=bnb.functional.quantize_4bit(a,quant_type='nf4')
    z=bnb.functional.dequantize_4bit(q,state)
    print('probe',q.shape,z.shape,(z.float()-a.float()).square().mean().sqrt().item(),flush=True)
    m=skeleton()
    print('parameters',sum(p.numel() for p in m.parameters()))
    print([(n,b.shape,b.dtype) for n,b in m.named_buffers()])
    print([(n,type(x)) for n,x in m.named_modules() if 'rotary' in n])
    keys=set(json.loads(Path('model/model.safetensors.index.json').read_text())['weight_map'])
    print('missing/extra',set(dict(m.named_parameters()))-keys,[k for k in keys-set(dict(m.named_parameters())) if not k.startswith('mtp.')])
    print(m.model.language_model.config._attn_implementation,guard('end-probe'))

class FrozenLinear(nn.Module):
    """Frozen NF4 payload. Dequantize one layer at a time for GEMM."""
    def __init__(self,w):
        super().__init__()
        q,qs=bnb.functional.quantize_4bit(w,blocksize=64,quant_type='nf4',compress_statistics=False)
        self.register_buffer('payload',q)
        self.qs=qs
    def forward(self,x):
        return F.linear(x,bnb.functional.dequantize_4bit(self.payload,self.qs))
class FrozenEmbedding(nn.Module):
    """Read-only mmap tied embedding, stage only referenced rows on the GPU."""
    def __init__(self,w):
        super().__init__();self.weight=nn.Parameter(w,requires_grad=False)
    def forward(self,indices):
        return F.embedding(indices.cpu(),self.weight).to(device,dtype=torch.bfloat16)
def load():
    import struct,gc
    info=json.loads(Path('hf.json').read_text())
    m=skeleton()
    m.model.visual.rotary_pos_emb=type(m.model.visual.rotary_pos_emb)(m.config.vision_config).cuda()
    m.model.language_model.rotary_emb=type(m.model.language_model.rotary_emb)(m.config.text_config).cuda()
    expected=dict(m.named_parameters())
    needed=set(expected)
    stats=dict(parameters=sum(p.numel() for p in expected.values()),nf4=0,matrices=0,packed=0,metadata=0,dense=0,mmap=0)
    index=json.loads(Path('model/model.safetensors.index.json').read_text())['weight_map']
    for name in sorted(set(index.values())):
        fn=Path('model',name)
        with fn.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==info['files'][name][1]
        with fn.open('rb') as sf:
            n=struct.unpack('<Q',sf.read(8))[0];assert n<5000000
            headers=json.loads(sf.read(n));base=8+n
            for j,k in enumerate(key for key in headers if key!='__metadata__'):
                if k.startswith('mtp.'):continue
                assert k in needed
                needed.remove(k)
                if j%50==0:guard('load-'+str(len(needed)))
                path,attr=k.rsplit('.',1)
                parent=m.get_submodule(path)
                hdr=headers[k]
                begin,end=hdr['data_offsets']
                assert 0<=begin<end<=fn.stat().st_size-base
                dtype={'BF16':torch.bfloat16,'F32':torch.float32,'F16':torch.float16}[hdr['dtype']]
                if k=='model.language_model.embed_tokens.weight':
                    mapped=torch.from_file(str(fn),shared=False,size=fn.stat().st_size,dtype=torch.uint8)
                    w=mapped[base+begin:base+end].view(dtype).view(hdr['shape'])
                else:
                    assert end-begin<150*1024**2
                    sf.seek(base+begin)
                    buf=bytearray(end-begin)
                    assert sf.readinto(buf)==len(buf)
                    w=torch.frombuffer(buf,dtype=dtype).view(hdr['shape'])
                assert w.shape==expected[k].shape
                if k=='model.language_model.embed_tokens.weight':
                    m.model.language_model.embed_tokens=FrozenEmbedding(w)
                    m.lm_head.weight=m.model.language_model.embed_tokens.weight
                    stats['mmap']=w.numel()*w.element_size()
                elif isinstance(parent,nn.Linear) and k.startswith('model.language_model.layers.') and parent.bias is None and w.ndim==2 and min(w.shape)>=256:
                    mod=FrozenLinear(w.to(device,dtype=torch.bfloat16))
                    layer,field=path.rsplit('.',1)
                    setattr(m.get_submodule(layer),field,mod)
                    stats['nf4']+=w.numel();stats['matrices']+=1
                    stats['packed']+=mod.payload.numel()
                    stats['metadata']+=sum(v.numel()*v.element_size() for v in (mod.qs.absmax,mod.qs.code))
                else:
                    param=nn.Parameter(w.to(device,dtype=torch.bfloat16),requires_grad=False)
                    setattr(parent,attr,param)
                    stats['dense']+=param.numel()*2
                del w
        gc.collect();torch.cuda.empty_cache()
    assert not needed
    assert all(not p.is_meta for p in list(m.parameters())+list(m.buffers()))
    assert not any(p.requires_grad for p in m.parameters())
    stats['nf4_version']=bnb.__version__
    print(stats,flush=True)
    file=Path('footprint.json')
    if file.exists():assert json.loads(file.read_text())==stats
    else:file.write_text(json.dumps(stats,indent=2))
    return m.eval()
