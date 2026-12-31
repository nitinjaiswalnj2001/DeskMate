"""Local-only frozen Qwen vision encoder + native decoder with continuous visual prefixes."""
import sys,os,time,json,subprocess,psutil,hashlib
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tokenizers import Tokenizer
torch.set_num_threads(3)
torch.manual_seed(130011)
MODEL_DIR=Path(os.environ.get('DESKMATE_MODEL_DIR','model')).resolve()
device='cuda'
H,W,D=9,16,2560
torch.cuda.set_per_process_memory_fraction(0.78,0)
start=time.time()
def fence():torch.cuda.synchronize()
def guard(stage):
    free=psutil.virtual_memory().available
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],timeout=7)
    t,u,f=map(int,gpu.decode().splitlines()[0].split(','))
    info=dict(stage=stage,temp=t,used_MiB=u,free_MiB=f,available=free,rss=psutil.Process().memory_info().rss,
              allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),time=time.time())
    with open('hardware.jsonl','a') as out:print(json.dumps(info),file=out)
    if t>=82 or f<1000 or free<1100*1024**2:raise RuntimeError(info)
    if time.time()-start>2100:raise TimeoutError
    return info
def tensor_bytes(cache):
    parts={};seen=set()
    def visit(name,obj):
        if torch.is_tensor(obj):
            buf=obj.untyped_storage()
            if buf.data_ptr() not in seen:
                seen.add(buf.data_ptr())
                parts[name]=parts.get(name,0)+buf.nbytes()
        elif isinstance(obj,(tuple,list,dict)):
            for entry in (obj.values() if isinstance(obj,dict) else obj):visit(name,entry)
    for row in cache.layers:
        for name,v in vars(row).items():visit(name,v)
    for k,v in vars(cache).items():
        if k!='layers':visit(k,v)
    return parts
class Base:
    def __init__(self):
        guard('preload')
        from packed import load
        self.model=load()
        self.lm=self.model.model.language_model
        self.tok=Tokenizer.from_file(str(MODEL_DIR/'tokenizer.json'))
        self.choices=torch.tensor([self.ids(c)[0] for c in 'ABCD'],device=device)
        assert all(len(self.ids(c))==1 for c in 'ABCD')
        self.head=self.lm.embed_tokens(self.choices).detach()
        self.bos=self.embed('<|im_start|>user\n')
        self.start=self.embed('<|vision_start|>');self.end=self.embed('<|vision_end|>')
        self.stats=dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in self.model.parameters()),trainable=sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        print(self.stats,guard('loaded'),flush=True)
    def ids(self,text):return self.tok.encode(text,add_special_tokens=False).ids
    def embed(self,text):
        return self.lm.embed_tokens(torch.tensor(self.ids(text),device=device))
    @torch.no_grad()
    def vision(self,img):
        # Match Qwen2VL patchification at fixed resolution, single frame repeated in time.
        a=np.array(img.convert('RGB').resize((W*32,H*32),Image.Resampling.BICUBIC),dtype=np.float32)/127.5-1
        a=a.reshape(H,2,16,W,2,16,3).transpose(0,3,1,4,6,2,5)
        a=np.repeat(a.reshape(-1,3,1,16,16),2,axis=2).reshape(-1,1536)
        pix=torch.as_tensor(a,device=device,dtype=torch.bfloat16)
        grid=torch.tensor([[1,H*2,W*2]],device=device)
        v=self.model.get_image_features(pixel_values=pix,image_grid_thw=grid).pooler_output[0]
        assert v.shape==(H*W,D) and torch.isfinite(v).all()
        return v.detach()
    def forward(self,images,q=None,cache=None,offset=0,init=True,save=False,hidden=False):
        # Four position rows: text for masks plus temporal, height, width for mRoPE.
        chunks=[];pos=[];n=cache.get_seq_length() if cache is not None else 0
        def text(x):
            nonlocal offset
            chunks.append(x)
            pos.append(torch.arange(offset,offset+len(x),device=device).expand(3,-1));offset+=len(x)
        if init:text(self.bos)
        for v in images:
            text(self.start)
            chunks.append(v.to(torch.bfloat16))
            p=torch.arange(H*W,device=device)
            pos.append(torch.stack([p*0,p//W,p%W])+offset)
            offset+=max(H,W)
            text(self.end)
        if q is not None:text(self.embed(q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'))
        x=torch.cat(chunks).unsqueeze(0)
        p=torch.cat([torch.arange(n,n+x.shape[1],device=device)[None,:],torch.cat(pos,1)])[:,None,:]
        if x.requires_grad:
            from torch.utils.checkpoint import checkpoint
            assert not save and cache is None
            # Recompute transformer blocks on the backward pass with no mutable cache.
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            self.lm.train()
        else:
            self.lm.eval()
        y=self.lm(inputs_embeds=x,position_ids=p,past_key_values=cache,use_cache=save)
        if hidden:return y.last_hidden_state[0,-1],y.past_key_values,offset,x.shape[1]
        logits=F.linear(y.last_hidden_state[0,-1],self.head).float()
        if not save:assert y.past_key_values is None
        return logits,y.past_key_values,offset,x.shape[1]
