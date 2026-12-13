import torch
import triton
import triton.language as tl


@triton.jit
def _flash(qg,cos,sin,out,upstream,dqg,lse,saved,
           START:tl.constexpr,L:tl.constexpr,H:tl.constexpr,B:tl.constexpr,D:tl.constexpr,
           BACK:tl.constexpr,SAVE_RAW:tl.constexpr):
    h=tl.program_id(0)
    seq=tl.program_id(1)
    ti=tl.arange(0,B); d=tl.arange(0,D)
    rows=START+seq*L+ti
    ok=ti[:,None]<L
    vec=rows[:,None]*(4*H*D)+h*(4*D)+d[None,:]
    dest=rows[:,None]*(H*D)+h*D+d[None,:]
    coord=rows[:,None]*D+d[None,:]
    c=tl.load(cos+coord,ok,0).to(tl.float32)
    s=tl.load(sin+coord,ok,0).to(tl.float32)
    half=tl.broadcast_to(((d+D//2)%D)[None,:],(B,D))
    neg=tl.where(d<D//2,-1.,1.)
    rawq=tl.load(qg+vec,ok,0)
    rawk=tl.load(qg+vec+D,ok,0)
    v=tl.load(qg+vec+2*D,ok,0)
    g=tl.sigmoid(tl.load(qg+vec+3*D,ok,0).to(tl.float32)).to(v.dtype)
    q=(rawq.to(tl.float32)*c+tl.gather(rawq,half,1).to(tl.float32)*s*neg[None,:]).to(v.dtype)
    k=(rawk.to(tl.float32)*c+tl.gather(rawk,half,1).to(tl.float32)*s*neg[None,:]).to(v.dtype)
    logits=tl.dot(q,tl.trans(k))*(1./8.)
    mask=(ti[:,None]>=ti[None,:]) & (ti[None,:]<L)
    logits=tl.where(mask,logits,-float('inf'))
    if not BACK:
        top=tl.max(logits,1)
        e=tl.exp(logits-top[:,None])
        den=tl.sum(e,1)
        y=(tl.dot(e.to(v.dtype),v)/den[:,None]).to(v.dtype)
        tl.store(lse+rows*H+h,top+tl.log(den),ti<L)
        if SAVE_RAW:tl.store(saved+dest,y,ok)
        tl.store(out+dest,y*g,ok)
    else:
        l=tl.load(lse+rows*H+h,ti<L,0.)
        p=tl.exp(logits-l[:,None])
        dout=tl.load(upstream+dest,ok,0)
        if SAVE_RAW:
            y=tl.load(saved+dest,ok,0)
        else:
            og=tl.load(out+dest,ok,0)
            y=(og.to(tl.float32)/tl.maximum(g.to(tl.float32),1.e-20)).to(v.dtype)
        da=(dout*g).to(v.dtype)
        dg=(dout*y).to(v.dtype).to(tl.float32)*g.to(tl.float32)*(1.-g.to(tl.float32))
        dv=tl.dot(tl.trans(p.to(v.dtype)),da)
        dp=tl.dot(da,tl.trans(v))
        delta=tl.sum(y.to(tl.float32)*da.to(tl.float32),1)
        ds=(p*(dp-delta[:,None])*(1./8.)).to(v.dtype)
        dq=tl.dot(ds,k)
        dk=tl.dot(tl.trans(ds),q)
        dq=dq*c-tl.gather(dq,half,1)*s*neg[None,:]
        dk=dk*c-tl.gather(dk,half,1)*s*neg[None,:]
        tl.store(dqg+vec,dq,ok);tl.store(dqg+vec+D,dk,ok)
        tl.store(dqg+vec+2*D,dv,ok);tl.store(dqg+vec+3*D,dg,ok)


class FlashTime(torch.autograd.Function):
    @staticmethod
    def forward(ctx,packed,co,si,b,c,g,l,h,save_raw):
        n=packed.size(0)
        y=packed.new_empty(n,h*64)
        raw=torch.empty_like(y) if save_raw else y
        lse=torch.empty(n,h,device=y.device,dtype=torch.float32)
        layouts=((0,b*c,g),(b*c*g,b*c*6,l))
        for start,seq,t in layouts:
            _flash[(h,seq)](packed,co,si,y,y,packed,lse,raw,start,t,h,triton.next_power_of_2(t),64,False,save_raw,num_warps=4)
        ctx.save_for_backward(packed,co,si,y,lse,raw)
        ctx.layout=layouts,h,save_raw
        return y
    @staticmethod
    def backward(ctx,dy):
        packed,co,si,y,lse,raw=ctx.saved_tensors
        layouts,h,save_raw=ctx.layout
        dx=torch.empty_like(packed)
        dy=dy.contiguous()
        for start,seq,t in layouts:
            _flash[(h,seq)](packed,co,si,y,dy,dx,lse,raw,start,t,h,triton.next_power_of_2(t),64,True,save_raw,num_warps=2 if t==27 else 4)
        return dx,None,None,None,None,None,None,None,None
