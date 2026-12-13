"""Run common BF16 residual rows densely and apply the FP32 correction only to CLS rows."""
import torch
import triton
import triton.language as tl

@triton.jit
def _bulk(x,u,w,out,y,inv,ds,dy,grad,partial,N:tl.constexpr,D:tl.constexpr,B:tl.constexpr,R:tl.constexpr,BACK:tl.constexpr):
    tile=tl.program_id(0)
    row=tile*R+tl.arange(0,R)
    col=tl.arange(0,B)
    off=row[:,None]*D+col[None,:]
    ok=(row[:,None]<N)&(col[None,:]<D)
    a=tl.load(x+off,ok,0).to(tl.float32)
    weight=tl.load(w+col,col<D,0).to(tl.float32)
    if not BACK:
        update=tl.load(u+off,ok,0).to(tl.float32)
        z=(a+update).to(tl.bfloat16).to(tl.float32)
        v=tl.rsqrt(tl.sum(z*z,1)/D+1.e-6)
        tl.store(out+off,z,ok);tl.store(y+off,z*(v[:,None]*weight[None,:]),ok)
        tl.store(inv+row,v,row<N)
    else:
        v=tl.load(inv+row,row<N,0)
        p=a*v[:,None]
        h=tl.load(dy+off,ok,0).to(tl.float32)
        g=h*weight[None,:]
        proj=tl.sum(p*g,1)/D
        skip=tl.load(ds+off,ok,0).to(tl.float32)
        tl.store(grad+off,skip+v[:,None]*(g-p*proj[:,None]),ok)
        tl.store(partial+tile*D+col,tl.sum(h*p,0),col<D)

@triton.jit
def _cls_fix(xc,u,w,out,oc,y,inv,ci,ds,dy,grad,gc,part,C:tl.constexpr,G:tl.constexpr,L:tl.constexpr,D:tl.constexpr,B:tl.constexpr,R:tl.constexpr,BACK:tl.constexpr):
    tile=tl.program_id(0);j=tile*R+tl.arange(0,R);col=tl.arange(0,B)
    row=tl.where(j<C,(j+1)*G-1,C*G+(j-C+1)*L-1)
    ok=(j[:,None]<C*7)&(col[None,:]<D)
    arow=j[:,None]*D+col[None,:];off=row[:,None]*D+col[None,:]
    a=tl.load(xc+arow,ok,0).to(tl.float32)
    weight=tl.load(w+col,col<D,0).to(tl.float32)
    if not BACK:
        update=tl.load(u+off,ok,0).to(tl.float32)
        z=a+update
        v=tl.rsqrt(tl.sum(z*z,1)/D+1.e-6)
        tl.store(out+off,z,ok);tl.store(oc+arow,z,ok)
        tl.store(y+off,z*(v[:,None]*weight[None,:]),ok)
        tl.store(ci+j,v,j<C*7)
        # Exclude CLS from the dense normalization gradient; this kernel supplies it.
        tl.store(inv+row,0.,j<C*7)
    else:
        v=tl.load(ci+j,j<C*7,0.)
        p=a*v[:,None]
        h=tl.load(dy+off,ok,0).to(tl.float32)
        g=h*weight[None,:]
        proj=tl.sum(p*g,1)/D
        skip=tl.load(ds+arow,ok,0).to(tl.float32)
        tot=skip+v[:,None]*(g-p*proj[:,None])
        tl.store(grad+off,tot,ok);tl.store(gc+arow,tot,ok)
        tl.store(part+tile*D+col,tl.sum(h*p,0),col<D)

class InitialPatches(torch.autograd.Function):
    @staticmethod
    def forward(ctx,rows,c,g,l):
        ctx.layout=c,g,l
        return rows.bfloat16()
    @staticmethod
    def backward(ctx,grad):
        # All later residual layers replace the patch-slot CLS adjoint with the
        # FP32 CLS branch. Discard that redundant slot when returning to the stem.
        c,g,l=ctx.layout
        dx=grad.clone()
        dx[g-1:c*g:g].zero_()
        dx[c*g+l-1::l].zero_()
        return dx,None,None,None

class DenseSplit(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,xc,u,w,c,g,l):
        n,d=x.shape
        out=torch.empty_like(x);oc=torch.empty_like(xc);y=torch.empty_like(u)
        v=torch.empty(n,device=x.device,dtype=torch.float32);ci=torch.empty(c*7,device=x.device,dtype=torch.float32)
        b=triton.next_power_of_2(d)
        _bulk[(triton.cdiv(n,8),)](x,u,w,out,y,v,x,u,x,w,n,d,b,8,False,num_warps=4)
        _cls_fix[(triton.cdiv(c*7,8),)](xc,u,w,out,oc,y,v,ci,xc,u,x,xc,w,c,g,l,d,b,8,False,num_warps=4)
        ctx.save_for_backward(out,oc,w,v,ci);ctx.layout=c,g,l
        return out,oc,y
    @staticmethod
    def backward(ctx,ds,dsc,dy):
        x,xc,w,v,ci=ctx.saved_tensors
        c,g,l=ctx.layout;n,d=x.shape;b=triton.next_power_of_2(d)
        grad=torch.empty_like(x);gc=torch.empty_like(xc)
        nr=triton.cdiv(n,16);nc=triton.cdiv(7*c,16)
        partial=torch.empty(nr+nc,d,device=x.device,dtype=torch.float32);dy=dy.contiguous()
        _bulk[(nr,)](x,dy,w,x,dy,v,ds.contiguous(),dy,grad,partial,n,d,b,16,True,num_warps=8)
        _cls_fix[(nc,)](xc,dy,w,x,xc,dy,v,ci,dsc.contiguous(),dy,grad,gc,partial[nr:],c,g,l,d,b,16,True,num_warps=8)
        return grad,gc,grad,partial.sum(0),None,None,None
