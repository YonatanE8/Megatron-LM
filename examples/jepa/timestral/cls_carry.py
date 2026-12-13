"""Keep readout residuals and their adjoints in FP32, compress the patch residual stream."""
import os
import torch,triton
import triton.language as tl

@triton.jit
def _norm(x,xc,u,w,out,oc,y,rstd,ds,dsc,dy,dx,dxc,du,part,
          N:tl.constexpr,D:tl.constexpr,C:tl.constexpr,G:tl.constexpr,L:tl.constexpr,
          B:tl.constexpr,R:tl.constexpr,BACK:tl.constexpr):
    bid=tl.program_id(0)
    r=bid*R+tl.arange(0,R)
    col=tl.arange(0,B)
    off=r[:,None]*D+col[None,:]
    first=r<C*G
    j=tl.where(first,r//G,C+(r-C*G)//L)
    cls=tl.where(first,r%G==G-1,(r-C*G)%L==L-1)
    valid=(r[:,None]<N)&(col[None,:]<D)
    select=valid&cls[:,None]
    ix=j[:,None]*D+col[None,:]
    a=tl.load(x+off,valid,0.).to(tl.float32)
    c=tl.load(xc+ix,select,0.)
    a=tl.where(cls[:,None],c,a)
    weight=tl.load(w+col,col<D,0.)
    if not BACK:
        update=tl.load(u+off,valid,0.).to(tl.float32)
        z=a+update
        patch=z.to(x.dtype.element_ty)
        z=tl.where(cls[:,None],z,patch.to(tl.float32))
        inv=tl.rsqrt(tl.sum(z*z,1)/D+1e-6)
        tl.store(out+off,patch,valid)
        tl.store(oc+ix,z,select)
        tl.store(y+off,z*(inv[:,None]*weight[None,:]),valid)
        tl.store(rstd+r,inv,r<N)
    else:
        inv=tl.load(rstd+r,r<N,0.)
        p=a*inv[:,None]
        skip=tl.load(ds+off,valid,0.).to(tl.float32)
        skip_cls=tl.load(dsc+ix,select,0.)
        skip=tl.where(cls[:,None],skip_cls,skip)
        grad=tl.load(dy+off,valid,0.).to(tl.float32)
        g=grad*weight[None,:]
        proj=tl.sum(p*g,1)/D
        adj=inv[:,None]*(g-p*proj[:,None])
        total=skip+adj
        tl.store(dx+off,tl.where(cls[:,None],0.,total),valid)
        tl.store(dxc+ix,total,select)
        tl.store(du+off,total,valid)
        tl.store(part+bid*D+col,tl.sum(grad*p,0),col<D)

class SplitRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,xc,u,w,c,g,l):
        n,d=x.shape
        out=torch.empty_like(x); oc=torch.empty_like(xc); y=torch.empty_like(u)
        inv=torch.empty(n,device=x.device,dtype=torch.float32)
        _norm[(triton.cdiv(n,8),)](x,xc,u,w,out,oc,y,inv,x,xc,u,x,xc,u,w,n,d,c,g,l,triton.next_power_of_2(d),8,False,num_warps=4)
        ctx.save_for_backward(out,oc,w,inv);ctx.shape=c,g,l
        return out,oc,y
    @staticmethod
    def backward(ctx,ds,dsc,dy):
        x,xc,w,inv=ctx.saved_tensors;c,g,l=ctx.shape;n,d=x.shape
        dx=torch.empty_like(x);dxc=torch.empty_like(xc);du=torch.empty_like(dy)
        tiles=triton.cdiv(n,16);part=torch.empty((tiles,d),device=x.device,dtype=torch.float32)
        _norm[(tiles,)](x,xc,dy,w,x,xc,dy,inv,ds.contiguous(),dsc.contiguous(),dy.contiguous(),dx,dxc,du,part,n,d,c,g,l,triton.next_power_of_2(d),16,True,num_warps=8)
        return dx,dxc,du,part.sum(0),None,None,None

def normalize(state,update,w,layout):
    if isinstance(state,tuple):
        b,c,g,l,_=layout
        x,xc,y=SplitRMS.apply(*state,update,w,b*c,g,l)
        return (x,xc),y
    from .hopper_norm import ResidualRMS
    return ResidualRMS.apply(state,update,w)
