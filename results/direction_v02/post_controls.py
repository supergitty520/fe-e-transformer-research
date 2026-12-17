"""Yoked post-Adam perturbations. Only the original M arm stores correction moments."""
import torch
from controls import norm

POST_ARMS = ["GS","M","post_M","post_noise","post_sign","post_reverse"]
POST_DIAG = ["log_M_original","log_M_post","pre_M","pre_post","target",
             "post_M","post_noise","post_sign","post_reverse",
             "cos_M","cos_noise","cos_sign","cos_reverse"]
SMOOTH = {4,5,6,7,10,11,12,13}


def adam(p, g, m, v, times, do_smooth):
    m.mul_(.9).add_(g,alpha=.1)
    v.mul_(.999).addcmul_(g,g,value=.001)
    u=(m/times[0])/((v/times[1]).sqrt()+1e-8)
    if do_smooth:
        h=u.diff(dim=1)
        u[:,:-1].add_(h,alpha=.1)
        u[:,1:].sub_(h,alpha=.1)
    p.mul_(1-.002*.01).add_(u,alpha=-.002)


@torch.no_grad()
def post_step(ps, grads, m, v, times, raw=None, lm=None, randoms=None):
    if raw is None:
        for j,(p,g,mt,vt) in enumerate(zip(ps,grads,m,v)):
            adam(p,g,mt,vt,times,j in SMOOTH)
        return None
    b,pair,dim=randoms.shape
    assert pair==2 and len(ps)==len(grads)==len(raw)==len(m)==len(v)
    gn,cn=norm(grads),norm(raw)
    clip=(.05*gn/cn.clamp_min(1e-12)).clamp_max(1.)
    target=clip*cn
    d=[]
    for j,(p,g,mt,vt,r) in enumerate(zip(ps,grads,m,v,raw)):
        # The extra candidate has its own disposable moments, only for slot 2.
        h=g+r*clip.view(-1,*([1]*(p.ndim-1)))
        candidate=p[2::6].clone()
        adam(candidate,h[2::6],mt[2::6].clone(),vt[2::6].clone(),times,j in SMOOTH)
        actual_g=g.clone()
        actual_g[1::6].copy_(h[1::6])
        adam(p,actual_g,mt,vt,times,j in SMOOTH)
        d.append(candidate-p[2::6])
    radius=norm(d)
    unit=randoms[:,0]/randoms[:,0].norm(dim=1,keepdim=True).clamp_min(1e-25)
    signs=(randoms[:,1]>0).to(ps[0].dtype).mul_(2).sub_(1)
    i=0
    sq=inner=None
    for p,part in zip(ps,d):
        k=p[0].numel()
        t=part.reshape(b,k)
        y=p.view(b,6,k)[:,2:]
        before=y.clone()
        y[:,0].add_(t)
        y[:,1].add_(unit[:,i:i+k]*radius[:,None])
        y[:,2].add_(t*signs[:,i:i+k])
        y[:,3].sub_(t)
        realized=y-before
        u=realized.square().sum(2,dtype=torch.float64)
        a=(realized*t[:,None,:]).sum(2,dtype=torch.float64)
        sq=u if sq is None else sq+u
        inner=a if inner is None else inner+a
        i+=k
    assert i==dim
    lengths=sq.sqrt()
    cos=inner/(lengths*radius[:,None]).clamp_min(1e-30)
    head=torch.stack((lm[1::6],lm[2::6],target[1::6],target[2::6],radius),dim=1)
    return torch.cat((head.double(),lengths,cos),1)
