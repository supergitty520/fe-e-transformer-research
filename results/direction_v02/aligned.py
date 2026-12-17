"""Aligned sensitivity rerun. Only pad the scalar energy axis before weighting.
All 129 real nodes keep their weights. Three dummy nodes have weight zero,
including in the smoothed distribution. Use a positive log argument there.
"""
import os
os.environ["FEE_RUN"]="repeat"
import scale as s
from scale import torch, D, emit


def aligned_moments(gs):
    raw=torch.stack(gs,1)
    real=raw.square().mean((2,3))
    diff=raw.diff(dim=1).square().mean((2,3))
    stiff=diff.sum(1)
    e=torch.nn.functional.pad(real,(0,3))
    w=torch.ones_like(e)
    w[:,0]=w[:,D]=.5
    w[:,D+1:]=0
    q=e*w
    W=q.sum(1,keepdim=True)
    mass=W[:,0]-stiff/6
    p=e+1e-12
    z=W+1e-12*D
    kl=(p*w/z*(p*D/z).log()).sum(1)
    coverage=(-kl).exp()
    rel=stiff/(mass+1e-12)
    with torch.no_grad():
        dist=q[:,:D+1]/W.clamp_min(1e-30)
        lo=(D-D//8)//2+1
        middle=dist[:,lo:lo+D//8].sum(1)
        inner=dist[:,1:-1].sum(1)
        edge=(diff[:,0]+diff[:,-1])/stiff.clamp_min(1e-30)
        # Add diagnostics only. They never feed back to the optimizer.
        mix=(D*1e-12/z).squeeze(1)
        u=q/W.clamp_min(1e-30)
        ratio=(u*D/w.clamp_min(.5)).clamp_min(1e-30)
        raw_coverage=(-(u*ratio.log()).sum(1)).exp()
        stat=torch.stack((dist[:,0],dist[:,-1],middle,middle/inner.clamp_min(1e-30),
                          edge,coverage,rel,mix,raw_coverage,W[:,0]),1)
    return mass,rel,coverage,stat


if __name__=="__main__":
    assert D==128 and s.A==5
    s.moments=aligned_moments
    s.RUN="aligned"
    s.main()
