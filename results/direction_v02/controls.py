"""Parameter corrections for six arms with local matched L2 norms."""
import torch

ARMS = ["GS", "M", "noise", "sign", "reverse", "floor"]
CONDITIONS = ["mid", "clean"]
DIAG = ["log_M", "task_norm", "raw_norm", "target_norm", "applied_norm",
        "dot_applied_M", "dot_applied_task", "clip"]


def norm(v):
    return sum(x.flatten(1).square().sum(1) for x in v).sqrt()


def dot(a, b):
    return sum((x.flatten(1)*y.flatten(1)).sum(1) for x,y in zip(a,b))


@torch.no_grad()
def correction(grads, raw, log_ratio, randoms):
    """Leading order (seed, condition, arm). Share noise across conditions.
    Return the actual pre-Adam increments, including zeros. No RNG inside graph.
    """
    b, pair, p = randoms.shape
    n = b*12
    assert pair == 2 and log_ratio.shape == (n,)
    assert len(grads) == len(raw)
    gn, cn = norm(grads), norm(raw)
    clip = (0.05*gn/cn.clamp_min(1e-12)).clamp_max(1.0)
    length = cn * clip
    scale = clip.reshape(b, 2, 6).clone()
    scale[:,:,0] = 0
    scale[:,:,4].neg_()
    scale[:,:,5].mul_((log_ratio.view(b,2,6)[:,:,5] < 0).float())
    unit = randoms[:,0] / randoms[:,0].norm(dim=1,keepdim=True).clamp_min(1e-25)
    signs = (randoms[:,1]>0).to(raw[0].dtype).mul_(2).sub_(1)
    applied = []
    i = 0
    for r in raw:
        k = r[0].numel()
        y = r.reshape(b,2,6,k) * scale[:,:,:,None]
        y[:,:,2] = unit[:,None,i:i+k] * length.view(b,2,6)[:,:,2,None]
        y[:,:,3].mul_(signs[:,None,i:i+k])
        i += k
        applied.append(y.reshape_as(r))
    assert i == p
    an = norm(applied)
    diag = torch.stack((log_ratio,gn,cn,length,an,dot(applied,raw),
                        dot(applied,grads),clip),dim=1)
    return applied, diag
