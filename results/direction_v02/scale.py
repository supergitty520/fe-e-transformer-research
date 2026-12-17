"""FE-E, second paired CUDA study based on 5496b2b. No downloads or private data.
Run as a standalone script on a fresh CUDA runtime. Output is JSON Lines.
The leading axis indexes independent trials. Neither attention, normalization,
optimizer statistics nor clipping mixes trials. Seeds share data across arms.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import json
import math
import random
import time

import torch
import torch.nn.functional as F

START = time.monotonic()
RUN = os.environ.get("FEE_RUN","repeat")
D,W,H,T,B,V = 128,32,4,12,8,32
SEEDS = list(range(301,317))
LIMIT = 4096
ARMS = ["clean", "clean3", "mid", "mid3", "mid3_noH"]
if RUN == "wide":
    W = 96
    SEEDS = list(range(401,409))
    ARMS = ["clean","mid","mid3","mid3_noH"]
    LIMIT = 1536
elif RUN == "recall":
    W,D,T,V = 64,64,17,64
    SEEDS = list(range(501,513))
    ARMS = ["clean","mid","mid3","mid3_noH"]
    LIMIT = 1536
elif RUN != "repeat":
    raise ValueError(RUN)
start = int(os.environ.get("FEE_OFFSET","0"))
SEEDS = SEEDS[start:start+int(os.environ.get("FEE_COUNT",len(SEEDS)))]
assert SEEDS
A, N = len(ARMS), len(ARMS)*len(SEEDS)
SCHEDULE = 20260806
device = "cuda"


def emit(**row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


def positions():
    result = set()
    for start in range(0, 8000, 100):
        r = random.Random(SCHEDULE + 1000003*(start//100))
        result.update(r.sample(range(max(1, start), start+100), 5)[:3])
    return sorted(result)


def initialize(seed):
    # PyTorch random streams, not bitwise emulation of MLX.
    g = torch.Generator().manual_seed(seed)
    randn = lambda *sh: torch.randn(*sh, generator=g)
    def linear(fan, out, depth=D):
        def draw(*sh):
            return torch.empty(*sh).uniform_(-1/math.sqrt(fan), 1/math.sqrt(fan), generator=g)
        return draw(depth, fan, out), draw(depth, 1, out)
    norm = lambda: (torch.ones(D,1,W),torch.zeros(D,1,W))
    return (randn(V,W)/math.sqrt(W), .02*randn(T,W), *norm(), *linear(W,3*W),
            *linear(W,W), *norm(), *linear(W,2*W), *linear(2*W,W),
            torch.ones(1,W), torch.zeros(1,W), linear(W,V,1)[0][0])


def dataset(seed, heldout=False):
    def draw(i, n):
        g = torch.Generator().manual_seed(seed*100003+i)
        if RUN=="recall":
            # Eight unique keys, eight i.i.d. values, then one queried key.
            keys = torch.rand(n,V//2,generator=g).argsort(1)[:,:8]
            vals = torch.randint(V//2,V,(n,8),generator=g)
            which = torch.randint(8,(n,1),generator=g)
            return torch.cat([torch.stack((keys,vals),-1).flatten(1),keys.gather(1,which)],1)
        return torch.randint(V,(n,T),generator=g)
    if heldout:
        return torch.stack([draw(2_000_000+j,64) for j in range(16)])
    return (torch.stack([draw(t,B) for t in range(LIMIT)]),
            torch.cat([draw(1000000+j,B) for j in range(8)]))


def network(params, tokens, profile):
    emb, pos, *blocks, ln_w, ln_b, out = params
    batch = tokens.shape[1]
    x = torch.bmm((tokens[...,None] == torch.arange(V,device=device)).float().reshape(N,-1,V),emb)
    x = (x.view(N,batch,T,W)+pos[:,None]).reshape(N,-1,W)
    states = [x]
    for i,(a,b,q,r,o,s,c,d,u,v,y,z) in enumerate(zip(*(p.unbind(1) for p in blocks))):
        h = F.layer_norm(x,(W,))*a+b
        qkv = torch.bmm(h,q)+r
        query,key,value = qkv.view(N,batch,T,3,H,W//H).permute(3,0,1,4,2,5).unbind(0)
        att = ((query @ key.transpose(-1,-2))/math.sqrt(W//H)).softmax(-1)
        mix = (att @ value).transpose(2,3).reshape(N,-1,W)
        h = x+(torch.bmm(mix,o)+s)
        mlp = F.gelu(torch.bmm(F.layer_norm(h,(W,))*c+d,u)+v)
        candidate = h+(torch.bmm(mlp,y)+z)
        x = x+profile[:,i]*(candidate-x)
        states.append(x)
    logits = torch.bmm(F.layer_norm(x,(W,))*ln_w+ln_b,out)
    if RUN=="recall":
        idx = (tokens[:,:,:16:2]==tokens[:,:,-1:]).long().argmax(-1,keepdim=True)
        target = tokens[:,:,1:16:2].gather(-1,idx).squeeze(-1)
        logits = logits.view(N,batch,T,V)[:,:,-1,:]
    else:
        target = tokens.flip(-1).reshape(N,-1)
    labels = (target[...,None]==torch.arange(V,device=device)).float()
    loss = -(logits.log_softmax(-1)*labels).sum(-1).mean(1)
    acc = (logits.argmax(-1)==target).float().mean(1)
    return loss,acc,states


def moments(gs):
    raw = torch.stack(gs,1)
    e = raw.square().mean((2,3))
    diff = raw.diff(dim=1).square().mean((2,3))
    stiff = diff.sum(1)
    q = e.clone()
    q[:,0] *= .5
    q[:,-1] *= .5
    mass = q.sum(1)-stiff/6
    # Trapezoidal mass minus S/6 equals the exact consistent mass here.
    p = e + 1e-12
    z = q.sum(1,keepdim=True)+1e-12*D
    w = torch.ones_like(p)
    w[:,0] = w[:,-1] = .5
    kl = (p*w/z*(p*D/z).log()).sum(1)
    coverage = (-kl).exp()
    rel = stiff/(mass+1e-12)
    with torch.no_grad():
        dist = q/q.sum(1,keepdim=True).clamp_min(1e-30)
        lo = (D-D//8)//2 + 1
        middle = dist[:,lo:lo+D//8].sum(1)
        inner = dist[:,1:-1].sum(1)
        edge = (diff[:,0]+diff[:,-1])/stiff.clamp_min(1e-30)
        stat = torch.stack((dist[:,0],dist[:,-1],middle,middle/inner.clamp_min(1e-30),edge,coverage,rel),1)
    return mass,rel,coverage,stat


def main():
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    selected = positions()
    during = [t for t in selected if 128 <= t < 628]
    post = [t for t in selected if t >= 628][:len(during)]
    assert len(during)==16
    units = B*8*(1 if RUN=="recall" else T)
    emit(run=RUN,layers=D,width=W,length=T,heads=H,vocab=V,batch=B,
         parameters_per_model=sum(p.numel() for p in initialize(SEEDS[0])),
         init="torch",eval_units=units,schedule_seed=SCHEDULE,
         gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
         seeds=SEEDS,arms=ARMS,limit=LIMIT,during=during,post=post,
         metrics=["p0","pL","middle","middle_given_interior","edge_stiffness","coverage","R"])
    init = [initialize(seed) for seed in SEEDS]
    ps = [torch.stack(group).repeat_interleave(A,dim=0).to(device).requires_grad_()
          for group in zip(*init)]
    base = [p.detach().clone() for p in ps]
    m,v = [[torch.zeros_like(p) for p in ps] for _ in range(2)]
    train,test = zip(*(dataset(seed) for seed in SEEDS))
    train = torch.stack(train,1).to(device)
    test = torch.stack(test).repeat_interleave(A,dim=0).to(device)
    tok = torch.zeros((N,B,T),dtype=torch.long,device=device)
    clean = torch.ones(N,D,1,1,device=device)
    prof = clean.clone()
    perturbed = clean.clone().view(-1,A,D,1,1)
    left = (D-D//8)//2
    for i,arm in enumerate(ARMS):
        if arm.startswith("mid"):
            perturbed[:,i] = 11/14
            perturbed[:,i,left:left+D//8] = 2.5
    perturbed = perturbed.view_as(clean)
    mask = torch.tensor([float("3" in a) for a in ARMS]*len(SEEDS),device=device)
    entropy_weight = torch.tensor([0. if a.endswith("noH") else 2. for a in ARMS]*len(SEEDS),device=device)
    reference = torch.ones(N,device=device)
    time_factors = torch.tensor([.1,.001],device=device)
    smooth = {4,5,6,7,10,11,12,13}

    def norm(grads):
        return sum(g.flatten(1).square().sum(1) for g in grads).sqrt()

    def step(intervene):
        loss,_,states = network(ps,tok,prof)
        result = torch.autograd.grad(loss.sum(),states+ps,create_graph=intervene)
        adj,grads = result[:D+1],result[D+1:]
        mass,rel,coverage,stat = moments(adj)
        if intervene:
            fee = .1*rel + .02*((mass+1e-12)/(reference+1e-12)).log().square()
            fee = fee+entropy_weight*((.50-coverage).relu().square()+(coverage-.98).relu().square())
            correction = torch.autograd.grad(fee.sum(),ps)
        with torch.no_grad():
            if intervene:
                ratio = (.05*norm(grads)/norm(correction).clamp_min(1e-12)).clamp_max(1)*mask
                applied = []
                for g,f in zip(grads,correction):
                    shape = (N,)+((1,)*(f.ndim-1))
                    applied.append(g+torch.where(mask.view(shape).bool(),f*ratio.view(shape),0.))
                grads = applied
            for j,(p,g,mt,vt) in enumerate(zip(ps,grads,m,v)):
                mt.mul_(.9).add_(g,alpha=.1)
                vt.mul_(.999).addcmul_(g,g,value=.001)
                delta = (mt/time_factors[0])/((vt/time_factors[1]).sqrt()+1e-8)
                if j in smooth:
                    # Symmetric depth window with one-sided edge weights.
                    h = delta.diff(dim=1)
                    delta[:,:-1].add_(h,alpha=.1)
                    delta[:,1:].sub_(h,alpha=.1)
                p.mul_(1-.002*.01).add_(delta,alpha=-.002)
        return mass.detach(),stat.detach(),loss.detach()

    def validate():
        with torch.no_grad():
            return torch.stack(network(ps,test,clean)[:2],dim=1)

    # Save capture outputs and graph buffers separately. Reset every mutated
    # tensor after warmup, before measuring any effect.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tok.copy_(train[0].repeat_interleave(A,dim=0))
        reference.copy_(step(False)[0])
        step(True)
        validate()
        torch.cuda.synchronize()
        emit(stage="warmup",seconds=round(time.monotonic()-START,2))
        graphs = []
        for func in (lambda:step(False),lambda:step(True),validate):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                output = func()
            graphs.append((graph,output))
        with torch.no_grad():
            for p,b,mt,vt in zip(ps,base,m,v):
                p.copy_(b)
                mt.zero_()
                vt.zero_()
        emit(stage="captured",seconds=round(time.monotonic()-START,2))
        streak = [0]*N
        confirmed = [None]*N
        window = torch.zeros(N,7,device=device)
        nobs = 0
        prefix_max = 0.
        errors = torch.zeros(N,dtype=torch.bool,device=device)
        checkpoints = {128,256,512,640,1024,1536,2048,3072,4096}
        # At the first full intervention every treatment arm has identical
        # weights to its control arm, including optimizer moments.
        for t in range(LIMIT):
            tok.copy_(train[t].repeat_interleave(A,dim=0))
            if t==128:
                prof.copy_(perturbed)
            if t==628:
                prof.copy_(clean)
            use = t in selected
            time_factors.copy_(torch.tensor([1-.9**(t+1),1-.999**(t+1)],device=device))
            graph,(mass,stats,loss) = graphs[int(use)]
            graph.replay()
            errors.logical_or_(~torch.isfinite(loss))
            if t==0:
                reference.copy_(mass)
            if 128<=t<628:
                window.add_(stats)
                nobs+=1
            if (t+1)%32==0:
                check,results = graphs[2]
                check.replay()
                values = results.tolist()
                assert all(math.isfinite(x) for pair in values for x in pair)
                for i,(_,acc) in enumerate(values):
                    streak[i] = streak[i]+1 if acc>=.99 else 0
                    if streak[i]==3 and confirmed[i] is None:
                        confirmed[i] = t+1
                if t<selected[0] or t<128:
                    for j in range(0,N,A):
                        for i,arm in enumerate(ARMS):
                            if t<selected[0] or "3" not in arm:
                                prefix_max=max(prefix_max,abs(values[j+i][0]-values[j][0]))
                if t<selected[0]:
                    assert prefix_max==0.0
                record=dict(eval_step=t+1,loss=[round(x[0],7) for x in values],
                            correct=[round(x[1]*units) for x in values])
                emit(**record)
                if (t+1)%256==0 or t+1 in checkpoints:
                    emit(step=t+1,confirmed=sum(k is not None for k in confirmed),
                         elapsed=round(time.monotonic()-START,1),prefix_gap=prefix_max,
                         peak_GB=round(torch.cuda.max_memory_allocated()/1e9,3))
                if t+1==640:
                    assert nobs==500
                    emit(nobs=nobs,window=[[round(x,9) for x in row] for row in (window/nobs).tolist()])
                if time.monotonic()-START>1500:
                    break
        assert not errors.any().item()
        # Never used for stopping or selecting branches. Additional independent
        # samples make the 64-question recall evaluation less noisy.
        holdout = torch.stack([dataset(seed,True) for seed in SEEDS],1)
        hold_values = []
        for examples in holdout:
            test.copy_(examples.repeat_interleave(A,dim=0))
            check.replay()
            hold_values.append(results.clone())
        final = torch.stack(hold_values).mean(0).tolist()
        emit(heldout_units=units*len(holdout),loss=[round(x[0],8) for x in final],
             correct=[round(x[1]*units*len(holdout)) for x in final])
        if RUN=="recall":
            keys = holdout[:,:,:,:16:2]
            vals = holdout[:,:,:,1:16:2]
            match = (keys==holdout[:,:,:,-1:]).long().argmax(-1,keepdim=True)
            label = vals.gather(-1,match)
            votes = (vals==label).float().mean(-1)
            mode = vals.mode(-1).values
            emit(bag_loss=(-votes.log().mean((0,2))).tolist(),
                 bag_correct=(mode==label.squeeze(-1)).sum((0,2)).tolist())
        emit(end=t+1,seconds=round(time.monotonic()-START,2),prefix_gap=prefix_max,
             confirmed=confirmed,peak_GB=round(torch.cuda.max_memory_allocated()/1e9,3))
        torch.cuda.synchronize()


if __name__ == "__main__":
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    main()
    gc.collect()
    torch.cuda.empty_cache()
