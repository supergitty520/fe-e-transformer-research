"""Six directions, with and without mid-layer stress. One independent CUDA job per batch."""
import os
os.environ["FEE_RUN"]="repeat"
import scale as s
from scale import torch,emit,device,START,time,B,T,D,W
from aligned import aligned_moments
from controls import ARMS,CONDITIONS,DIAG,correction
import hashlib
from pathlib import Path

offset=int(os.environ.get("OFFSET4","0"))
count=int(os.environ.get("COUNT4","8"))
s.SEEDS=SEEDS=list(range(1101+offset,1101+offset+count))
s.A=A=len(ARMS)*len(CONDITIONS)
s.N=N=len(SEEDS)*A
s.LIMIT=LIMIT=4096
EPS=1e-12
assert 0<=offset and offset+count<=96 and count>0

def main():
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    selected=[t for t in s.positions() if t<LIMIT]
    assert len(selected)==123 and selected[0]==36
    init=[s.initialize(seed) for seed in SEEDS]
    dim=sum(x.numel() for x in init[0])
    checks={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            ("scale.py","aligned.py","controls.py","train4.py","PLAN.md")}
    emit(run="direction",seeds=SEEDS,arms=ARMS,conditions=CONDITIONS,layers=D,width=W,
         batch=B,length=T,params=dim,torch=torch.__version__,cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(),limit=LIMIT,eval_units=64*T,selected=selected,
         events=DIAG,sha256=checks)
    ps=[torch.stack(group).repeat_interleave(A,dim=0).to(device).requires_grad_() for group in zip(*init)]
    del init
    original=[p.detach().clone() for p in ps]
    m,v=[[torch.zeros_like(p) for p in ps] for _ in range(2)]
    train,test=zip(*(s.dataset(seed) for seed in SEEDS))
    train=torch.stack(train,1).to(device)
    def same(x):
        return x.repeat_interleave(A,dim=0).to(device)
    val=same(torch.stack(test))
    tok=torch.zeros(N,B,T,dtype=torch.long,device=device)
    clean=torch.ones(N,D,1,1,device=device)
    prof=clean.clone()
    ref=torch.ones(N,device=device)
    times=torch.tensor([.1,.001],device=device)
    randoms=torch.empty((count,2,dim),device=device)
    generators=[torch.Generator(device=device).manual_seed(900000000+seed) for seed in SEEDS]
    smooth={4,5,6,7,10,11,12,13}

    def step(event):
        loss,_,states=s.network(ps,tok,prof)
        result=torch.autograd.grad(loss.sum(),states+ps,create_graph=event)
        adj,grads=result[:D+1],result[D+1:]
        mass,_,_,_=aligned_moments(adj)
        diag=None
        if event:
            lm=((mass+EPS)/(ref+EPS)).log()
            raw=torch.autograd.grad((.02*lm.square()).sum(),ps)
            corr,diag=correction(grads,raw,lm,randoms)
            grads=[g+f for g,f in zip(grads,corr)]
        with torch.no_grad():
            for j,(p,g,mt,vt) in enumerate(zip(ps,grads,m,v)):
                mt.mul_(.9).add_(g,alpha=.1)
                vt.mul_(.999).addcmul_(g,g,value=.001)
                u=(mt/times[0])/((vt/times[1]).sqrt()+1e-8)
                if j in smooth:
                    h=u.diff(dim=1)
                    u[:,:-1].add_(h,alpha=.1)
                    u[:,1:].sub_(h,alpha=.1)
                p.mul_(1-.002*.01).add_(u,alpha=-.002)
        return mass.detach(),loss.detach(),diag

    @torch.no_grad()
    def validate():
        return torch.stack(s.network(ps,val,clean)[:2],dim=1)

    @torch.no_grad()
    def audit(t):
        def gap(xs):
            def part(x):
                y=x.reshape(count,A,-1)
                if t==36:return (y-y[:,:1]).abs().max()
                return (y[:,:6]-y[:,6:]).abs().max()
            return torch.stack([part(x) for x in xs]).max().item()
        diffs=[gap(g) for g in (ps,m,v,[ref])]
        emit(before=t,maximum_gaps=diffs)
        assert max(diffs)==0

    @torch.no_grad()
    def inspect():
        def one(x):
            y=x.reshape(2*count,6,-1)
            d=y-y[:,:1]
            return torch.stack([d.square().sum(-1,dtype=torch.float64),
                        (d*d[:,1:2]).sum(-1,dtype=torch.float64)],dim=2)
        t=sum(one(x) for x in ps)
        r=t[:,:,0].sqrt()
        c=t[:,:,1]/(r*r[:,1:2]).clamp_min(1e-30)
        emit(post_step=37,norm=r.flatten().tolist(),cosine_M=c.flatten().tolist())

    def record(values,**meta):
        rows=values.tolist()
        n=meta.get('heldout_units',64*T)
        emit(**meta,loss=[round(x,9) for x,_ in rows],correct=[round(a*n) for _,a in rows])

    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        randoms.normal_()
        tok.copy_(same(train[0]))
        ref.copy_(step(False)[0])
        step(True)
        validate()
        torch.cuda.synchronize()
        emit(stage="warm",elapsed=round(time.monotonic()-START,2))
        graphs=[]
        for f in (lambda:step(False),lambda:step(True),validate):
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):out=f()
            graphs.append((graph,out))
        with torch.no_grad():
            for p,b,mt,vt in zip(ps,original,m,v):
                p.copy_(b)
                mt.zero_()
                vt.zero_()
        del original
        emit(stage="captured",elapsed=round(time.monotonic()-START,2))
        check,values=graphs[2]
        streak=[0]*N
        confirmed=[None]*N
        bad=torch.zeros(N,dtype=torch.bool,device=device)
        for t in range(LIMIT):
            if t in (36,128):audit(t)
            if t==128:
                mid=prof.view(count,2,6,D,1,1)[:,0]
                mid.fill_(11/14)
                mid[:,:,56:72].fill_(2.5)
            if t==628:prof.copy_(clean)
            tok.copy_(same(train[t]))
            times.copy_(torch.tensor([1-.9**(t+1),1-.999**(t+1)],device=device))
            is_event=t in selected
            if is_event:
                for i,g in enumerate(generators):randoms[i].normal_(generator=g)
            graph,(mass,loss,diag)=graphs[int(is_event)]
            graph.replay()
            bad.logical_or_(~torch.isfinite(loss))
            if t==0:
                ref.copy_(same(mass[::A]))
                emit(anchor=ref[::A].tolist())
            if is_event:
                emit(event=t,stats=diag.tolist())
            if t==36:inspect()
            if (t+1)%32==0:
                check.replay()
                record(values,eval_step=t+1)
                for i,(_,a) in enumerate(values.tolist()):
                    streak[i]=streak[i]+1 if a>=.99 else 0
                    if streak[i]==3 and confirmed[i] is None:confirmed[i]=t+1
            if (t+1)%128==0 or t+1 in (32,64):
                emit(step=t+1,elapsed=round(time.monotonic()-START,1),
                     peak_GB=round(torch.cuda.max_memory_allocated()/1e9,2),
                     confirmed=sum(x is not None for x in confirmed))
        assert not bad.any().item()
        hold=torch.stack([s.dataset(seed,True) for seed in SEEDS],1)
        scores=[]
        for tokens in hold:
            val.copy_(same(tokens))
            check.replay()
            scores.append(values.clone())
        record(torch.stack(scores).mean(0),heldout_units=64*T*len(scores))
        emit(end=LIMIT,confirmed=confirmed,elapsed=round(time.monotonic()-START,1))
        torch.cuda.synchronize()

if __name__=="__main__":
    main()
