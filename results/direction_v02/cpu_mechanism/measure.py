"""One pre-fork state per seed. CPU-only, no checkpoint or input retention."""
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["FEE_RUN"] = "repeat"
import torch
import torch.nn.functional as F
import scale as s
from controls import correction, ARMS
from aligned import aligned_moments

s.N, s.LIMIT, s.device = 1, 37, "cpu"
SCALE = torch.ones(1, s.D, 1, 1)
SMOOTH = {4, 5, 6, 7, 10, 11, 12, 13}
ROLE = ("token", "position", "ln1_w", "ln1_b", "q_w k_w v_w", "q_b k_b v_b",
        "attention_w", "attention_b", "ln2_w", "ln2_b", "up_w", "up_b",
        "down_w", "down_b", "final_ln_w", "final_ln_b", "readout")
NAMES = " ".join(ROLE).split()


def flat(xs):
    return torch.cat([x.detach().reshape(-1) for x in xs])


def reshape(vec, ps):
    return [v.view_as(p) for v, p in zip(vec.split([p.numel() for p in ps]), ps)]


def norm(x):
    return x.double().norm().item()


def grouped_sq(x, ids, count):
    return torch.zeros(count, dtype=torch.double).scatter_add_(0, ids, x.double().square())


def labels(ps):
    blocks, types = [], []
    start = 0
    for j, (p, roles) in enumerate(zip(ps, ROLE, strict=True)):
        depth = s.D if 2 <= j <= 13 else 1
        nparts = len(roles.split())
        type_id = torch.empty_like(p, dtype=torch.long)
        for part, name in zip(type_id.chunk(nparts, -1), roles.split()):
            part.fill_(NAMES.index(name))
        types.append(type_id)
        block = type_id.view(depth, -1) - NAMES.index(roles.split()[0])
        blocks.append(block + start + nparts * torch.arange(depth)[:, None])
        start += depth * nparts
    return flat(types), flat(blocks), start


@torch.no_grad()
def update(ps, m, v, gradients, t):
    """One in-place AdamW plus GS step, with t the one-based update index."""
    a, b = torch.tensor([1-.9**t, 1-.999**t])
    for j, (p, mt, vt, g) in enumerate(zip(ps, m, v, gradients)):
        mt.mul_(.9).add_(g, alpha=.1)
        vt.mul_(.999).addcmul_(g, g, value=.001)
        u = (mt / a) / ((vt / b).sqrt() + 1e-8)
        if j in SMOOTH:
            h = u.diff(dim=1)
            u[:, :-1].add_(h, alpha=.1)
            u[:, 1:].sub_(h, alpha=.1)
        p.mul_(1-.002*.01).add_(u, alpha=-.002)


def initial(seed):
    ps = [x.unsqueeze(0).requires_grad_() for x in s.initialize(seed)]
    m, v = [[torch.zeros_like(p) for p in ps] for _ in range(2)]
    data = s.dataset(seed)[0]
    for i, tokens in enumerate(data):
        loss, _, states = s.network(ps, tokens[None], SCALE)
        grads = torch.autograd.grad(loss.sum(), states + ps, create_graph=(i == 36))
        adj, g = grads[:s.D+1], grads[s.D+1:]
        if i == 0:
            ref = aligned_moments(adj)[0].detach()
        if i < 36:
            update(ps, m, v, g, i+1)
    mass = aligned_moments(adj)[0]
    z = ((mass + 1e-12) / (ref + 1e-12)).log()
    raw = torch.autograd.grad(.02 * z.square().sum(), ps)
    return [x.detach() for x in ps], m, v, [x.detach() for x in g], raw, z.detach()


@torch.no_grad()
def forward(ps, probe):
    _, _, states = s.network(ps, probe, SCALE)
    logits = torch.bmm(F.layer_norm(states[-1], (s.W,)) * ps[-3] + ps[-2], ps[-1])
    return logits[0].double().log_softmax(-1)


def measure(seed):
    start = time.monotonic()
    ps, m, v, g, raw, z = initial(seed)
    d = sum(p.numel() for p in ps)
    assert d == 1096128 and s.positions()[0] == 36
    gen = torch.Generator().manual_seed(900000000 + seed)
    randoms = torch.empty(1, 2, d).normal_(generator=gen)
    def repeat(xs):
        return [x.expand(12, *x.shape[1:]) for x in xs]
    cs, diag = correction(repeat(g), repeat(raw), z.expand(12), randoms)
    base = {arm: flat([x[i] for x in cs]) for i, arm in enumerate(ARMS)}
    del cs
    assert (base["reverse"] == -base["M"]).all()
    assert (base["sign"].abs() == base["M"].abs()).all()
    assert (base["floor"] == base["M"] * int(z.item() < 0)).all()

    types, blocks, nblocks = labels(ps)
    key = types == NAMES.index("k_b")
    assert key.sum() == s.D*s.W and nblocks == 16*s.D + 5
    sigma = (flat(v) / (1-.999**36)).sqrt()
    bins = torch.empty(d, dtype=torch.long)
    bins[sigma.argsort(stable=True)] = torch.arange(d) * 10 // d
    r, noise = base["M"], base["noise"]
    rho = norm(r)
    def renorm(x):
        return x * (rho / norm(x))
    def match(ids, count):
        by = lambda x: grouped_sq(x, ids, count)
        mult = (by(r) / by(noise).clamp_min(1e-40)).sqrt()
        return noise * mult.float()[ids]
    base.update(
        no_key=renorm(noise.masked_fill(key, 0)),
        no_low=renorm(noise.masked_fill(bins == 0, 0)),
        by_layer_type=match(blocks, nblocks),
        by_v=match(bins, 10),
    )
    # One shared new probe, never used for computing any correction.
    probe = torch.randint(s.V, (1, 64, s.T),
                          generator=torch.Generator().manual_seed(seed*100003 + 3_000_000))
    targets = probe.flip(-1).reshape(-1, 1)
    def endpoint(c):
        new_ps = [x.clone() for x in ps]
        update(new_ps, [x.clone() for x in m], [x.clone() for x in v],
               reshape(flat(g) + c, ps), 37)
        return flat(new_ps)
    gs = endpoint(base["GS"])
    pred = forward(reshape(gs, ps), probe)
    result = {}
    def partition(x, ids, n):
        return (grouped_sq(x, ids, n) / x.double().square().sum().clamp_min(1e-40)).tolist()
    def evaluate(name, end, c=None):
        delta = end - gs
        lp = forward(reshape(end, ps), probe)
        diff = pred - lp
        result[name] = row = {
            "D": norm(delta),
            "loss_change": diff.gather(1, targets).mean().item(),
            "KL": (pred.exp()*diff).sum(1).mean().item(),
            "max_logp_change": diff.abs().max().item(),
        }
        if c is not None:
            row["length"] = norm(c)
            if name not in ("floor", "GS"):
                assert abs(row["length"] / rho - 1) < 5e-5
        if name in ("M", "noise", "sign", "reverse"):
            row.update(param_by_type=partition(delta, types, len(NAMES)),
                       grad_by_type=partition(c, types, len(NAMES)),
                       param_by_v=partition(delta, bins, 10),
                       grad_by_v=partition(c, bins, 10))
        return delta
    for name, c in base.items():
        delta = evaluate(name, endpoint(c), c)
        if name == "noise":
            dn = delta
    dm = result["M"]["D"]
    evaluate("post_noise", gs + dn * (dm / norm(dn)))
    evaluate("post_iso", gs + noise * (dm / norm(noise)))
    evaluate("post_key_only", gs + dn.masked_fill(~key, 0))
    for name in ("post_noise", "post_iso"):
        assert abs(result[name]["D"] / dm - 1) < 1e-4
    assert result["GS"]["D"] == 0 and result["GS"]["KL"] == 0
    return dict(seed=seed, torch=torch.__version__, dim=d, log_M=z.item(), clip=diag[1, -1].item(),
                task_norm=norm(flat(g)), gs_loss=-pred.gather(1, targets).mean().item(),
                sigma_median=sigma.median().item(), sigma_key=sigma[key].median().item(),
                sigma_q10=sigma[bins == 0].max().item(), sigma_zero=(sigma==0).sum().item(),
                by_type=NAMES, rows=result, seconds=round(time.monotonic()-start, 3))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    lo, hi = map(int, sys.argv[1:]) if len(sys.argv) > 1 else (1301, 1324)
    for seed in range(lo, hi+1):
        print(json.dumps(measure(seed), allow_nan=False, separators=(",", ":")), flush=True)
