"""Post hoc Q/K ablations. Replay the same seeds; never pool as new observations."""
import json
import sys

sys.dont_write_bytecode = True
from measure import (initial, flat, correction, ARMS, labels, NAMES, SMOOTH,
                     norm, reshape, grouped_sq, forward, update, s, torch)


def replay(record):
    seed, d = record["seed"], record["dim"]
    ps, m, v, g, raw, log_M = initial(seed)
    gen = torch.Generator().manual_seed(900000000 + seed)
    draws = torch.empty(1, 2, d).normal_(generator=gen)
    def repeat(xs):
        return [x.expand(12, *x.shape[1:]) for x in xs]
    cs, _ = correction(repeat(g), repeat(raw), log_M.expand(12), draws)
    r, z = [flat([x[ARMS.index(k)] for x in cs]) for k in ("M", "noise")]
    del cs
    types, _, _ = labels(ps)
    qk = (types == NAMES.index("q_w")) | (types == NAMES.index("k_w"))
    qkb = qk | (types == NAMES.index("q_b")) | (types == NAMES.index("k_b"))
    assert qk.sum() == 2*s.D*s.W*s.W
    sigma = (flat(v)/(1-.999**36)).sqrt()
    def linear_norm(x):
        # Adam first moment difference is a common scalar times the correction.
        # Remove only the denominator and keep the exact GS stencil.
        groups = reshape(x.clone(), ps)
        for j in SMOOTH:
            y = groups[j]
            h = y.diff(dim=1)
            y[:, :-1].add_(h, alpha=.1)
            y[:, 1:].sub_(h, alpha=.1)
        return norm(flat(groups))
    def endpoint(x):
        new = [p.clone() for p in ps]
        update(new, [a.clone() for a in m], [b.clone() for b in v],
               reshape(flat(g) + x, ps), 37)
        return flat(new)
    gs = endpoint(torch.zeros_like(z))
    dn = endpoint(z) - gs
    dm = endpoint(r) - gs
    for name, delta in (("M", dm), ("noise", dn)):
        assert abs(norm(delta) / record["rows"][name]["D"] - 1) < 1e-6
    probe = torch.randint(s.V, (1,64,s.T),
                          generator=torch.Generator().manual_seed(seed*100003 + 3_000_000))
    pred = forward(reshape(gs, ps), probe)
    def response(delta):
        diff = pred - forward(reshape(gs + delta, ps), probe)
        return dict(ratio=norm(delta)/norm(dm), KL=(pred.exp()*diff).sum(-1).mean().item(),
                    loss_change=diff.gather(1,probe.flip(-1).reshape(-1,1)).mean().item())
    def exclude(mask):
        x = z.masked_fill(mask, 0)
        return x * (norm(r) / norm(x))
    energies = lambda x: grouped_sq(x, types, len(NAMES))
    by_type = z * (energies(r) / energies(z)).sqrt().float()[types]
    groups = dict(no_qk=exclude(qk), no_qkb=exclude(qkb), by_type=by_type)
    rows = {}
    for name,x in groups.items():
        assert abs(norm(x) / norm(r) - 1) < 5e-6
        rows[name] = response(endpoint(x)-gs)
    rows["post_qk_only"] = response(dn.masked_fill(~qk, 0))
    return dict(seed=seed, linear_ratio=linear_norm(z)/linear_norm(r),
                sigma_qk=sigma[qk].median().item(), sigma_else=sigma[~qkb].median().item(),
                rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for line in sys.stdin:
        print(json.dumps(replay(json.loads(line)), allow_nan=False, separators=(",", ":")), flush=True)
