"""Small deterministic CPU checks for the six FE-E directions. No model files."""
import math
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
os.environ["FEE_RUN"] = "repeat"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F
import controls
import scale as s
import aligned

EPS = 1e-12
ARMS = ("GS", "M", "noise", "sign", "reverse", "floor")
A = len(ARMS)


def check(ok, reason):
    if not ok:
        raise AssertionError(reason)


def relative(x, ref):
    err = float((x.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-30))
    check(math.isfinite(err), "Nonfinite discrepancy")
    return err


def flat(xs):
    return torch.cat([x.detach().flatten(1) for x in xs], dim=1)


def single(params, tokens, scales, anchor, floor=False, derivative=True):
    """Independent scalar-lane FP64 forward and element-by-element integral."""
    emb, pos, *blocks, ln_w, ln_b, out = params
    x = F.embedding(tokens, emb) + pos
    states = [x]
    for scale, block in zip(scales, zip(*blocks)):
        a, b, q, r, o, bias, c, d, u, v, y, z = block
        h = F.layer_norm(x, (s.W,)) * a + b
        qkv = (h @ q + r).reshape(s.B, s.T, 3, s.H, -1)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        att = (query @ key.transpose(-2, -1) / math.sqrt(s.W // s.H)).softmax(-1)
        mix = (att @ value).transpose(1, 2).reshape_as(x)
        h = x + (mix @ o + bias)
        h2 = F.layer_norm(h, (s.W,)) * c + d
        candidate = h + (F.gelu(h2 @ u + v) @ y + z)
        x = x + scale * (candidate - x)
        states.append(x)
    logits = (F.layer_norm(x, (s.W,)) * ln_w + ln_b) @ out
    loss = F.cross_entropy(logits.flatten(0, 1), tokens.flip(-1).flatten())
    adj = torch.autograd.grad(loss, states, create_graph=derivative)
    mass = sum((a*a + a*b + b*b).mean() / 3 for a, b in zip(adj, adj[1:]))
    log_ratio = (mass + EPS).log() - (anchor + EPS).log()
    penalty = 0.02 * ((-log_ratio).relu() if floor else log_ratio).square()
    if not derivative:
        return float(penalty)
    gt = torch.autograd.grad(loss, params, retain_graph=True)
    gm = torch.autograd.grad(penalty, params)
    return loss.detach(), mass.detach(), gt, gm


def finite_difference(params, tokens, scales, anchor, gm):
    """Recompute adjoints at both endpoints with the same frozen anchor."""
    magnitude = torch.cat([x.flatten() for x in gm]).norm()
    direction = [x / magnitude for x in gm]
    step = 1e-6
    def evaluate(sign):
        shifted = [(x.detach() + sign * step * v).requires_grad_()
                   for x, v in zip(params, direction)]
        return single(shifted, tokens, scales, anchor, derivative=False)
    diff = (evaluate(1) - evaluate(-1)) / (2 * step)
    return abs(diff / float(magnitude) - 1)


def reference(seed):
    """Test different states per lane, including a nonconstant depth profile."""
    generator = torch.Generator().manual_seed(seed)
    ps = [torch.stack(group).requires_grad_() for group in
          zip(*(s.initialize(seed + i) for i in range(A)))]
    tok = torch.randint(s.V, (A, s.B, s.T), generator=generator)
    scales = torch.ones(A, s.D, 1, 1)
    scales[1::2] = 11/14
    scales[1::2, (s.D-s.D//8)//2:(s.D-s.D//8)//2+s.D//8] = 2.5
    loss, _, states = s.network(ps, tok, scales)
    gradients = torch.autograd.grad(loss.sum(), states + ps, create_graph=True)
    mass = aligned.aligned_moments(gradients[:s.D+1])[0]
    task = gradients[s.D+1:]
    anchor = mass.detach() * torch.tensor([2., .25, 3., .5, 1.5, 4.])
    log_ratio = ((mass + EPS) / (anchor + EPS)).log()
    gm = torch.autograd.grad(.02 * log_ratio.square().sum(), ps, retain_graph=True)
    gf = torch.autograd.grad(.02 * (-log_ratio).relu().square().sum(), ps)
    task, gm, gf = map(flat, (task, gm, gf))
    maxima = dict(loss=0., mass=0., task=0., mass_grad=0., floor_grad=0., fd=0.)
    for i in range(A):
        p = [x[i].detach().double().requires_grad_() for x in ps]
        args = (p, tok[i], scales[i].double(), anchor[i].double())
        l, m, t, g = single(*args)
        f = single(*args, floor=True)[-1]
        for name, batched, single_value in [
            ("loss", loss[i].detach(), l), ("mass", mass[i].detach(), m),
            ("task", task[i], torch.cat([x.flatten() for x in t])),
            ("mass_grad", gm[i], torch.cat([x.flatten() for x in g])),
            ("floor_grad", gf[i], torch.cat([x.flatten() for x in f])),
        ]:
            maxima[name] = max(maxima[name], relative(batched, single_value))
        if i < 2:
            maxima["fd"] = max(maxima["fd"], finite_difference(*args, g))
    check(max(maxima.values()) < 2e-4 and maxima["fd"] < 1e-6, str(maxima))
    print("FP32 vs individual FP64 and central difference", maxima)
    return ps, tok


def directions(ps, tok):
    """Check the production function with shared and diverged model states."""
    s.N = 4 * A
    # Block 1: one starting model repeated. Block 2: six different models.
    idx = [0] * (2*A) + list(range(A)) * 2
    params = [x.detach()[idx].requires_grad_() for x in ps]
    profile = torch.ones(s.N, s.D, 1, 1).reshape(2, 2, A, s.D, 1, 1)
    profile[:, 0] = 11/14
    left = (s.D - s.D//8)//2
    profile[:, 0, :, left:left+s.D//8] = 2.5
    loss, _, states = s.network(params, tok[idx], profile.flatten(0, 2))
    all_g = torch.autograd.grad(loss.sum(), states + params, create_graph=True)
    grads = all_g[s.D+1:]
    mass = aligned.aligned_moments(all_g[:s.D+1])[0]
    # Below, above, near (nonzero but not clipped), exactly at the anchor.
    anchors = mass.detach() * torch.tensor([4., .25, 1.0001, 1.]).repeat_interleave(A)
    z = ((mass + EPS) / (anchors + EPS)).log()
    raw = torch.autograd.grad(.02 * z.square().sum(), params)
    g, r = flat(grads).double(), flat(raw).double()
    gen = torch.Generator().manual_seed(57001)
    rnd = torch.randn(2, 2, g.size(1), generator=gen)
    result, diagnostics = controls.correction(grads, raw, z.detach(), rnd)
    applied = flat(result).double()
    check(tuple(controls.ARMS) == ARMS and list(controls.CONDITIONS) == ["mid", "clean"],
          "Arm/condition order changed")
    check(torch.isfinite(diagnostics).all() and torch.isfinite(applied).all(), "Nonfinite result")
    errs = []
    for i, (task, raw_i, got) in enumerate(zip(g, r, applied)):
        j, arm = i // (2*A), ARMS[i % A]
        clip = min(1., .05 * task.norm().item() / max(raw_i.norm().item(), EPS))
        u = raw_i * clip
        if i < 2*A:
            check(clip < 1, "Expected binding cap")
        elif i < 3*A:
            check(clip == 1 and u.norm() > 0, "Expected small uncapped correction")
        else:
            check(u.norm() == 0, "Expected exact anchor")
        if arm == "GS" or (arm == "floor" and z[i] >= 0):
            expected = torch.zeros_like(u)
        elif arm == "reverse":
            expected = -u
        elif arm == "noise":
            noise = rnd[j, 0].double()
            expected = (noise / noise.norm()) * u.norm()
        elif arm == "sign":
            expected = torch.where(rnd[j, 1] > 0, u, -u)
        else:
            expected = u
        errs.append(relative(got, expected))
        check(got.norm() <= .050001 * task.norm(), "Norm limit")
        report = torch.tensor([z[i].item(), task.norm(), raw_i.norm(), u.norm(),
                               got.norm(), got.dot(raw_i), got.dot(task), clip], dtype=torch.double)
        torch.testing.assert_close(diagnostics[i].double(), report, rtol=5e-5, atol=2e-8)
    check(max(errs) < 5e-6, str(errs))
    # Changing one lane's correction must not affect any other lane.
    alternative = [x.clone() for x in raw]
    for x in alternative:
        x[2*A+2] *= 2
    changed, _ = controls.correction(grads, alternative, z.detach(), rnd)
    changed_rows = (flat(changed) != flat(result)).any(1).nonzero().flatten().tolist()
    check(changed_rows == [2*A+2], "Unexpected coupling between lanes")
    print("Six-arm checks", dict(lanes=s.N, parameters=g.size(1),
                                  max_relative_error=max(errs), changed_rows=changed_rows))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    s.device = "cpu"
    s.N = A
    s.D = aligned.D = 8
    print("PyTorch", torch.__version__, "CPU, threads", torch.get_num_threads())
    ps, tok = reference(44001)
    directions(ps, tok)
    print("PASS")


if __name__ == "__main__":
    main()
