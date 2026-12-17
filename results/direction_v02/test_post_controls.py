"""Independent CPU reference tests for post_controls.post_step.

Run with python -B test_post_controls.py. No CUDA, checkpoint, or data files.
All 17 parameter groups are small synthetic tensors. For the reference,
each lane is evaluated separately in FP64 using explicit neighbor weights.
"""

import os
import sys
import unittest
from copy import deepcopy
from math import prod

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

import torch

from post_controls import POST_ARMS, POST_DIAG, post_step


ARMS = ("GS", "M", "post_M", "post_noise", "post_sign", "post_reverse")
SHAPES = [(3, 4), (2, 4)] + [(4, 2, 3)] * 12 + [(1, 4), (1, 4), (4, 3)]
PROJECTIONS = {4, 5, 6, 7, 10, 11, 12, 13}


def flat(tensors):
    return torch.cat([x.flatten(1) for x in tensors], dim=1)


def sample(shared=False, dtype=torch.float64):
    rng = torch.Generator(device="cpu").manual_seed(17017)

    def make():
        p = [torch.randn(2 if shared else 12, *shape, dtype=dtype, generator=rng)
             for shape in SHAPES]
        return [x.repeat_interleave(6, 0) for x in p] if shared else p

    case = dict(ps=[x*.01 for x in make()], grads=make(), m=[x*.05 for x in make()],
                v=[.001+.01*x.square() for x in make()], raw=make(),
                times=torch.tensor([1-.9**37, 1-.999**37], dtype=dtype),
                lm=torch.arange(12, dtype=dtype)/10-1,
                randoms=torch.randn(2, 2, sum(map(prod, SHAPES)), dtype=dtype, generator=rng))
    # Different scales per seed test both sides of the pre-Adam 5% threshold.
    for x in case["raw"]:
        x[6:] *= .012
    return case


def reference(case, event):
    """Out-of-place scalar-lane AdamW, direct GS stencil and one global L2 cap."""
    params, grad, old_m, old_v, raw = [
        flat(case[k]).double() for k in ("ps", "grads", "m", "v", "raw")]
    widths = [x[0].numel() for x in case["ps"]]
    t1, t2 = case["times"].tolist()

    def smooth(x):
        parts = []
        for j, group in enumerate(torch.split(x, widths)):
            if j not in PROJECTIONS:
                parts.append(group)
                continue
            a = group.view(SHAPES[j])
            out = torch.stack([.9*a[0]+.1*a[1], .1*a[0]+.8*a[1]+.1*a[2],
                               .1*a[1]+.8*a[2]+.1*a[3], .1*a[2]+.9*a[3]])
            parts.append(out.flatten())
        return torch.cat(parts)

    def update(i, x):
        m = .9*old_m[i] + .1*x
        v = .999*old_v[i] + .001*x.square()
        u = (m / t1) / (torch.sqrt(v/t2) + 1e-8)
        p = (1 - .002*.01)*params[i] - .002*smooth(u)
        return p, m, v

    q = [r*min(1., .05*float(g.norm()) / max(1e-12, float(r.norm())))
         for g, r in zip(grad, raw)]
    states = [update(i, g+q[i] if event and i%6 == 1 else g) for i, g in enumerate(grad)]
    p, m, v = [torch.stack(group) for group in zip(*states)]
    if not event:
        return p, m, v, None
    diagnostics = []
    for seed in range(2):
        i = 6*seed + 2
        d = update(i, grad[i]+q[i])[0] - p[i]
        noise, signs = case["randoms"][seed].double()
        target = torch.stack([d, noise/noise.norm()*d.norm(), torch.where(signs>0, d, -d), -d])
        old = p[i:i+4].clone()
        p[i:i+4] = old + target
        written = p[i:i+4] - old
        lengths = written.norm(dim=1)
        angles = [x.dot(d) / max(1e-30, float(x.norm()*d.norm())) for x in written]
        diagnostics.append([*case["lm"][i-1:i+1], q[i-1].norm(), q[i].norm(), d.norm(),
                            *lengths, *angles])
    return p, m, v, torch.tensor(diagnostics, dtype=torch.float64)


def run(case, event=True):
    inputs = case if event else {k: case[k] for k in ("ps", "grads", "m", "v", "times")}
    diag = post_step(**inputs)
    return flat(case["ps"]), flat(case["m"]), flat(case["v"]), diag


class PostStepTests(unittest.TestCase):
    def assert_reference(self, case, event=True):
        saved = deepcopy(case)
        expected = reference(saved, event)
        got = run(case, event)
        for x, y in zip(got, expected):
            if y is None:
                self.assertIsNone(x)
            else:
                torch.testing.assert_close(x, y, rtol=2e-10, atol=2e-12)
        for k in ("grads", "raw", "randoms", "lm", "times"):
            torch.testing.assert_close(saved[k], case[k], rtol=0, atol=0)
        return got

    def test_plain_and_persistent_moments(self):
        case = sample()
        self.assert_reference(case, False)
        case["times"] = torch.tensor([1-.9**38, 1-.999**38], dtype=torch.float64)
        self.assert_reference(case)
        case["times"] = torch.tensor([1-.9**39, 1-.999**39], dtype=torch.float64)
        self.assert_reference(case, False)

    def test_shared_first_step_and_different_moment_histories(self):
        case = sample(shared=True)
        p, m, v, diag = self.assert_reference(case)
        torch.testing.assert_close(p[1::6], p[2::6], rtol=0, atol=1e-16)
        for moment in (m, v):
            for j in range(2, 6):
                self.assertTrue(torch.equal(moment[0::6], moment[j::6]))
            self.assertFalse(torch.equal(moment[1::6], moment[2::6]))
        self.assertTrue(torch.all(diag[:, 4] > 0))
        self.assertTrue(torch.all(diag[:, 9] > .999999))
        self.assertTrue(torch.all(diag[:, 12] < -.999999))

    def test_diverged_states_global_clip_and_diagnostics(self):
        self.assertEqual(tuple(POST_ARMS), ARMS)
        self.assertEqual(POST_DIAG, ["log_M_original", "log_M_post", "pre_M", "pre_post",
                         "target", "post_M", "post_noise", "post_sign", "post_reverse",
                         "cos_M", "cos_noise", "cos_sign", "cos_reverse"])
        case = sample()
        _, _, _, diag = self.assert_reference(case)
        self.assertAlmostEqual(float(diag[0, 3]), .05 * float(flat(case["grads"])[2].norm()))
        self.assertAlmostEqual(float(diag[1, 3]), float(flat(case["raw"])[8].norm()))

    def test_zero_displacement(self):
        for source in ("raw", "grads"):
            case = sample()
            for x in case[source]:
                x.zero_()
            p, m, v, diag = self.assert_reference(case)
            self.assertTrue(torch.equal(diag[:, 2:], torch.zeros_like(diag[:, 2:])))

    def test_only_reference_displacement_is_shared(self):
        baseline = sample()
        a = run(deepcopy(baseline))
        # The unused raw gradients must not change any branch.
        alt = deepcopy(baseline)
        for x in alt["raw"]:
            x[[0, 3, 4, 5, 6, 9, 10, 11]] *= -5
        for x, y in zip(a, run(alt)):
            self.assertTrue(torch.equal(x, y))
        # Removing seed 0's post_M gradient changes only its four post positions.
        alt = deepcopy(baseline)
        for x in alt["raw"]:
            x[2].zero_()
        b = run(alt)
        self.assertEqual((a[0]!=b[0]).any(1).nonzero().flatten().tolist(), [2, 3, 4, 5])
        self.assertTrue(torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
        self.assertTrue(torch.equal(a[3][1], b[3][1]))
        # Perturb just one seed's noise or sign draws. No writing into moments.
        for channel, lane in ((0, 9), (1, 10)):
            alt = deepcopy(baseline)
            alt["randoms"][1, channel].neg_()
            b = run(alt)
            self.assertEqual((a[0]!=b[0]).any(1).nonzero().flatten().tolist(), [lane])
            self.assertTrue(torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
            self.assertTrue(torch.equal(a[3][0], b[3][0]))

    def test_float32_written_lengths_and_directions(self):
        case = sample(dtype=torch.float32)
        expected = reference(case, True)
        gs = run(deepcopy(case), event=False)[0]
        p, m, v, diag = run(case)
        for x, ref in zip((p, m, v), expected):
            torch.testing.assert_close(x.double(), ref, rtol=2e-6, atol=3e-8)
        # Use actual FP32 differences as measured against the same GS starting state.
        for j in range(2):
            i = 6*j+2
            diff = (p[i:i+4] - gs[i:i+4]).double()
            lengths = diff.norm(dim=1)
            cos = (diff @ diff[0]) / (lengths*lengths[0])
            torch.testing.assert_close(diag[j, 5:9], lengths, rtol=2e-6, atol=1e-12)
            torch.testing.assert_close(diag[j, 9:], cos, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(lengths, diag[j, 4].expand(4), rtol=2e-4, atol=1e-9)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(sys.executable, torch.__version__, "CPU", flush=True)
    unittest.main(verbosity=2)
