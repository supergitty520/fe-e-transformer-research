"""CPU-only synthetic checks for DIRECTION.md. Run python3 -B check_direction.py.

Eight coordinates stand for a single projection component across eight blocks.
The scalar proxy M(theta)=||theta||² only supplies an explicit test gradient.
No experiment logs, model files or external packages are used.
"""

from itertools import product
from math import fsum, isclose, log, sqrt
from random import Random
from statistics import fmean


def dot(x, y):
    return fsum(a * b for a, b in zip(x, y))


def norm(x):
    return sqrt(dot(x, x))


def scale(x, a):
    return [a * t for t in x]


def cosine(x, y):
    return dot(x, y) / (norm(x) * norm(y))


def correction(theta, g, reference, floor=False):
    mass = dot(theta, theta)
    z = log((mass + 1e-12) / (reference + 1e-12))
    if floor:
        z = min(z, 0.)
    raw = scale(theta, .08 * z / (mass + 1e-12))
    return scale(raw, min(1., .05 * norm(g) / max(norm(raw), 1e-12)))


def direction(g, delta):
    """Bias-corrected Adam and symmetric GS after 36 identical historical g."""
    u = []
    for a, b in zip(g, delta):
        x = a + b
        m = (.9 * (1 - .9**36) * a + .1 * x) / (1 - .9**37)
        v = (.999 * (1 - .999**36) * a*a + .001 * x*x) / (1 - .999**37)
        u.append(m / (sqrt(v) + 1e-8))
    return [a + .1 * sum(u[j] - a for j in (i-1, i+1) if 0 <= j < len(u))
            for i, a in enumerate(u)]


def main():
    g = [.004, .012, .003, .05, -.1, .4, .7, -.4]
    u = [4., -2., 1., .5, -.25, .2, .1, .05]
    theta = scale(u, -1/norm(u))
    r = correction(theta, g, 4.)
    rho, d = norm(r), len(g)
    assert isclose(rho, .05 * norm(g))
    assert correction(theta, g, 4., floor=True) == r
    assert norm(correction(theta, g, .25, floor=True)) == 0
    assert isclose(cosine(correction(theta, g, .25), r), -1.)
    baseline = direction(g, [0.] * d)

    def extra(delta):
        # At the identical starting point, decoupled weight decay cancels.
        return [.002 * (x - y) for x, y in zip(baseline, direction(g, delta))]

    direct, reverse = extra(r), extra(scale(r, -1))
    assert cosine(direct, reverse) > 0
    print(f"rho={rho:.9f}  ||D(r)||={norm(direct):.9f}  ||D(-r)||={norm(reverse):.9f}"
          f"  cos(D(r),D(-r))={cosine(direct, reverse):.9f}")

    # Enumerate all coordinate signs. This is an exact finite average.
    signs = [[a * b for a, b in zip(r, s)] for s in product((-1, 1), repeat=d)]
    assert all(norm(x) == rho for x in signs)
    angular = [cosine(r, x) for x in signs]
    variance = fsum((a/rho)**4 for a in r)
    assert abs(fmean(angular)) < 1e-12
    assert isclose(fmean(x*x for x in angular), variance)
    mean_extra = [fmean(y) for y in zip(*(extra(x) for x in signs))]
    assert norm(mean_extra) > 0
    print(f"sign: E[cos²]={variance:.9f}  d_eff={1/variance:.6f}"
          f"  ||E[D]||={norm(mean_extra):.9f}")

    # Monte Carlo check for isotropic directions. The identity is 1/d exactly.
    rng = Random(20261217)
    angular = []
    for _ in range(20_000):
        z = [rng.gauss(0, 1) for _ in r]
        x = scale(z, rho/norm(z))
        assert isclose(norm(x), rho)
        angular.append(cosine(r, x))
    second = fmean(v*v for v in angular)
    assert abs(fmean(angular)) < .02 and abs(second - 1/d) < .01
    print(f"noise: mean(cos²)={second:.9f}  theory={1/d:.9f}")


if __name__ == "__main__":
    main()
