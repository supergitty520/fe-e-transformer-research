"""Independently verify v0.2 headline results from per-seed records. Read-only."""
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean, median, quantiles

ROOT = Path(__file__).resolve().parents[1] / "results" / "direction_v02"
MAIN = "GS M noise sign reverse floor".split()
POST = "GS M post_M post_noise post_sign post_reverse".split()


def check(ok, label):
    if not ok:
        raise ValueError(f"Release check failed: {label}")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def panel(name, condition, seeds, arms, expected):
    rows = [r for r in read(name) if r.get("condition", "pilot") == condition]
    keyed = {(int(r["seed"]), r["arm"]): r for r in rows}
    check(len(keyed) == len(rows) == len(seeds) * len(arms), f"{name} panel size")
    data = {a: [keyed[s, a] for s in seeds] for a in arms}
    for r in rows:
        t = int(r["T99"] or 4096)
        check(t == int(r["capped"]) and 96 <= t <= 4096 and t % 32 == 0, "T99")
    check([sum(bool(r["T99"]) for r in data[a]) for a in arms] == expected, f"{name} hits")
    return data


def paired(left, right):
    # Cell order: both, left only, right only, neither. A step-4096 hit is a hit.
    pairs = [(bool(x["T99"]), bool(y["T99"])) for x, y in zip(left, right)]
    cells = tuple(pairs.count(z) for z in [(1, 1), (1, 0), (0, 1), (0, 0)])
    _, b, c, _ = cells
    tail = sum(math.comb(b + c, i) for i in range(min(b, c) + 1))
    return cells, min(1.0, 2 * tail / 2 ** (b + c)), [x - y for x, y in pairs]


def study(groups, post=False):
    stats = "stats_post" if post else "stats4"
    rows = read(f"tables/{stats}/comparisons.csv")
    seen, family = set(), []
    targets = {"mid": (43, 5, 12, 4)} if post else {"mid": (69, 11, 8, 8), "clean": (75, 8, 7, 6)}
    for r in rows:
        cond, a, b = key = r["condition"], r["a"], r["b"]
        check(key not in seen, key)
        seen.add(key)
        data = groups[cond]
        cells, p, diff = paired(data[a], data[b])
        check(cells == tuple(int(r[k]) for k in ("n11", "n10", "n01", "n00")), key)
        check(p == float(r["mcnemar_p"]) and mean(diff) == float(r["hit_delta"]), key)
        if post or key != ("mid", "M", "noise"):
            family.append((p, float(r["holm_p"]), key))
        if (a, b) != (("post_M", "post_noise") if post else ("M", "noise")):
            continue
        check(cells == targets.pop(cond), key)
        n, rng = len(diff), random.Random(20261217)
        draws = [sum(rng.choices(diff, k=n)) / n for _ in range(10000)]
        ci = quantiles(draws, n=40, method="inclusive")[::38]
        check(ci == [float(r["hit_delta_lo"]), float(r["hit_delta_hi"])], key)
        print(f"{cond} {a} vs {b} {cells}  delta={mean(diff):+.3%} "
              f"95% CI [{ci[0]:+.3%}, {ci[1]:+.3%}]  exact p={p:.6f}")
    check(not targets and len(family) == (6 if post else 15), stats)
    adjusted = 0.0
    for rank, (p, stored, key) in enumerate(sorted(family)):
        adjusted = min(1.0, max(adjusted, p * (len(family) - rank)))
        check(adjusted == stored, f"Holm {key}")
        if key[1:] == ("post_M", "post_noise"):
            print(f"Post Holm p={adjusted:.6f}")


def pilots():
    arms = "GS M_early M reverse FE_E input".split()
    d = panel("pilot/by_arm.csv", "pilot", range(901, 933), arms, [20, 27, 24, 22, 24, 23])
    cells, p, _ = paired(d["M_early"], d["GS"])
    delta = mean(int(x["capped"]) - int(y["capped"]) for x, y in zip(d["M_early"], d["GS"]))
    check(cells == (18, 9, 2, 3) and delta == -299, "pilot")
    print(f"Pilot early M vs GS {cells}  capped delta={delta}  exact p={p:.6f}")
    obs = read("pilot/observer.csv")
    check(sorted(int(r["seed"]) for r in obs) == list(range(701, 749)), "observer seeds")
    base = {r["seed"] for r in obs if r["base_T99"]}
    late = {r["seed"] for r in obs if r["late_T99"]}
    check((len(base), len(late)) == (43, 39), "observer hits")
    for field, cutoff, hits in [("coverage", 0.05, 4), ("loss640", 3.40, 5)]:
        flags = {r["seed"] for r in obs if float(r[field]) > cutoff}
        gated = (base - flags) | (late & flags)
        check((len(flags), len(flags - base), len(gated)) == (8, hits, 43), field)
    print("Observer: 8 flags each, failures detected 4/5 vs 5/5, gated hits 43/48 each")


def mechanism(mid):
    ratios = [median(float(x["first_norm"]) / float(y["first_norm"])
                     for x, y in zip(mid[a], mid["M"])) for a in ("noise", "sign")]
    check([round(v, 3) for v in ratios] == [69.637, 0.994], "GPU displacement")
    print(f"GPU first displacement ratios noise/M={ratios[0]:.3f} sign/M={ratios[1]:.3f}")
    with (ROOT / "cpu_mechanism/seeds.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    check(sorted(r["seed"] for r in records) == list(range(1301, 1325)), "CPU seeds")
    d = [r["rows"] for r in records]
    displacement = median(x["noise"]["D"] / x["M"]["D"] for x in d)
    kl = [x["M"]["KL"] / x["noise"]["KL"] for x in d]
    qk = median(sum(r["rows"]["noise"]["param_by_type"][r["by_type"].index(k)]
                    for k in ("q_w", "k_w")) for r in records)
    check((round(displacement, 2), round(qk, 4)) == (75.87, 0.9545), "CPU displacement")
    check(round(median(kl), 2) == 2530.43 and min(kl) > 1, "CPU KL")
    check(sum(x["M"]["loss_change"] < 0 for x in d) == 10, "CPU loss")
    print(f"CPU noise/M={displacement:.2f} QK share={qk:.2%} KL M/noise={median(kl):.2f} (24/24 > 1)")



def field_checks():
    """Verify Table A values, mass bounds and the log-ratio identity."""
    rows = read("pilot/factorial.csv")
    values = {(int(r["seed"]), r["arm"]): float(r["loss200"]) for r in rows}
    check(len(values) == len(rows) == 160, "factorial table size")
    for a, b, expected in [
        ("0", "M", (3.10194, 3.04442)), ("S", "MS", (3.14235, 3.02238)),
        ("H", "MH", (3.14408, 3.03179)), ("SH", "MSH", (3.13595, 3.02178))
    ]:
        pairs = [(values[i, a], values[i, b]) for i in range(201, 221)]
        check(all(left > right for left, right in pairs), "factorial sign " + b)
        check(tuple(round(mean(x), 5) for x in zip(*pairs)) == expected, "factorial loss " + b)
    log = ROOT.parent / "mlx_d128_s47_fee_dose_noise_acc99_eval8/run_20260806_005130/logs/concentration_gsf_q03_seed47.jsonl"
    eps = 1e-12
    with log.open(encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r.get("step") in (0, 1731)]
    check(len(rows) == 2 and rows[1]["planned_intervention"], "MLX example")
    m0, m = [r["mass_energy"] for r in rows]
    w0, w = [r["mass_energy"] + r["stiffness_raw"]/6 for r in rows]
    r0, r = [u["stiffness_raw"]/(u["mass_energy"] + eps) for u in rows]
    check(round(m/m0, 4) == .8804 and round(w/w0, 4) == 1.2013, "anchor signs")
    z = math.log((m+eps)/(m0+eps))
    check(math.isclose(z, math.log((w+eps)/(w0+eps))-math.log((6+r)/(6+r0))), "log identity")
    for a in range(-5, 6):
        for b in range(-5, 6):
            mass = (a*a + a*b + b*b)/3
            stiff, trap = (b-a)**2, (a*a+b*b)/2
            check(math.isclose(mass, trap-stiff/6), "element mass")
            check(max(a*a, b*b) <= 4*mass and stiff <= 12*mass, "unit-grid bounds")
    print("Factorial contrasts, archived MLX example and field identities verified.")


if __name__ == "__main__":
    mid = panel("tables/by_arm.csv", "mid", range(1101, 1197), MAIN, [76, 80, 77, 73, 77, 80])
    clean = panel("tables/by_arm.csv", "clean", range(1101, 1197), MAIN, [75, 83, 82, 79, 85, 83])
    post = panel("tables/post_by_arm.csv", "mid", range(1401, 1465), POST, [51, 52, 48, 55, 46, 52])
    study({"mid": mid, "clean": clean})
    study({"mid": post}, post=True)
    pilots()
    field_checks()
    mechanism(mid)
    print("v0.2 release checks passed.")
