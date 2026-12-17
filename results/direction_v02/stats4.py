"""Paired seed-level analyses for PLAN.md. No dependencies beyond Python 3.9+."""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import statistics
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path

CONDITIONS = ("mid", "clean")
ARMS = ("GS", "M", "noise", "sign", "reverse", "floor")
PAIRS = (("M", "noise"), ("M", "sign"), ("M", "reverse"), ("M", "GS"),
         ("floor", "M"), ("noise", "GS"), ("sign", "GS"), ("floor", "GS"))
METRICS = ("hit", "t99_capped", "heldout_acc", "heldout_loss")
REQUIRED = {"seed", "condition", "arm", "T99", "capped", "heldout_acc", "heldout_loss"}
CAP, BOOTSTRAP, BOOTSTRAP_SEED = 4096, 10000, 20261217


@dataclass(frozen=True)
class Outcome:
    hit: int
    t99_capped: int
    heldout_acc: float
    heldout_loss: float


def mcnemar_exact(n10, n01):
    """Two-sided conditional p for discordant pairs; no discordance gives 1."""
    n = n10 + n01
    tail = sum(math.comb(n, k) for k in range(min(n10, n01) + 1))
    return min(1.0, (2 * tail) / (1 << n))


def holm(pvalues):
    """Return Holm-adjusted p values in the original order."""
    m = len(pvalues)
    adjusted = [None] * m
    previous = 0.0
    for rank, i in enumerate(sorted(range(m), key=pvalues.__getitem__)):
        previous = min(1.0, max(previous, (m - rank) * pvalues[i]))
        adjusted[i] = previous
    return adjusted


def _adjust(rows):
    secondary = [r for r in rows if r["role"] == "secondary"]
    assert len(secondary) == 15
    for row, p in zip(secondary, holm([r["mcnemar_p"] for r in secondary])):
        row["holm_p"] = p


def _integer(raw):
    x = float(raw)
    if not x.is_integer():
        raise ValueError(f"expected a finite integer, got {raw!r}")
    return int(x)


def _read(rows, cap, n_seeds, first_seed):
    panel = {}
    for number, row in enumerate(rows, 2):
        if None in row or not REQUIRED.issubset(row) or any(row[k] is None for k in REQUIRED - {"T99"}):
            raise ValueError(f"row {number}: missing required fields or extra cells")
        seed = _integer(row["seed"])
        c, arm = row["condition"], row["arm"]
        key = seed, c, arm
        if c not in CONDITIONS or arm not in ARMS or key in panel:
            raise ValueError(f"row {number}: duplicate or unexpected key {key}")
        hit = int(row["T99"] is not None and str(row["T99"]).strip() != "")
        time = _integer(row["T99"]) if hit else cap
        if not 1 <= time <= cap:
            raise ValueError(f"{key}: T99 out of range")
        # Some exporters use a flag here. T99 is authoritative even at exactly cap.
        capped = str(row["capped"]).strip().lower()
        if capped not in ("true", "false") and _integer(capped) not in (0, 1, time):
            raise ValueError(f"{key}: inconsistent capped T99")
        acc = float(row["heldout_acc"])
        loss = float(row["heldout_loss"])
        if not 0 <= acc <= 1 or not math.isfinite(loss) or loss < 0:
            raise ValueError(f"{key}: invalid heldout value")
        panel[key] = Outcome(hit, time, acc, loss)
    seeds = sorted({k[0] for k in panel})
    if len(seeds) < 2:
        raise ValueError("need at least two independent seeds")
    if n_seeds is not None and seeds != list(range(first_seed, first_seed + n_seeds)):
        raise ValueError("seed set differs from the specified consecutive panel")
    for s in seeds:
        for c in CONDITIONS:
            for arm in ARMS:
                if (s, c, arm) not in panel:
                    raise ValueError(f"incomplete panel: missing {(s, c, arm)}")
    return seeds, {(c, arm): [panel[s, c, arm] for s in seeds]
                   for c in CONDITIONS for arm in ARMS}


def _draws(n, times, rng_seed):
    # Each selection is applied to the whole seed cluster, including both conditions.
    rng = random.Random(rng_seed)
    return [itemgetter(*rng.choices(range(n), k=n)) for _ in range(times)]


def _interval(values, draws):
    if min(values) == max(values):
        return values[0], values[0]
    n = len(values)
    sample = [math.fsum(draw(values)) / n for draw in draws]
    cuts = statistics.quantiles(sample, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def _counts(cells):
    n11, n10, n01, n00 = cells
    n = sum(cells)
    return dict(n11=n11, n10=n10, n01=n01, n00=n00, hits_a=n11+n10, hits_b=n11+n01,
                hit_rate_a=(n11+n10)/n, hit_rate_b=(n11+n01)/n, discordant=n10+n01,
                mcnemar_p=mcnemar_exact(n10, n01), holm_p=None)


def _arm_summary(c, arm, group):
    hits = sorted(o.t99_capped for o in group if o.hit)
    n = len(group)
    k = (n - 1) // 2
    return dict(condition=c, arm=arm, n=n, hits=len(hits), hit_rate=len(hits)/n,
                mean_t99_capped=statistics.fmean(o.t99_capped for o in group),
                median_t99_capped=statistics.median(o.t99_capped for o in group),
                first_step_half_hit=hits[k] if len(hits) > k else None,
                mean_t99_hits=statistics.fmean(hits) if hits else None,
                median_t99_hits=statistics.median(hits) if hits else None,
                heldout_acc=statistics.fmean(o.heldout_acc for o in group),
                heldout_loss=statistics.fmean(o.heldout_loss for o in group))


def _deltas(left, right):
    return {m: [getattr(a, m) - getattr(b, m) for a, b in zip(left, right)]
            for m in METRICS}


def _table(seeds, draws, dropped, condition, pair, effects, groups=None):
    a, b = pair
    role = "interaction" if groups is None else (
        "primary" if condition == "mid" and pair == PAIRS[0] else "secondary")
    meta = dict(condition=condition, a=a, b=b, role=role)
    n = len(seeds)
    row = dict(**meta, n=n)
    loo = [dict(**meta, n=n-1, omitted_seed=s) for s in seeds]
    if groups is not None:
        left, right = groups
        # Index order is 11 (both), 10 (A only), 01 (B only), 00 (neither).
        ids = [3 - 2 * x.hit - y.hit for x, y in zip(left, right)]
        cells = [ids.count(i) for i in range(4)]
        row.update(_counts(cells))
        for result, i in zip(loo, ids):
            subset = cells.copy()
            subset[i] -= 1
            result.update(_counts(subset))
        both = [v for v, i in zip(effects["t99_capped"], ids) if i == 0]
        row["t99_both_hit_delta"] = statistics.fmean(both) if both else None
        for m in METRICS[1:]:
            for key, group in (("a", left), ("b", right)):
                row[f"{m}_{key}"] = statistics.fmean(getattr(o, m) for o in group)
    for m, values in effects.items():
        key = m + "_delta"
        total = math.fsum(values)
        row[key] = total / n
        row[key + "_lo"], row[key + "_hi"] = _interval(values, draws)
        for result, v in zip(loo, values):
            result[key] = (total - v) / (n - 1)
        row[key + "_loo_min"] = min(r[key] for r in loo)
        row[key + "_loo_max"] = max(r[key] for r in loo)
    if groups is not None:
        row["mcnemar_p_loo_min"] = min(r["mcnemar_p"] for r in loo)
        row["mcnemar_p_loo_max"] = max(r["mcnemar_p"] for r in loo)
    for result in loo:
        dropped[result["omitted_seed"]].append(result)
    return row


def analyze(rows, *, cap=CAP, bootstrap=BOOTSTRAP, bootstrap_seed=BOOTSTRAP_SEED,
            n_seeds=None, first_seed=1101):
    """Validate and summarize a full panel. Deltas are always A minus B."""
    if cap <= 0 or bootstrap < 2:
        raise ValueError("cap must be positive and bootstrap must be at least 2")
    seeds, groups = _read(rows, cap, n_seeds, first_seed)
    draws = _draws(len(seeds), bootstrap, bootstrap_seed)
    comparisons, interactions = [], []
    dropped = {s: [] for s in seeds}
    for pair in PAIRS:
        effects = {}
        for c in CONDITIONS:
            arms = tuple(groups[c, arm] for arm in pair)
            effects[c] = _deltas(*arms)
            comparisons.append(_table(seeds, draws, dropped, c, pair, effects[c], arms))
        diff = {m: [x - y for x, y in zip(effects["mid"][m], effects["clean"][m])]
                for m in METRICS}
        interactions.append(_table(seeds, draws, dropped, "mid-clean", pair, diff))
    _adjust(comparisons)
    for rows_for_seed in dropped.values():
        _adjust(rows_for_seed)
    return dict(
        n=len(seeds), seeds=seeds, cap=cap, bootstrap=bootstrap, bootstrap_seed=bootstrap_seed,
        notes=[
            "A minus B. Hit rates and heldout accuracy are proportions. Lower times and losses are better.",
            "n11 both hit; n10 A only; n01 B only; n00 neither. A hit at cap counts as a hit.",
            "T99 capped means use every seed, assigning cap to failures. Both-hit estimates are descriptive.",
            "Primary = mid M-noise hit delta, two-sided exact McNemar. Holm covers 15 other hit tests.",
            "Intervals are pointwise 95% paired percentile bootstrap (type 7) resampling complete seeds.",
            "Interactions are paired (A-B)mid minus (A-B)clean. No McNemar test on this difference.",
            "Bootstrap intervals can collapse with few discordant pairs and do not establish equivalence.",
            "Deletion diagnostics omit one entire seed and recompute the 15-test Holm adjustment.",
        ],
        primary=comparisons[0], clean=comparisons[1], interaction=interactions[0],
        arms=[_arm_summary(c, arm, group) for (c, arm), group in groups.items()],
        comparisons=comparisons, interactions=interactions,
        leave_one_out=[r for group in dropped.values() for r in group],
    )


def analyze_csv(raw, **options):
    """Read CSV bytes so the reported digest covers exactly the analyzed data."""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not REQUIRED.issubset(fields):
        raise ValueError("missing or duplicate input columns")
    result = analyze(reader, **options)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    return result


def outputs(report):
    """Serialize the compact JSON and all four CSV tables without touching disk."""
    summary = {k: v for k, v in report.items() if k != "leave_one_out"}
    files = {"summary.json": (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()}
    for key in ("arms", "comparisons", "interactions", "leave_one_out"):
        stream = io.StringIO(newline="")
        fields = dict.fromkeys(f for r in report[key] for f in r)
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report[key])
        files[key + ".csv"] = stream.getvalue().encode()
    return files


def run(input_csv="tables/by_arm.csv", out="tables/stats4", **options):
    result = analyze_csv(Path(input_csv).read_bytes(), **options)
    files = outputs(result)
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (Path(out) / name).write_bytes(data)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input_csv", nargs="?", default="tables/by_arm.csv")
    cli.add_argument("--out", default="tables/stats4")
    cli.add_argument("--cap", type=int, default=CAP)
    cli.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    cli.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    cli.add_argument("--first-seed", type=int, default=1101)
    cli.add_argument("--n-seeds", type=int, help="require this exact count of consecutive seeds")
    report = run(**vars(cli.parse_args()))
    print(json.dumps({key: report[key] for key in
                      ("n", "input_sha256", "primary", "clean", "interaction")}, indent=2))
