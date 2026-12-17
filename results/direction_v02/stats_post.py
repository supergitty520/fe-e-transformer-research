"""Paired analysis of the independent displacement experiment in POST_PLAN.md."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import stats4 as base

FIRST_SEED, N_SEEDS = 1401, 64
ARMS = ("GS", "M", "post_M", "post_noise", "post_sign", "post_reverse")
PAIRS = (("post_M", "post_noise"), ("post_M", "post_sign"), ("post_M", "post_reverse"),
         ("post_M", "GS"), ("M", "GS"), ("M", "post_M"))


def _read(rows, n_seeds, first_seed):
    """Verify a complete mid-only panel without relabeling any of the original arms."""
    if n_seeds < 2:
        raise ValueError("at least two seeds are required")
    seeds = list(range(first_seed, first_seed + n_seeds))
    expected = {(seed, arm) for seed in seeds for arm in ARMS}
    panel = {}
    for number, row in enumerate(rows, 2):
        if None in row or any(row.get(k) is None for k in base.REQUIRED - {"T99"}) or "T99" not in row:
            raise ValueError(f"row {number}: missing required fields or extra cells")
        key = base._integer(row["seed"]), row["arm"]
        if row["condition"] != "mid" or key not in expected or key in panel:
            raise ValueError(f"row {number}: duplicate or unexpected condition, seed or arm {key}")
        hit = int(row["T99"] is not None and str(row["T99"]).strip() != "")
        time = base._integer(row["T99"]) if hit else base.CAP
        # T99 is the third consecutive check at >=99%, evaluated every 32 steps.
        if time < 96 or time > base.CAP or time % 32:
            raise ValueError(f"{key}: invalid T99 checkpoint")
        if base._integer(row["capped"]) != time:
            raise ValueError(f"{key}: capped must contain the observed T99 or {base.CAP} if missed")
        acc, loss = float(row["heldout_acc"]), float(row["heldout_loss"])
        if not 0 <= acc <= 1 or not math.isfinite(loss) or loss < 0:
            raise ValueError(f"{key}: invalid heldout value")
        panel[key] = base.Outcome(hit, time, acc, loss)
    missing = expected - panel.keys()
    if missing:
        raise ValueError(f"incomplete panel: missing {len(missing)} entries including {min(missing)}")
    return seeds, {arm: [panel[s, arm] for s in seeds] for arm in ARMS}


def _adjust(rows):
    """Label the additional study's primary and adjust all six tests, including it."""
    if tuple((r["a"], r["b"]) for r in rows) != PAIRS:
        raise ValueError("unexpected post-test family")
    for i, (r, p) in enumerate(zip(rows, base.holm([r["mcnemar_p"] for r in rows]))):
        r["role"] = "primary" if i == 0 else "secondary"
        r["holm_p"] = p


def analyze(rows, *, n_seeds=N_SEEDS, first_seed=FIRST_SEED,
            bootstrap=base.BOOTSTRAP, bootstrap_seed=base.BOOTSTRAP_SEED):
    """Use paired seed resampling. All six arms stay together in each draw."""
    if bootstrap < 2:
        raise ValueError("bootstrap must be at least 2")
    seeds, groups = _read(rows, n_seeds, first_seed)
    draws = base._draws(n_seeds, bootstrap, bootstrap_seed)
    dropped = {s: [] for s in seeds}
    comparisons = []
    for pair in PAIRS:
        arms = tuple(groups[arm] for arm in pair)
        effects = base._deltas(*arms)
        comparisons.append(base._table(seeds, draws, dropped, "mid", pair, effects, arms))
    _adjust(comparisons)
    for records in dropped.values():
        _adjust(records)
    for i, row in enumerate(comparisons):
        adjusted = [records[i]["holm_p"] for records in dropped.values()]
        row["holm_p_loo_min"], row["holm_p_loo_max"] = min(adjusted), max(adjusted)
    return dict(
        study="POST_PLAN.md", condition="mid", n=n_seeds, seeds=seeds, cap=base.CAP,
        bootstrap=bootstrap, bootstrap_seed=bootstrap_seed,
        notes=[
            "Separate study. The primary contrast is post_M minus post_noise on hit rate.",
            "M and post_M are distinct arms. Every contrast is A minus B within each seed.",
            "n11 both hit, n10 A only, n01 B only, n00 neither. A confirmation at cap counts.",
            "Two-sided exact McNemar tests. Holm covers all six hit contrasts including the primary.",
            "95% pointwise paired percentile bootstrap (type 7), resampling complete seeds.",
            "Intervals may collapse with few discordant pairs. This does not establish equivalence.",
            "Accuracy and hit rates are proportions. T99 means include misses assigned 4096.",
            "Both-hit times, heldout loss and leave-one-out diagnostics are descriptive.",
            "The six-test Holm adjustment is recomputed after every one-seed deletion.",
        ],
        primary=comparisons[0], replication=comparisons[4],
        arms=[base._arm_summary("mid", arm, group) for arm, group in groups.items()],
        comparisons=comparisons,
        leave_one_out=[r for records in dropped.values() for r in records],
    )


def analyze_csv(raw, **options):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not base.REQUIRED.issubset(fields):
        raise ValueError("missing or duplicate input columns")
    result = analyze(reader, **options)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    return result


def outputs(report):
    """Serialize in memory so checks can run without creating study results."""
    summary = {k: v for k, v in report.items() if k != "leave_one_out"}
    files = {"summary.json": (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()}
    for name in ("arms", "comparisons", "leave_one_out"):
        stream = io.StringIO(newline="")
        rows = report[name]
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        files[name + ".csv"] = stream.getvalue().encode()
    return files


def run(input_csv="tables/post_by_arm.csv", out="tables/stats_post", **options):
    report = analyze_csv(Path(input_csv).read_bytes(), **options)
    files = outputs(report)
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (Path(out) / name).write_bytes(data)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input_csv", nargs="?", default="tables/post_by_arm.csv")
    cli.add_argument("--out", default="tables/stats_post")
    cli.add_argument("--first-seed", type=int, default=FIRST_SEED)
    cli.add_argument("--n-seeds", type=int, default=N_SEEDS)
    cli.add_argument("--bootstrap", type=int, default=base.BOOTSTRAP)
    cli.add_argument("--bootstrap-seed", type=int, default=base.BOOTSTRAP_SEED)
    result = run(**vars(cli.parse_args()))
    print(json.dumps({k: result[k] for k in ("n", "input_sha256", "primary", "replication")}, indent=2))
