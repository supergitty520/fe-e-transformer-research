"""Offline synthetic checks. Run with python3 -B -m unittest -v test_stats4."""
import csv
import hashlib
import io
import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import stats4 as s


def panel(mid_m, mid_noise, clean_m=None, clean_noise=None):
    schedules = {("mid", "M"): mid_m, ("mid", "noise"): mid_noise,
                 ("clean", "M"): mid_m if clean_m is None else clean_m,
                 ("clean", "noise"): mid_noise if clean_noise is None else clean_noise}
    rows = []
    for i in range(len(mid_m)):
        for c in s.CONDITIONS:
            for a in s.ARMS:
                times = schedules.get((c, a))
                t = times[i] if times else None
                rows.append(dict(seed=1101+i, condition=c, arm=a, T99=t, capped=t or 4096,
                                 heldout_acc=0.75 if a == "M" else 0.5,
                                 heldout_loss=0.5 if a == "M" else 1.0, extra="optional"))
    return rows


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def sample():
    return panel([128, 4096, 256, None, None], [160, None, None, 320, None])


def analyze(rows, **options):
    return s.analyze(rows, bootstrap=80, **options)


class TestStats(unittest.TestCase):
    def test_exact(self):
        for a, b, p in [(0, 0, 1), (6, 0, 1/32), (8, 1, 20/512), (5, 5, 1),
                        (1, 0, 1), (96, 0, 2**-95)]:
            self.assertEqual(s.mcnemar_exact(a, b), p)
            self.assertEqual(s.mcnemar_exact(b, a), p)

    def test_holm(self):
        self.assertEqual(s.holm([.04, .01, .01, .80]), [.08, .04, .04, .80])
        for p, expected in zip(s.holm([.1, .4, .3, .5]), [.4, .9, .9, .9]):
            self.assertAlmostEqual(p, expected)
        report = analyze(panel([128]*10, [None]*10, [None]*10, [128]*10))
        self.assertIsNone(report["primary"]["holm_p"])
        self.assertEqual(report["clean"]["holm_p"], 15/512)
        self.assertEqual(sum(r["holm_p"] is not None for r in report["comparisons"]), 15)
        self.assertEqual(report["interaction"]["hit_delta"], 2.0)

    def test_cap_hit_and_censor(self):
        report = analyze(sample(), n_seeds=5)
        p = report["primary"]
        self.assertEqual([p[k] for k in ("n11", "n10", "n01", "n00")], [1, 2, 1, 1])
        self.assertEqual((p["hits_a"], p["hits_b"]), (3, 2))
        self.assertEqual(p["hit_delta"], 0.2)
        self.assertEqual(p["t99_capped_delta"], (-32 + 0 + 256-4096 + 4096-320 + 0)/5)
        self.assertEqual(p["t99_both_hit_delta"], -32)
        self.assertEqual(p["heldout_acc_delta"], 0.25)
        self.assertEqual(p["heldout_loss_delta"], -0.5)
        mid = {r["arm"]: r for r in report["arms"] if r["condition"] == "mid"}
        self.assertEqual(mid["M"]["first_step_half_hit"], 4096)
        self.assertIsNone(mid["noise"]["first_step_half_hit"])
        self.assertEqual(mid["noise"]["median_t99_capped"], 4096)
        self.assertEqual(mid["noise"]["median_t99_hits"], 240)

    def test_constant_failures(self):
        report = analyze(panel([None]*2, [None]*2))
        p = report["primary"]
        self.assertEqual((p["hit_delta_lo"], p["hit_delta_hi"]), (0, 0))
        self.assertEqual(p["mcnemar_p"], 1)
        self.assertIsNone(p["t99_both_hit_delta"])
        self.assertIsNone(report["arms"][0]["mean_t99_hits"])
        self.assertEqual(p["t99_capped_a"], 4096)
        self.assertEqual(len(report["leave_one_out"]), 2*24)

    def test_paired_bootstrap(self):
        report = analyze(sample(), bootstrap_seed=12)
        self.assertEqual(report, analyze(reversed(sample()), bootstrap_seed=12))
        for metric in s.METRICS:
            for suffix in ("", "_lo", "_hi"):
                self.assertEqual(report["interaction"][metric + "_delta" + suffix], 0)
        rng = random.Random(12)
        draws = sorted(sum(rng.choices([0, 1, 1, -1, 0], k=5))/5 for _ in range(80))
        # Linear quantile indices for 80 values: 1.975 and 77.025.
        self.assertAlmostEqual(report["primary"]["hit_delta_lo"], .025*draws[1]+.975*draws[2])
        self.assertAlmostEqual(report["primary"]["hit_delta_hi"], .975*draws[77]+.025*draws[78])
        self.assertNotIn("mcnemar_p", report["interaction"])

    def test_leave_one_out(self):
        rows = sample()
        report = analyze(rows)
        self.assertEqual(len(report["leave_one_out"]), 5*24)
        self.assertEqual(report["primary"]["hit_delta_loo_min"], 0)
        self.assertEqual(report["primary"]["hit_delta_loo_max"], .5)
        for seed in report["seeds"]:
            ref = analyze([r for r in rows if r["seed"] != seed])
            expected = {(r["condition"], r["a"], r["b"]): r
                        for r in ref["comparisons"] + ref["interactions"]}
            for r in report["leave_one_out"]:
                if r["omitted_seed"] == seed:
                    full = expected[r["condition"], r["a"], r["b"]]
                    for key in r.keys() - {"omitted_seed"}:
                        self.assertEqual(r[key], full[key])

    def test_invalid_panels(self):
        rows = sample()
        for bad in (rows[:-1], rows + [rows[0]], [], rows[:12]):
            with self.assertRaises(ValueError):
                analyze(bad)
        for key, value in (("seed", "1.25"), ("condition", "unknown"), ("arm", "variant"),
                           ("T99", -1), ("T99", "inf"), ("T99", 4097), ("T99", 2.9),
                           ("capped", 135), ("heldout_loss", -1), ("heldout_acc", 1.1),
                           ("heldout_acc", "nan"), ("heldout_loss", "inf")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                analyze([dict(rows[0], **{key: value})] + rows[1:])
        for opts in (dict(n_seeds=6), dict(n_seeds=5, first_seed=1102)):
            with self.assertRaises(ValueError):
                analyze(rows, **opts)
        for raw in (b"seed,arm\n", b"seed," + csv_bytes(rows).decode("utf-8-sig").encode()):
            with self.assertRaises(ValueError):
                s.analyze_csv(raw)

    def test_csv_and_run_without_writes(self):
        raw = csv_bytes(sample())
        with patch.object(Path, "read_bytes", return_value=raw), patch.object(Path, "mkdir"), \
                patch.object(Path, "write_bytes") as write:
            report = s.run(bootstrap=80, n_seeds=5)
            self.assertEqual(write.call_count, 5)
        self.assertEqual(report["input_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(report["primary"], analyze(sample())["primary"])
        files = s.outputs(report)
        summary = json.loads(files["summary.json"])
        self.assertNotIn("leave_one_out", summary)
        self.assertEqual(summary["primary"], report["primary"])
        for table, n in [("arms", 12), ("comparisons", 16), ("interactions", 8), ("leave_one_out", 120)]:
            records = list(csv.DictReader(io.StringIO(files[table + ".csv"].decode())))
            self.assertEqual(len(records), n)
            self.assertNotIn(None, records[0])


if __name__ == "__main__":
    unittest.main()
