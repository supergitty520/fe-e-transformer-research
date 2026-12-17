"""Synthetic, in-memory checks for stats_post.py. No real study data required."""
import csv
import hashlib
import io
import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import stats4
import stats_post as post


def panel(n=12, first=1401):
    """Nested hits at n=12 allow a hand calculation of every McNemar p value."""
    counts = dict(GS=6, M=9, post_M=12, post_noise=0, post_sign=2, post_reverse=4)
    rows = []
    for i in range(n):
        for j, (arm, count) in enumerate(counts.items()):
            t = 96+32*i if i < count else None
            rows.append(dict(seed=first+i, condition="mid", arm=arm, T99=t, capped=t or 4096,
                             heldout_acc=(j+1)/8, heldout_loss=(8-j)/4, unrelated=1))
    return rows


def csv_bytes(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


def analyze(rows, n=12, first=1401):
    return post.analyze(rows, n_seeds=n, first_seed=first, bootstrap=80, bootstrap_seed=63)


class PostStats(unittest.TestCase):
    def test_six_contrasts_and_holm(self):
        report = analyze(panel())
        rows = report["comparisons"]
        self.assertEqual([(r["a"], r["b"]) for r in rows],
                         [("post_M", "post_noise"), ("post_M", "post_sign"),
                          ("post_M", "post_reverse"), ("post_M", "GS"),
                          ("M", "GS"), ("M", "post_M")])
        self.assertEqual([r["role"] for r in rows], ["primary"] + ["secondary"]*5)
        self.assertEqual([r["mcnemar_p"] for r in rows], [1/2048, 1/512, 1/128, 1/32, 1/4, 1/4])
        self.assertEqual([r["holm_p"] for r in rows], [6/2048, 5/512, 4/128, 3/32, 1/2, 1/2])
        self.assertEqual(rows[0], report["primary"])
        self.assertEqual(rows[4], report["replication"])
        self.assertEqual((rows[4]["hit_delta"], rows[5]["hit_delta"]), (.25, -.25))
        self.assertEqual(rows[0]["heldout_acc_delta"], -1/8)
        self.assertEqual(rows[0]["heldout_loss_delta"], 1/4)
        self.assertEqual(stats4.PAIRS[0], ("M", "noise"))
        self.assertEqual(stats4.CONDITIONS, ("mid", "clean"))

    def test_censoring_and_paired_interval(self):
        rows = panel(5)
        x = [96, 4096, 128, None, None]
        y = [192, None, None, 160, None]
        for r in rows:
            if r["arm"] in ("post_M", "post_noise"):
                times = x if r["arm"] == "post_M" else y
                t = times[r["seed"]-1401]
                r.update(T99=t, capped=t or 4096)
        report = analyze(rows, n=5)
        p = report["primary"]
        self.assertEqual([p[k] for k in ("n11", "n10", "n01", "n00")], [1, 2, 1, 1])
        self.assertEqual(p["hit_delta"], 1/5)
        self.assertEqual(p["t99_capped_delta"], (-96 + 128-4096 + 4096-160)/5)
        self.assertEqual(p["t99_both_hit_delta"], -96)
        rng = random.Random(63)
        draws = sorted(sum(rng.choices([0, 1, 1, -1, 0], k=5))/5 for _ in range(80))
        self.assertAlmostEqual(p["hit_delta_lo"], .025*draws[1]+.975*draws[2])
        self.assertAlmostEqual(p["hit_delta_hi"], .975*draws[77]+.025*draws[78])
        self.assertEqual(report, analyze(reversed(rows), n=5))

    def test_leave_one_out(self):
        report = analyze(panel())
        self.assertEqual(len(report["leave_one_out"]), 6*12)
        for seed, first in ((1401, 1402), (1412, 1401)):
            subset = [r for r in panel() if r["seed"] != seed]
            full = analyze(subset, n=11, first=first)["comparisons"]
            loo = [r for r in report["leave_one_out"] if r["omitted_seed"] == seed]
            self.assertEqual(len(loo), 6)
            for a, b in zip(loo, full):
                for k in a.keys() - {"omitted_seed"}:
                    self.assertEqual(a[k], b[k])
        self.assertEqual(report["primary"]["holm_p_loo_min"], 6/1024)
        self.assertEqual(report["primary"]["holm_p_loo_max"], 6/1024)

    def test_no_hits(self):
        rows = [dict(r, T99="", capped=4096) for r in panel(2)]
        report = analyze(rows, n=2)
        for r in report["comparisons"]:
            self.assertEqual((r["n00"], r["discordant"]), (2, 0))
            self.assertEqual((r["mcnemar_p"], r["holm_p"]), (1, 1))
            self.assertEqual((r["hit_delta_lo"], r["hit_delta_hi"]), (0, 0))
            self.assertIsNone(r["t99_both_hit_delta"])

    def test_reject_incomplete_or_mismatched_data(self):
        rows = panel()
        for bad in (rows + [rows[0]], rows[:-1], rows[6:], [], panel(12, first=1101)):
            with self.assertRaises(ValueError):
                analyze(bad)
        with self.assertRaises(ValueError):
            post.analyze(rows, bootstrap=10)  # The default requires all 64 seeds.
        for change in (dict(condition="clean"), dict(arm="noise"), dict(seed=1401.5),
                       dict(capped=4096), dict(T99=64, capped=64), dict(T99=99, capped=99),
                       dict(T99=4128, capped=4128), dict(heldout_acc=1.2), dict(heldout_loss="nan")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                analyze([dict(rows[0], **change)] + rows[1:])
        for raw in (b"seed,arm\n", b"seed," + csv_bytes(rows).decode("utf-8-sig").encode()):
            with self.assertRaises(ValueError):
                post.analyze_csv(raw, n_seeds=12, bootstrap=10)

    def test_defaults_and_outputs_without_writes(self):
        raw = csv_bytes(panel(64))
        with patch.object(Path, "read_bytes", return_value=raw), patch.object(Path, "mkdir"), \
                patch.object(Path, "write_bytes") as write:
            report = post.run(bootstrap=80)
            self.assertEqual(write.call_count, 4)
        self.assertEqual(report["seeds"], list(range(1401, 1465)))
        self.assertEqual(report["input_sha256"], hashlib.sha256(raw).hexdigest())
        files = post.outputs(report)
        summary = json.loads(files["summary.json"])
        self.assertNotIn("leave_one_out", summary)
        self.assertNotIn("interactions", summary)
        self.assertEqual(summary["primary"], report["primary"])
        for name, count in (("arms", 6), ("comparisons", 6), ("leave_one_out", 384)):
            records = list(csv.DictReader(io.StringIO(files[name + ".csv"].decode())))
            self.assertEqual(len(records), count)
            self.assertNotIn(None, records[0])


if __name__ == "__main__":
    unittest.main()
