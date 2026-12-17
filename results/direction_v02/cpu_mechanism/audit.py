"""Rebuild paired first-intervention summaries using only the Python standard library."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median, quantiles


def read(name):
    data = [json.loads(row) for row in Path(__file__).with_name(name).read_text().splitlines()]
    assert [r["seed"] for r in data] == list(range(1301, 1325))
    return data


def summary(name, values):
    assert len(values) == 24 and all(isfinite(x) for x in values)
    q1, q2, q3 = quantiles(values, n=4, method="inclusive")
    print(f"{name:28} {q2:.6g}  [{q1:.6g}, {q3:.6g}]")


def main():
    runs, extra = read("seeds.jsonl"), read("followup.jsonl")
    roles = runs[0]["by_type"]
    rows = [r["rows"] for r in runs]
    for sample, more in zip(runs, extra):
        a = sample["rows"]
        assert sample["dim"] == 1096128 and sample["by_type"] == roles
        assert a["GS"]["D"] == a["GS"]["KL"] == 0
        assert a["floor"]["D"] == (a["M"]["D"] if sample["log_M"] < 0 else 0.)
        for k, v in a.items():
            assert v["KL"] > -1e-12
            if k not in ("GS", "floor") and not k.startswith("post"):
                assert isclose(v["length"], a["M"]["length"], rel_tol=5e-5)
            for label, expected in (("grad_by_type", len(roles)), ("param_by_type",len(roles)),
                                     ("grad_by_v", 10), ("param_by_v", 10)):
                if k in ("M", "sign", "reverse", "noise"):
                    assert len(v[label]) == expected and min(v[label]) >= 0
                    assert isclose(sum(v[label]), 1., abs_tol=1e-8)
            v["ratio"] = v["D"] / a["M"]["D"]
        a.update(more["rows"])
    print("Below anchor", sum(r["log_M"] < 0 for r in runs), "clipped", sum(r["clip"] < 1 for r in runs))
    print("Paired median and interquartile range")
    for k in rows[0]:
        summary(k + " D/M", [r[k]["ratio"] for r in rows])
        summary(k + " KL", [r[k]["KL"] for r in rows])
        summary(k + " loss", [r[k]["loss_change"] for r in rows])
        summary(k + " absolute loss", [abs(r[k]["loss_change"]) for r in rows])
        print("Lower loss than GS", sum(r[k]["loss_change"] < 0 for r in rows))
        if k in ("noise", "sign", "reverse", "post_iso", "by_layer_type"):
            summary("KL M / " + k, [r["M"]["KL"] / r[k]["KL"] for r in rows])
            print("KL M larger", sum(r["M"]["KL"] > r[k]["KL"] for r in rows))
    for k in ("M","noise","sign","reverse"):
        for stage in ("grad", "param"):
            for name, parts in (("QK", ["q_w","k_w"]), ("K bias", ["k_b"])):
                summary(f"{k} {stage} {name}", [sum(r[k][stage+"_by_type"][roles.index(p)] for p in parts)
                                               for r in rows])
            summary(f"{k} {stage} low 20%", [sum(r[k][stage+"_by_v"][:2]) for r in rows])
    for key in ("linear_ratio", "sigma_qk", "sigma_else"):
        summary(key, [r[key] for r in extra])
    summary("sigma other / QK", [r["sigma_else"]/r["sigma_qk"] for r in extra])
    summary("QK param share (noise)", [sum(r["noise"]["param_by_type"][4:6]) for r in rows])
    print("Share of noise squared displacement by parameter type, medians")
    for i,name in enumerate(roles):
        print(name, f"{median(r['noise']['param_by_type'][i] for r in rows):.7g}")


if __name__ == "__main__":
    main()
