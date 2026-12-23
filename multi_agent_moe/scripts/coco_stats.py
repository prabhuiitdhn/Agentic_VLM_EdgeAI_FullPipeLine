"""Paired statistics for the real-data evaluation: 95 % Wilson intervals and exact McNemar tests vs the best single expert."""
import json
import math
from pathlib import Path

R = json.loads((Path(__file__).resolve().parents[1] / "outputs" / "eval_coco_detector.json").read_text(encoding="utf-8"))["results"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


ref = "vlm_fast only"
rows = {k: v["rows"] for k, v in R.items()}
n = len(rows[ref])
print(f"N = {n}")
print(f"{'configuration':36} {'acc':>5}  {'95% CI':>13}   vs {ref}: only-ref-right / only-this-right / p(exact McNemar)")
for k, rr in rows.items():
    c = [x["correct"] for x in rr]
    lo, hi = wilson(sum(c), n)
    base = [x["correct"] for x in rows[ref]]
    b = sum(1 for x, y in zip(base, c) if x and not y)
    cc = sum(1 for x, y in zip(base, c) if y and not x)
    print(f"{k:36} {sum(c) / n:5.2f}  [{lo:.2f},{hi:.2f}]   {b:2d} / {cc:2d} / p={mcnemar_exact(b, cc):.3f}" if k != ref else f"{k:36} {sum(c) / n:5.2f}  [{lo:.2f},{hi:.2f}]")
deb, vote = "MoE top-2 INPUT-AWARE gate", "MoE top-2 INPUT-AWARE, vote only"
b = sum(1 for x, y in zip(rows[vote], rows[deb]) if x["correct"] and not y["correct"])
c = sum(1 for x, y in zip(rows[vote], rows[deb]) if y["correct"] and not x["correct"])
print(f"debate vs vote-only (same gate): vote-only right & debate wrong = {b}, debate right & vote-only wrong = {c}, p = {mcnemar_exact(b, c):.3f}")
# where do the top-2 mixtures go wrong? who was in the pair, and was the pixel agent involved
wrong_deb = [i for i, x in enumerate(rows[deb]) if not x["correct"]]
fast_right = sum(1 for i in wrong_deb if rows[ref][i]["correct"])
print(f"items the debate config got wrong: {len(wrong_deb)}; of those vlm_fast alone was right on {fast_right}")
px = rows["pixel only"]
print(f"pixel-only wrong on {sum(1 for x in px if not x['correct'])} of {n}; its confidence when right {R['pixel only']['mean_conf_when_right']} vs wrong {R['pixel only']['mean_conf_when_wrong']}")
print("pixel-only errors (first 10):", R["pixel only"]["wrong_items"][:10])
