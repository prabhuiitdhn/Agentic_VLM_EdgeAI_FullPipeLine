"""Usage log: HOW MUCH of the mixture is actually being used?  (the numbers behind "mixture of experts")

Everything is DERIVED from the message transcript, so it is exact and cannot drift from what the agents really did.

Key MoE ideas this makes visible:
  * activation rate  = awarded / competent-bids per expert.  Dense ensemble = 1.0 for everyone; a sparse gate is < 1.0.
  * active fraction  = experts awarded per job / experts that could answer. The compute you did NOT spend = 1 - this.
  * load balance     = how evenly awards spread over experts (normalised entropy 1.0 = uniform, 0 = one expert gets everything).
                       Real MoE training adds a load-balancing loss to avoid "expert collapse"; here you can just measure it.
  * dense counterfactual = sum of the experts' own cost estimates (from their BIDs) for ALL competent experts, compared with
                       what was really charged. An ESTIMATE (bids are predictions), labelled as such.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

from mamoe.claims import Claim, Decision
from mamoe.messages import Perf
from mamoe.report import Report, describe_message


def _entropy_norm(counts: Sequence[float]) -> Optional[float]:
    total = sum(counts)
    if total <= 0 or len(counts) < 2:
        return None
    h = -sum((c / total) * math.log(c / total) for c in counts if c > 0)
    return round(h / math.log(len(counts)), 3)


def _cv(counts: Sequence[float]) -> Optional[float]:
    if not counts or sum(counts) == 0:
        return None
    mean = sum(counts) / len(counts)
    var = sum((c - mean) ** 2 for c in counts) / len(counts)
    return round(math.sqrt(var) / mean, 3)


def build_usage(reports: Sequence[Report]) -> dict[str, Any]:
    jobs: dict[tuple[int, str], dict[str, Any]] = {}
    expert_names: list[str] = []

    def job_of(ri: int, jid: str) -> dict[str, Any]:
        return jobs.setdefault((ri, jid), {"job": jid, "report": ri, "aspect": jid.split(":", 1)[1], "bids": {}, "awarded": [],
                                           "escalated": [], "claims": {}, "positions": [], "stances": 0, "decision": None})

    for ri, rep in enumerate(reports):
        for m in rep.transcript:
            c = m.content
            if m.perf is Perf.BID:
                job_of(ri, c["job"])["bids"][c["expert"]] = {"competence": c["competence"], "cost_ms": c["cost_ms"]}
                if c["expert"] not in expert_names:
                    expert_names.append(c["expert"])
            elif m.perf is Perf.EXPECT:
                (job_of(ri, c["job"])["escalated" if c.get("extend") else "awarded"]).extend(c["experts"])
            elif m.perf is Perf.INFORM and m.topic == "claim":
                cl: Claim = c["claim"]
                job_of(ri, c["job"])["claims"][cl.expert] = cl
            elif m.perf is Perf.STANCE:
                job_of(ri, c["job"])["stances"] += 1
            elif m.perf is Perf.POSITION:
                job_of(ri, c["job"])["positions"].append(c)
            elif m.perf is Perf.DECISION:
                job_of(ri, c["job"])["decision"] = c["decision"]

    ex = {n: defaultdict(float) for n in expert_names}
    award_matrix: dict[str, Counter] = defaultdict(Counter)
    job_rows = []
    for (ri, jid), j in jobs.items():
        competent = [e for e, b in j["bids"].items() if b["competence"] > 0]
        used = list(dict.fromkeys(j["awarded"] + j["escalated"]))
        actual_ms = sum(cl.charged_ms for cl in j["claims"].values()) + sum(p["ms"] for p in j["positions"])
        est_dense = sum(j["bids"][e]["cost_ms"] for e in competent)
        d: Optional[Decision] = j["decision"]
        for e in expert_names:
            if e in j["bids"]:
                ex[e]["bids"] += 1
            if e in competent:
                ex[e]["competent_bids"] += 1
        for e in used:
            ex[e]["awards"] += 1
            award_matrix[j["aspect"]][e] += 1
            if e in j["escalated"] and e not in j["awarded"]:
                ex[e]["escalation_awards"] += 1
        for e, cl in j["claims"].items():
            ex[e]["claims"] += 1
            ex[e]["abstains"] += 1 if cl.abstained else 0
            ex[e]["conf_sum"] += cl.confidence if not cl.abstained else 0.0
            ex[e]["charged_ms"] += cl.charged_ms
            if d is not None and d.aspect != "caption" and not cl.abstained:
                ex[e]["voted"] += 1
                ex[e]["supported"] += 1 if e in d.support else 0
        last: dict[str, dict] = {}
        for p in j["positions"]:
            ex[p["expert"]]["charged_ms"] += p["ms"]
            ex[p["expert"]]["debate_rounds_taken"] += 1
            last[p["expert"]] = p  # keep each agent's FINAL position in this job
        for e, p in last.items():
            ex[e]["held" if p["stance"] == "HOLD" else "conceded"] += 1
        job_rows.append({
            "job": jid, "report": ri, "aspect": j["aspect"], "competent": competent, "awarded": used,
            "claims": {e: {"value": cl.value, "confidence": round(cl.confidence, 3), "ms": round(cl.charged_ms, 1)} for e, cl in j["claims"].items()},
            "decision": None if d is None else {"value": d.value, "agreement": d.agreement, "confidence": d.confidence,
                                               "rounds": d.rounds, "contested": d.contested},
            "stances": j["stances"], "actual_ms": round(actual_ms, 1), "est_dense_ms": round(est_dense, 1),
            "active_fraction": round(len(used) / len(competent), 3) if competent else None})

    total_ms = sum(e["charged_ms"] for e in ex.values()) or 1.0
    total_awards = sum(e["awards"] for e in ex.values())
    experts = {}
    for n, e in ex.items():
        experts[n] = {
            "bids": int(e["bids"]), "competent_bids": int(e["competent_bids"]), "awards": int(e["awards"]),
            "activation_rate": round(e["awards"] / e["competent_bids"], 3) if e["competent_bids"] else None,
            "escalation_awards": int(e["escalation_awards"]), "claims": int(e["claims"]), "abstains": int(e["abstains"]),
            "mean_confidence": round(e["conf_sum"] / (e["claims"] - e["abstains"]), 3) if e["claims"] - e["abstains"] > 0 else None,
            "support_rate": round(e["supported"] / e["voted"], 3) if e["voted"] else None,
            "dissent_rate": round(1 - e["supported"] / e["voted"], 3) if e["voted"] else None,
            "debates_joined": int(e["held"] + e["conceded"]), "held": int(e["held"]), "conceded": int(e["conceded"]),
            "debate_rounds_taken": int(e["debate_rounds_taken"]),
            "charged_ms": round(e["charged_ms"], 1),
            "compute_share": round(e["charged_ms"] / total_ms, 3), "award_share": round(e["awards"] / total_awards, 3) if total_awards else None}
    fractions = [r["active_fraction"] for r in job_rows if r["active_fraction"] is not None]
    actual = sum(r["actual_ms"] for r in job_rows)
    est_dense = sum(r["est_dense_ms"] for r in job_rows)
    awards = [experts[n]["awards"] for n in expert_names]
    metrics = [r.metrics for r in reports]
    merged_stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for mt in metrics:
        for n, s in mt["expert_stats"].items():
            for k, v in s.items():
                merged_stats[n][k] += v
    for n in experts:
        experts[n].update({k: round(v, 1) for k, v in merged_stats.get(n, {}).items() if k != "charged_ms"})
    perf = Counter()
    for mt in metrics:
        perf.update(mt["messages_by_type"])
    return {
        "runs": len(reports), "jobs": len(job_rows), "messages_total": sum(mt["messages_total"] for mt in metrics),
        "messages_by_type": dict(perf),
        "resources": {"wall_ms": round(sum(mt["wall_ms"] for mt in metrics), 1), "cpu_ms": round(sum(mt.get("cpu_ms", 0.0) for mt in metrics), 1),
                      "cores_busy": round(sum(mt.get("cpu_ms", 0.0) for mt in metrics) / max(sum(mt["wall_ms"] for mt in metrics), 1e-9), 2),
                      "rss_mb_end": metrics[-1].get("rss_mb") if metrics else None},
        "compute": {"charged_ms": round(actual, 1), "est_dense_ensemble_ms": round(est_dense, 1),
                    "saving_vs_dense_pct": round(100 * (1 - actual / est_dense), 1) if est_dense else None,
                    "note": "dense figure = sum of the experts' own cost estimates for ALL competent experts (an estimate)"},
        "sparsity": {"mean_active_fraction": round(sum(fractions) / len(fractions), 3) if fractions else None,
                     "mean_experts_awarded_per_job": round(sum(len(r["awarded"]) for r in job_rows) / max(len(job_rows), 1), 2),
                     "mean_competent_per_job": round(sum(len(r["competent"]) for r in job_rows) / max(len(job_rows), 1), 2)},
        "load_balance": {"award_counts": dict(zip(expert_names, awards)), "normalised_entropy": _entropy_norm(awards), "cv": _cv(awards),
                         "award_matrix": {a: dict(c) for a, c in award_matrix.items()}},
        "debate": {"jobs_with_debate": sum(1 for r in job_rows if r["decision"] and r["decision"]["rounds"] > 0),
                   "contested": sum(1 for r in job_rows if r["decision"] and r["decision"]["contested"]),
                   "escalations": sum(len(j["escalated"]) for j in jobs.values()),
                   "stance_messages": sum(r["stances"] for r in job_rows),
                   "conversions": sum(len(j["decision"].converted) for j in jobs.values() if j["decision"] is not None)},
        "experts": experts, "jobs_detail": job_rows,
        "gate_reliability": reports[-1].reliability if reports else {},
    }


def render_usage_md(u: dict[str, Any], title: str, setup: dict[str, Any]) -> str:
    r, c, s, lb, d = u["resources"], u["compute"], u["sparsity"], u["load_balance"], u["debate"]
    L = [f"# MoE usage report: {title}", "", f"Setup: `{json.dumps(setup)}`  |  runs={u['runs']} jobs={u['jobs']} messages={u['messages_total']}", "",
         "## 1. Compute and resources",
         f"- wall time **{r['wall_ms']} ms**, CPU time **{r['cpu_ms']} ms** (about **{r['cores_busy']} cores busy**), process memory at end **{r['rss_mb_end']} MB**",
         f"- compute charged to experts: **{c['charged_ms']} ms**; a dense ensemble would have cost about **{c['est_dense_ensemble_ms']} ms** "
         f"-> saving **{c['saving_vs_dense_pct']}%** _(estimate)_",
         "", "## 2. Expert utilisation (the core MoE table)", "",
         "| expert | competent bids | awarded | activation rate | via escalation | claims | abstain | mean conf | support | dissent | charged ms | compute share | real calls | memo hits | tokens |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, e in u["experts"].items():
        L.append(f"| {n} | {e['competent_bids']} | {e['awards']} | {e['activation_rate']} | {e['escalation_awards']} | {e['claims']} | {e['abstains']} | "
                 f"{e['mean_confidence']} | {e['support_rate']} | {e['dissent_rate']} | {e['charged_ms']} | {e['compute_share']} | "
                 f"{e.get('real_calls', '-')} | {e.get('memo_hits', '-')} | {e.get('tokens', '-')} |")
    L += ["", "## 3. Sparsity (how much of the mixture is active per job)",
          f"- mean experts awarded per job **{s['mean_experts_awarded_per_job']}** out of **{s['mean_competent_per_job']}** competent "
          f"-> active fraction **{s['mean_active_fraction']}** (dense = 1.0; compute not spent = 1 - this)",
          "", "## 4. Gate load balance",
          f"- awards per expert: `{lb['award_counts']}`  normalised entropy **{lb['normalised_entropy']}** (1 = even, 0 = collapse onto one expert), coefficient of variation **{lb['cv']}**",
          "", "| aspect | " + " | ".join(u["experts"]) + " |", "|---|" + "---|" * len(u["experts"])]
    for aspect, row in lb["award_matrix"].items():
        L.append(f"| {aspect} | " + " | ".join(str(row.get(n, 0)) for n in u["experts"]) + " |")
    L += ["", "## 5. Debate (agents talking to each other)",
          f"- jobs with debate **{d['jobs_with_debate']}**, contested **{d['contested']}**, extra agents called in **{d['escalations']}**, "
          f"peer STANCE messages **{d['stance_messages']}**, agents that changed their mind **{d['conversions']}**", "",
          "| agent | debates joined | held their ground | conceded to a peer | debate rounds taken |", "|---|---|---|---|---|"]
    for n, e in u["experts"].items():
        L.append(f"| {n} | {e['debates_joined']} | {e['held']} | {e['conceded']} | {e['debate_rounds_taken']} |")
    L += ["",
          "## 6. Message traffic", f"`{u['messages_by_type']}`", "", "## 7. Per-job detail", "",
          "| job | aspect | competent | awarded | decision | agree | rounds | actual ms | est. dense ms |", "|---|---|---|---|---|---|---|---|---|"]
    for j in u["jobs_detail"]:
        dec = j["decision"]
        L.append(f"| {j['job']} | {j['aspect']} | {','.join(j['competent'])} | {','.join(j['awarded'])} | "
                 f"{(dec or {}).get('value', 'caption candidates') if dec else '-'} | {(dec or {}).get('agreement', '-')} | "
                 f"{(dec or {}).get('rounds', '-')} | {j['actual_ms']} | {j['est_dense_ms']} |")
    L += ["", "## 8. Gate reliability learned so far", f"`{json.dumps(u['gate_reliability'])}`", "",
          "## How to read this", "- **activation rate** low + accuracy unchanged = the sparse gate is saving compute for free.",
          "- **compute share** shows where the milliseconds go (almost always the neural experts).",
          "- **dissent rate** high for one expert = it often disagrees with the fused decision: either it is unreliable or it sees what others miss; check against ground truth.",
          "- **normalised entropy** near 0 = expert collapse (one expert does everything): the failure real MoE training fights with a load-balancing loss."]
    return "\n".join(L) + "\n"


def write_logs(reports: Sequence[Report], out_dir: Path, stem: str, setup: dict[str, Any]) -> dict[str, Path]:
    """Writes <stem>_moe.jsonl (events), <stem>_moe_usage.md (human summary) and appends a row to moe_runs.csv (history)."""
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    usage = build_usage(reports)
    jsonl = log_dir / f"{stem}_moe.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "run_start", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "setup": setup}) + "\n")
        for ri, rep in enumerate(reports):
            for m in rep.transcript:
                f.write(json.dumps({"kind": "message", "run": ri, "id": m.id, "from": m.sender, "to": m.recipient, "perf": m.perf.value,
                                    "topic": m.topic, "summary": describe_message(m)}) + "\n")
        for jr in usage["jobs_detail"]:
            f.write(json.dumps({"kind": "job", **jr}) + "\n")
        for n, e in usage["experts"].items():
            f.write(json.dumps({"kind": "expert_summary", "expert": n, **e}) + "\n")
        f.write(json.dumps({"kind": "run_summary", **{k: v for k, v in usage.items() if k not in ("jobs_detail", "experts")}}) + "\n")
    md = log_dir / f"{stem}_moe_usage.md"
    md.write_text(render_usage_md(usage, stem, setup), encoding="utf-8")
    csv_path = log_dir / "moe_runs.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "run", "mode", "k", "regions", "jobs", "messages", "wall_ms", "cpu_ms", "charged_ms", "est_dense_ms",
                        "saving_pct", "active_fraction", "load_entropy", "debated", "contested", "awards_per_expert"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), stem, setup.get("mode"), setup.get("k"), setup.get("regions"), usage["jobs"],
                    usage["messages_total"], usage["resources"]["wall_ms"], usage["resources"]["cpu_ms"], usage["compute"]["charged_ms"],
                    usage["compute"]["est_dense_ensemble_ms"], usage["compute"]["saving_vs_dense_pct"], usage["sparsity"]["mean_active_fraction"],
                    usage["load_balance"]["normalised_entropy"], usage["debate"]["jobs_with_debate"], usage["debate"]["contested"],
                    json.dumps(usage["load_balance"]["award_counts"])])
    return {"jsonl": jsonl, "usage_md": md, "csv": csv_path}
