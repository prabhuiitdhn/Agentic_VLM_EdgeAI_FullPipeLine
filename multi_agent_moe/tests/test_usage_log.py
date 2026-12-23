from doubles import agent, scene
from mamoe.config import load_config
from mamoe.system import MultiAgentSystem
from mamoe.usage_log import build_usage, render_usage_md, write_logs


def make(mode="topk", k=2):
    experts = [agent("a", "red", cost=100), agent("b", "red", comp=.6, cost=300), agent("c", "red", comp=.5, cost=900)]
    system = MultiAgentSystem(experts, load_config(None, {"routing": {"mode": mode, "k": k}}))
    return system, [system.run(*scene(), ["color"], with_caption=False)]


def test_sparse_gate_shows_activation_rate_and_saving():
    _, reps = make("topk", 2)
    u = build_usage(reps)
    assert u["experts"]["a"]["activation_rate"] == 1.0 and u["experts"]["b"]["activation_rate"] == 1.0
    assert u["experts"]["c"]["awards"] == 0 and u["experts"]["c"]["activation_rate"] == 0.0
    assert u["sparsity"]["mean_active_fraction"] == round(2 / 3, 3)
    assert u["compute"]["charged_ms"] == 400.0 and u["compute"]["est_dense_ensemble_ms"] == 1300.0
    assert u["compute"]["saving_vs_dense_pct"] == round(100 * (1 - 400 / 1300), 1)


def test_dense_mode_is_full_activation_and_even_load():
    _, reps = make("dense")
    u = build_usage(reps)
    assert u["sparsity"]["mean_active_fraction"] == 1.0 and u["load_balance"]["normalised_entropy"] == 1.0
    assert u["compute"]["saving_vs_dense_pct"] == 0.0


def test_collapse_is_visible_in_load_balance():
    _, reps = make("topk", 1)
    u = build_usage(reps)
    assert u["load_balance"]["award_counts"] == {"a": 1, "b": 0, "c": 0} and u["load_balance"]["normalised_entropy"] == 0.0


def test_resources_and_logs_are_written(tmp_path):
    _, reps = make()
    assert reps[0].metrics["cpu_ms"] >= 0 and "rss_mb" in reps[0].metrics
    paths = write_logs(reps, tmp_path, "t", {"mode": "topk", "k": 2, "regions": 1})
    kinds = {__import__("json").loads(line)["kind"] for line in paths["jsonl"].read_text().splitlines()}
    assert kinds == {"run_start", "message", "job", "expert_summary", "run_summary"}
    assert "activation rate" in paths["usage_md"].read_text() and paths["csv"].read_text().count("\n") == 2
    write_logs(reps, tmp_path, "t2", {"mode": "topk", "k": 2, "regions": 1})
    assert paths["csv"].read_text().count("\n") == 3  # history grows: one row per run
    assert "Expert utilisation" in render_usage_md(build_usage(reps), "x", {})
