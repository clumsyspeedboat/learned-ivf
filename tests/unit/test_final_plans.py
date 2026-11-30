"""Plan counts of every campaign, the final campaigns' composition and dependencies, and the launch guard."""
from __future__ import annotations

import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from pipeline import plan  # noqa: E402

COUNTS = {"smoke": 21, "paper": 176, "addon": 112, "addon-smoke": 10, "addon2": 134, "addon2-smoke": 19, "qps": 64,
          "final": 576, "final-smoke": 102, "final-qps": 54}


@pytest.mark.parametrize("campaign,count", sorted(COUNTS.items()))
def test_every_campaign_has_its_cell_count(campaign, count):
    cells = plan.matrix(campaign)
    assert len(cells) == count and len(set(cells)) == count


def test_final_composition_matches_the_plan():
    cells = plan.matrix("final")
    by_method = Counter(m for _, _, m, _ in cells)
    grid = plan._grid_ids()
    assert len(grid) == 23
    assert all(by_method[g] == 12 for g in grid) and by_method["LIVF+PQ"] == 12  # (24 ids) x 12 = 288
    assert all(by_method[m] == 12 for m in plan.FINAL_L_IVF_TRAINED + plan.FINAL_L_IVF_ABLATIONS)  # 10 x 12 = 120
    assert all(by_method[m] == 12 for m in plan.FINAL_RECIPE)  # 5 x 12 = 60
    assert all(by_method[m] == 6 for m in plan.FINAL_SIZE_TRAINED + plan.FINAL_SIZE_RECIPE)  # 4 x 2 x 3 = 24
    assert all(by_method[m] == 12 for m in plan.FINAL_BASELINES)  # 6 x 12 = 72
    assert by_method["LIRA"] == 10 and by_method["NeuralLSH"] == 2
    lira = {(d, s) for _, d, m, s in cells if m == "LIRA"}
    assert ("deep1m", 0) in lira and ("deep1m", 1) not in lira and len(lira) == 10
    assert {(d, s) for _, d, m, s in cells if m == "NeuralLSH"} == {("sift", 0), ("deep1m", 0)}
    assert {d for _, d, m, _ in cells if m in plan.FINAL_SIZE_TRAINED} == {"glove", "sift"}
    assert Counter(st for st, *_ in cells) == {"main": 96, "decomposition": 444, "variants": 36}


def test_final_smoke_runs_every_planned_id_once_on_each_small_corpus():
    cells = plan.matrix("final-smoke")
    for d in ("glove10k", "sift10k"):
        mine = [m for _, dd, m, s in cells if dd == d]
        assert len(mine) == 51 and len(set(mine)) == 51
        assert {s for _, dd, m, s in cells if dd == d} == {0}
    full = {m for _, _, m, _ in plan.matrix("final")}
    assert {m for _, _, m, _ in cells} == full


def test_final_qps_cells():
    cells = plan.matrix("final-qps")
    assert all(s == 0 and st == "main" for st, _, _, s in cells)
    per_corpus = Counter(d for _, d, _, _ in cells)
    assert per_corpus["glove"] == 13 and per_corpus["gist"] == 13 and per_corpus["sift"] == 14 == per_corpus["deep1m"]
    assert {m for _, d, m, _ in cells if m == "NeuralLSH"} == {"NeuralLSH"}
    assert {d for _, d, m, _ in cells if m == "NeuralLSH"} == {"sift", "deep1m"}


@pytest.mark.parametrize("campaign", ["final", "final-smoke", "final-qps"])
def test_final_dependencies_exist_and_follow_the_checkpoint_source(campaign, tmp_path):
    base, st, rows, prepares = plan.build(campaign, str(tmp_path))
    stamps = {r[5] for r in rows} | set(prepares)
    for study, d, m, s, prof, stamp, deps in rows:
        assert all(dep in stamps for dep in deps), (m, deps)
        if m in ("Grid-K-near-mlp-fix", "Grid-K-conf-cent-adapt"):  # k-means cells that use a router
            if campaign != "final-qps":
                assert any("grid-k-conf-mlp-adapt" in dep for dep in deps)
        if m in ("Grid-K-near-cent-fix", "Grid-L-near-mlp-adapt", "LIVF+PQ-Tau050"):
            assert any("/livf-pq/" in dep for dep in deps)
        if m == "Recipe-L512":
            assert any("livf-pq-l512" in dep for dep in deps)
        if m == "LIVF+PQ":
            assert not [dep for dep in deps if "/livf-pq/" in dep]
        assert (prof == "qps") == (campaign == "final-qps")
        assert plan.sweep_set_of(campaign, m) == "final"
    if campaign == "final-qps":
        assert any("grid-k-conf-mlp-adapt" in dep for _, d, m, s, _, _, deps in rows
                   if m == "Grid-K-near-mlp-adapt" for dep in deps)


def test_final_campaign_orders_long_poles_first():
    ordered = sorted(plan.matrix("final"), key=lambda c: plan._final_priority(c[1], c[2]))
    first = {m for _, _, m, _ in ordered[:30]}
    assert first & {"LIRA", "NeuralLSH", "BLISS"}
    ranks = [plan._final_priority(d, m)[0] for _, d, m, _ in ordered]
    assert ranks == sorted(ranks)


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("Makefile", "config.mk"):
        shutil.copy(REPO / name, repo / name)
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
           "PATH": "/usr/bin:/bin:/usr/local/bin"}
    for cmd in (["git", "init", "-q"], ["git", "add", "."], ["git", "commit", "-qm", "x"]):
        subprocess.run(cmd, cwd=repo, check=True, env=env)
    return repo


def _make(repo, campaign, goal="run"):
    return subprocess.run(["make", "-n", goal, f"CAMPAIGN={campaign}", "PY=true"], cwd=repo, capture_output=True,
                          text=True, env={"PATH": "/usr/bin:/bin:/usr/local/bin"})


def test_launch_guard_refuses_final_campaigns_unless_code_is_preregistered(tmp_path):
    repo = _make_repo(tmp_path)  # no src/: the runtime fingerprint cannot match
    for campaign in ("final", "final-qps"):
        for goal in ("run", "reproduce"):
            r = _make(repo, campaign, goal)
            assert r.returncode != 0 and "refused" in r.stderr, (campaign, goal, r.stderr)
    assert "refused" not in _make(repo, "final-smoke").stderr  # the smoke is not guarded
    assert "refused" not in _make(repo, "final", "plan").stderr  # planning is not guarded
    prereg = next(l.split(":=")[1].strip() for l in (REPO / "Makefile").read_text().splitlines()
                  if l.startswith("PREREG_FINGERPRINT"))
    r = subprocess.run(["make", "-n", "run", "CAMPAIGN=final", "PY=true", f"LIVF_RUNTIME_FINGERPRINT={prereg}"],
                       cwd=repo, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/usr/local/bin"})
    assert "refused" not in r.stderr  # the registered code may run


def test_registered_fingerprint_is_this_checkout():
    sys.path.insert(0, str(REPO / "src"))
    from run_contract import runtime_source_manifest
    prereg = next(l.split(":=")[1].strip() for l in (REPO / "Makefile").read_text().splitlines()
                  if l.startswith("PREREG_FINGERPRINT"))
    assert runtime_source_manifest(REPO)["fingerprint"] == prereg

