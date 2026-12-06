"""TDD regression tests for the independent 2026-12-06 CPU-only fact-check and citation audit.

Local: test determinism, citation parity, OLS comparison consistency, sign accuracy, and scope registry hygiene.
Global: prevent regressions in publication prose, figures, summary images, and audit scripts.
Sources: https://docs.pytest.org/en/stable/ and https://docs.python.org/3.12/using/cmdline.html#envvar-PYTHONHASHSEED .
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_summary_images_are_deterministic_across_pythonhashseed(tmp_path):
    """Both overview-x.png and poster.png must produce identical bytes across distinct PYTHONHASHSEED values."""
    from rl_locomotion_steering_vectors.publication.figures import trajectory_rows

    evidence = json.loads((ROOT / "reports/ant-publication/evidence.json").read_text(encoding="utf-8"))
    for cohort in (c for c in evidence["cohorts"] if c["id"] in ("validation", "fresh_audit")):
        for row in trajectory_rows(cohort):
            target = tmp_path / "site" / row["episodesUrl"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "site" / row["episodesUrl"], target)

    outputs: dict[str, dict[str, bytes]] = {}
    code = (
        "import json, pathlib, matplotlib; matplotlib.use('Agg'); "
        "from rl_locomotion_steering_vectors.publication.summary import build_summary_images; "
        f"root = pathlib.Path({str(ROOT)!r}); out = pathlib.Path({str(tmp_path)!r}); "
        "ev = json.loads((root / 'reports/ant-publication/evidence.json').read_text(encoding='utf-8')); "
        "build_summary_images(ev, out, root)"
    )
    for seed in ("0", "1", "42"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "CUDA_VISIBLE_DEVICES": ""}
        subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT, env=env)
        outputs[seed] = {
            name: (tmp_path / "reports/ant-publication/summary" / name).read_bytes()
            for name in ("overview-x.png", "poster.png")
        }
    assert outputs["0"]["overview-x.png"] == outputs["1"]["overview-x.png"] == outputs["42"]["overview-x.png"]
    assert outputs["0"]["poster.png"] == outputs["1"]["poster.png"] == outputs["42"]["poster.png"]


def test_source_context_binds_matched_three_axis_ols_and_ten_thousand_reward_steps():
    """Shuffled and isotropic OLS LOO-R2 must use the same 3-predictor model, and reward check must state 10,000 steps."""
    from rl_locomotion_steering_vectors.publication.documents import source_context

    evidence = json.loads((ROOT / "reports/ant-publication/evidence.json").read_text(encoding="utf-8"))
    ctx = source_context(ROOT, evidence)
    ols = evidence["independent_review"]["multi_axis_ols"]
    assert ctx["shuf_ols_loo_r2"] == f"{ols['shuffled19_g_quat_g_vel_g_omega']['loo_r2']:.3f}"
    # rand_ols_loo_r2 must match the 3-predictor (g_quat, g_vel, g_omega) model (+0.007), not the 2-predictor (-0.012).
    assert ctx["rand_ols_loo_r2"] == f"{ols['random99_g_quat_g_vel_g_omega']['loo_r2']:+.3f}"
    assert ctx["rand_2axis_ols_loo_r2"] == f"{ols['random99_g_yaw_g_omega']['loo_r2']:.3f}"
    assert ctx["reward_steps_n"] == "10,000"


def test_readme_summary_observation_rotation_sign_is_negative():
    """The +0.903 m/s observation-rotation effect occurs at -9.22 deg, never unsigned +9.22 deg."""
    from rl_locomotion_steering_vectors.publication.documents import interpolate, source_context
    from rl_locomotion_steering_vectors.publication.halfcheetah import context as hc_context

    evidence = json.loads((ROOT / "reports/ant-publication/evidence.json").read_text(encoding="utf-8"))
    ctx = {**source_context(ROOT, evidence), **hc_context(ROOT)}
    rendered = interpolate((ROOT / "docs/publication/readme-summary.md.in").read_text(encoding="utf-8"), ctx)
    assert "-9.22°" in rendered
    assert "by 9.22°" not in rendered


def test_example_table_reads_staged_output_root_during_render(tmp_path):
    """During --check, render_documents must read episode shards from output_root, not committed root/site/."""
    from rl_locomotion_steering_vectors.publication.documents import render_documents
    from rl_locomotion_steering_vectors.publication.figures import trajectory_rows

    evidence = json.loads((ROOT / "reports/ant-publication/evidence.json").read_text(encoding="utf-8"))
    stage = tmp_path / "stage"
    for cohort in (c for c in evidence["cohorts"] if c["id"] in ("validation", "fresh_audit")):
        for row in trajectory_rows(cohort):
            target = stage / "site" / row["episodesUrl"]
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = json.loads((ROOT / "site" / row["episodesUrl"]).read_text(encoding="utf-8"))
            if cohort["id"] == "validation" and row["id"] == "lateral__-0.1000":
                payload["episodes"][0]["treated"]["summary"]["y_velocity"] = 9.876
            target.write_text(json.dumps(payload), encoding="utf-8")
    render_documents(ROOT, evidence, output_root=stage)
    readme = (stage / "README.md").read_text(encoding="utf-8")
    assert "+9.876" in readme


def test_paper_cites_all_defined_references_and_has_accurate_figure_pointers():
    """Every [R#] and [E#] reference in reports/paper.md must be cited in the body without stale figure numbers."""
    text = (ROOT / "reports/paper.md").read_text(encoding="utf-8")
    body, sep, refs = text.partition("## References and detailed experiment records")
    assert sep
    defined = set(re.findall(r"^\[([RE]\d+)\]", refs, re.MULTILINE))
    cited: set[str] = set()
    for bracket in re.findall(r"\[([^\]]+)\]", body):
        cited.update(re.findall(r"\b([RE]\d+)\b", bracket))
        for prefix, start, end in re.findall(r"\b([RE])(\d+)[–-]\1?(\d+)\b", bracket):
            for idx in range(int(start), int(end) + 1):
                cited.add(f"{prefix}{idx}")
    assert defined - cited == set(), f"Uncited references in paper.md: {sorted(defined - cited)}"
    assert "Figure 2 and the three attached views" not in text


def test_fact_check_scope_paths_exist_and_classify_factcheck_modules_accurately():
    """Every concrete path in docs/fact-check-scope.json must exist and factcheck modules must not be static_check_only."""
    scope = json.loads((ROOT / "docs/fact-check-scope.json").read_text(encoding="utf-8"))
    for group in scope["groups"]:
        for loc in group["locations"]:
            if not any(ch in loc for ch in "*?[]"):
                assert (ROOT / loc).exists(), f"Missing scope location: {loc}"
        for ev in group["evidence"]:
            if not ev.startswith(("http://", "https://")) and not any(ch in ev for ch in "*?[]"):
                assert (ROOT / ev).exists(), f"Missing scope evidence: {ev}"
                assert ev != "docs/fact-check-scope.json"
    # Verify first-match classification of factcheck modules and audit_saved_claims.py.
    from fnmatch import fnmatch

    def first_group(rel: str) -> str:
        for group in scope["groups"]:
            if any(fnmatch(rel, pat) for pat in group["locations"]):
                return group["id"]
        return "unmatched"

    assert first_group("src/rl_locomotion_steering_vectors/factcheck/numerical.py") != "execution-code"
    assert first_group("scripts/audit_saved_claims.py") != "historical-audits"
    assert first_group("scripts/audit_independent_2026_12_05.py") != "historical-audits"


def test_review_report_cites_poupart_et_al_and_accurate_reward_steps():
    """render_neurips_review must cite Poupart et al. (2026), report 10,000 reward steps, and distinguish 3-axis OLS."""
    from rl_locomotion_steering_vectors.review_report import render_neurips_review

    data = json.loads((ROOT / "reports/reviews/audit-2026-12-05.json").read_text(encoding="utf-8"))
    rendered = render_neurips_review(data)
    assert "[Poupart et al., 2026]" in rendered
    assert "[Poupart, 2026]" not in rendered
    assert "10,000 live steps" in rendered
    assert "across 9,000 live steps" not in rendered
    assert "Across 9,000 live post-onset steps" not in rendered


def test_verify_documentation_publication_uses_canonical_github_repo():
    """GitHub API/raw URLs in verify_documentation_publication must target the canonical renamed repository slug."""
    from scripts import verify_documentation_publication as audit

    assert audit.GITHUB_REPO == "BurnyCoder/reinforcement-learning-locomotion-steering-vectors"
    assert audit.HF_REPO == "BurnyCoder/rl-locomotion-steering-vectors"
