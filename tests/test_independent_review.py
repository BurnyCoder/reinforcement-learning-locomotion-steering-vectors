"""Local: unit contracts for independent audit math and link checks. Global: verify audit detectors on synthetic fixtures before evaluating saved Ant data.

Sources: Owen (2007) pigeonhole bootstrap https://doi.org/10.1214/07-AOAS122 ;
Phipson & Smyth (2010) Monte Carlo rank https://doi.org/10.2202/1544-6115.1585 ;
NumPy linear algebra https://numpy.org/doc/1.26/reference/routines.linalg.html .
Synthetic fixtures test numerical mechanics only, never RL steering efficacy.
"""
from __future__ import annotations

import numpy as np
import pytest

from rl_locomotion_steering_vectors.independent_review import (
    activation_manifold_stats,
    bootstrap_rank_fragility,
    check_markdown_links,
    jacobian_block_decomposition,
    rotate_ant_observation_blocks,
    two_way_and_seed_even_summary,
    unclipped_wrench_discrepancy,
)
from rl_locomotion_steering_vectors.perception import rotate_ant_observation


def test_block_rotation_matches_full_transform_and_separates_blocks():
    """All three blocks match perception.rotate_ant_observation; single blocks leave other coordinates invariant."""
    rng = np.random.default_rng(7)
    obs = rng.uniform(-0.5, 0.5, size=(6, 105))
    obs[:, 1:5] /= np.linalg.norm(obs[:, 1:5], axis=1, keepdims=True)
    delta = np.radians(5.0)
    full = rotate_ant_observation_blocks(obs, delta, ("quat", "vel", "cfrc"))
    assert np.allclose(full, rotate_ant_observation(obs, delta), atol=1e-12)
    quat_only = rotate_ant_observation_blocks(obs, delta, ("quat",))
    assert np.array_equal(quat_only[:, 13:15], obs[:, 13:15])
    assert np.array_equal(quat_only[:, 27:105], obs[:, 27:105])
    vel_only = rotate_ant_observation_blocks(obs, delta, ("vel",))
    assert np.array_equal(vel_only[:, 1:5], obs[:, 1:5])
    assert np.array_equal(vel_only[:, 27:105], obs[:, 27:105])
    cfrc_only = rotate_ant_observation_blocks(obs, delta, ("cfrc",))
    assert np.array_equal(cfrc_only[:, :27], obs[:, :27])


def test_jacobian_decomposition_detects_jensen_shrinkage_and_additivity():
    """Non-collinear state Jacobians produce strict Jensen shrinkage E[||g(x)||] > ||E[g(x)]||."""
    obs = np.zeros((2, 105), dtype=np.float64)
    obs[:, 1] = 1.0  # Identity quaternion (w=1, x=y=z=0).
    obs[0, 13], obs[0, 14] = 1.0, 0.0  # Moving along +x -> d(vel)/dtheta points along +y.
    obs[1, 13], obs[1, 14] = 0.0, 1.0  # Moving along +y -> d(vel)/dtheta points along -x.
    # Linear map from planar velocity (obs[13:15]) into 2D activation space.
    eval_fn = lambda x: x[:, 13:15].copy()
    result = jacobian_block_decomposition(eval_fn, obs, delta=1e-3)
    vel = result["blocks"]["vel"]
    # Per-state derivatives are (0, 1) and (-1, 0): each has norm 1, mean is (-0.5, 0.5) with norm sqrt(0.5).
    assert vel["avg_state_norm"] == pytest.approx(1.0, rel=1e-4)
    assert vel["mean_norm"] == pytest.approx(np.sqrt(0.5), rel=1e-4)
    assert vel["jensen_ratio"] == pytest.approx(np.sqrt(2.0), rel=1e-4)
    assert result["blocks"]["quat"]["mean_norm"] == pytest.approx(0.0, abs=1e-12)
    assert result["blocks"]["cfrc"]["mean_norm"] == pytest.approx(0.0, abs=1e-12)


def test_unclipped_wrench_discrepancy_zero_when_unsaturated_and_nonzero_when_clipped():
    """clip(R clip(f)) equals clip(R f) strictly inside (-1, 1), and diverges when true |f| > 1."""
    obs = np.zeros((2, 105), dtype=np.float64)
    obs[:, 1] = 1.0
    raw_cfrc = np.zeros((2, 13, 6), dtype=np.float64)
    raw_cfrc[0, 0, 3], raw_cfrc[0, 0, 4] = 0.4, 0.3  # Unsaturated state.
    raw_cfrc[1, 0, 3], raw_cfrc[1, 0, 4] = 2.0, -0.5  # Saturated x-force clipped to 1.0 in obs.
    obs[:, 27:105] = np.clip(raw_cfrc.reshape(2, 78), -1.0, 1.0)
    delta = -0.160876
    report = unclipped_wrench_discrepancy(obs, raw_cfrc, delta, eval_fn=lambda x: x[:, 27:33])
    assert report["n_states"] == 2
    assert report["n_states_differing"] == 1
    assert report["fraction_differing"] == pytest.approx(0.5)
    assert report["max_obs_linf_diff"] > 0.05
    assert report["activation_max_l2_diff"] > 0.05
    # Verify unsaturated-only subset produces exact zero discrepancy.
    clean = unclipped_wrench_discrepancy(obs[:1], raw_cfrc[:1], delta, eval_fn=lambda x: x[:, 27:33])
    assert clean["n_states_differing"] == 0
    assert clean["max_obs_linf_diff"] == pytest.approx(0.0, abs=1e-12)


def test_activation_manifold_stats_participation_ratio_and_post_relu_negativity():
    """Low-rank ReLU activations produce exact participation ratio, top-k PC energy, and negative post-ReLU count."""
    # 100 samples in 4D: unit 0 varies linearly in [0, 2], unit 1 is 0 (dead), units 2-3 are 0.
    t = np.linspace(0.0, 2.0, 100)
    acts = np.zeros((100, 4), dtype=np.float64)
    acts[:, 0] = t
    vectors = {"on_manifold": np.array([1.0, 0.0, 0.0, 0.0]), "dead_axis": np.array([0.0, 1.0, 0.0, 0.0])}
    stats = activation_manifold_stats(acts, vectors, alpha=-0.5, top_ks=(1, 2))
    assert stats["dead_units"] == 3 and stats["active_gt_0"] == 1
    assert stats["participation_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert stats["vectors"]["on_manifold"]["pc_energy"]["1"] == pytest.approx(1.0, abs=1e-12)
    assert stats["vectors"]["dead_axis"]["pc_energy"]["1"] == pytest.approx(0.0, abs=1e-12)
    assert stats["vectors"]["dead_axis"]["dead_norm_fraction"] == pytest.approx(1.0, abs=1e-12)
    # Adding -0.5 * [0, 1, 0, 0] turns all 100 entries of unit 1 negative (25% of all 400 entries).
    assert stats["vectors"]["dead_axis"]["neg_post_relu_fraction"] == pytest.approx(0.25, abs=1e-12)


def test_bootstrap_rank_fragility_and_two_way_even_summary():
    """Tie-adjacent primary yields ~50% exceedance; strictly positive matrix yields positive two-way CI."""
    # Primary mean is 1.0 across 10 seeds; 4 nulls have mean 2.0, 1 null matches primary with opposite jitter, 94 nulls are 0.
    primary = np.array([1.0, 1.2, 0.8, 1.1, 0.9, 1.0, 1.2, 0.8, 1.1, 0.9])
    nulls = np.zeros((99, 10), dtype=np.float64)
    nulls[:4, :] = 2.0
    nulls[4, :] = np.array([1.0, 0.8, 1.2, 0.9, 1.1, 1.0, 0.8, 1.2, 0.9, 1.1]) - 0.001
    frag = bootstrap_rank_fragility(primary, nulls, threshold=0.05, resamples=2000, seed=123)
    assert frag["observed_rank"] == pytest.approx(0.05)
    assert 0.2 < frag["prob_gt_threshold"] < 0.8
    assert frag["prob_le_threshold"] + frag["prob_gt_threshold"] == pytest.approx(1.0)
    even = np.full((10, 12), 0.15) + np.random.default_rng(5).normal(0, 0.02, size=(10, 12))
    ev = two_way_and_seed_even_summary(even, resamples=1000, seed=123)
    assert ev["n_directions"] == 10 and ev["positive_directions"] == 10
    assert ev["seed_ci95"][0] > 0.0 and ev["two_way_ci95"][0] > 0.0


def test_check_markdown_links_catches_broken_local_and_forbidden_urls(tmp_path):
    """Link auditor reports broken local targets and forbidden stale repository URLs accurately."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/real.md").write_text("# Real\n", encoding="utf-8")
    md = tmp_path / "README.md"
    md.write_text(
        "[ok](docs/real.md#sec) [broken](docs/missing.md) "
        "[stale](https://github.com/BurnyCoder/rl-locomotion-steering-vectors/commit/123) "
        "[web](https://arxiv.org/abs/2312.06681)\n",
        encoding="utf-8",
    )
    report = check_markdown_links(tmp_path, [md])
    assert len(report["broken_local"]) == 1 and report["broken_local"][0]["target"] == "docs/missing.md"
    assert len(report["forbidden_urls"]) == 1 and "rl-locomotion-steering-vectors" in report["forbidden_urls"][0]["url"]
    assert "https://arxiv.org/abs/2312.06681" in report["external_urls"]


def test_saved_review_renders_deterministically_without_placeholders():
    """Saved audit JSON renders byte-identical NeurIPS review Markdown with no unreplaced template tokens."""
    import json
    from pathlib import Path
    from rl_locomotion_steering_vectors.review_report import render_neurips_review

    root = Path(__file__).resolve().parents[1]
    audit_path = root / "reports/reviews/audit-2026-12-05.json"
    review_path = root / "reports/reviews/neurips-adversarial-review-2026-12-05.md"
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    rendered = render_neurips_review(data)
    assert rendered == render_neurips_review(data)
    assert "{{" not in rendered and "}}" not in rendered
    assert rendered == review_path.read_text(encoding="utf-8")


def test_evidence_exposes_perceived_heading_odd_even_and_independent_review():
    """Generated evidence populates perceived_heading oddEven and compact 2026-12-05 audit diagnostics."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    evidence = json.loads((root / "reports/ant-publication/evidence.json").read_text(encoding="utf-8"))
    fresh = next(c for c in evidence["cohorts"] if c["id"] == "fresh_audit")
    ph_arms = [row for row in fresh["conditions"] if row["vector"] == "perceived_heading"]
    assert len(ph_arms) == 2
    for arm in ph_arms:
        assert arm["oddEven"] is not None
        assert arm["oddEven"]["odd"] == pytest.approx(-0.908423, abs=1e-4)
        assert arm["oddEven"]["even"] == pytest.approx(-0.004956, abs=1e-4)
    assert evidence["independent_review"]["audit_date"] == "2026-12-05"
    assert evidence["independent_review"]["p2_itt_rank"] == pytest.approx(0.06)
