"""Local: independent scientific, mechanistic, runtime, and statistical audit functions.
Global: verify Ant world-Y steering findings from raw arrays and the live frozen policy without trusting prior audits.

Sources:
- Contrastive Activation Addition (Panickssery et al., 2024): https://arxiv.org/abs/2312.06681
- Gymnasium Ant-v5 observations, reward, and termination (v1.0.0):
  https://github.com/Farama-Foundation/Gymnasium/blob/v1.0.0/gymnasium/envs/mujoco/ant_v5.py
- MuJoCo 3.1.5 cfrc_ext and floating-body velocity frames:
  https://mujoco.readthedocs.io/en/3.1.5/APIreference/APItypes.html#mjdata
  https://mujoco.readthedocs.io/en/3.1.5/overview.html#floating-objects
- Phipson & Smyth (2010) Monte Carlo permutation/rank formula: https://doi.org/10.2202/1544-6115.1585
- Owen (2007) two-way (pigeonhole) bootstrap for crossed arrays: https://doi.org/10.1214/07-AOAS122
- Efron (1987) BCa bootstrap intervals: https://doi.org/10.1080/01621459.1987.10478410
- SciPy 1.14.1 stats (bootstrap, permutation_test, wilcoxon, spearmanr):
  https://docs.scipy.org/doc/scipy-1.14.1/reference/stats.html
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from scipy import stats

from .perception import (
    CONTACT_FORCES,
    CONTACT_LIMIT,
    LINEAR_VELOCITY,
    QUATERNION,
    _rotate_planar,
    feature_gradient,
    first_relu,
    perceived_heading_gradient,
)
from .storage import load_arrays

LOGGER = logging.getLogger(__name__)
AUDIT_SEED = 20261205
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
BARE_URL_RE = re.compile(r"https?://[^\s<>)\"']+")


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    """Local: cosine similarity in float64; global: compare directions independently of scaling."""
    a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(a64)), float(np.linalg.norm(b64))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    return float(np.clip((a64 @ b64) / (na * nb), -1.0, 1.0))


def rotate_ant_observation_blocks(
    observation: np.ndarray,
    delta: float,
    blocks: tuple[str, ...],
    *,
    clip_wrenches: bool = True,
) -> np.ndarray:
    """Local: rotate named Ant-v5 observation blocks by yaw delta; global: isolate quaternion, velocity, and wrench sensitivity."""
    rotated = np.array(observation, dtype=np.float64, copy=True)
    if rotated.shape[-1] != 105:
        raise ValueError("expected Ant-v5 observations with 105 elements")
    valid = {"quat", "vel", "cfrc"}
    unknown = set(blocks) - valid
    if unknown:
        raise ValueError(f"unknown Ant observation blocks: {sorted(unknown)}")
    if "quat" in blocks:
        # Hamilton product q_yaw ⊗ q with q_yaw = (cos(delta/2), 0, 0, sin(delta/2)).
        w, z = np.cos(delta / 2.0), np.sin(delta / 2.0)
        q = rotated[..., QUATERNION].copy()
        rotated[..., QUATERNION] = np.stack(
            [
                w * q[..., 0] - z * q[..., 3],
                w * q[..., 1] - z * q[..., 2],
                w * q[..., 2] + z * q[..., 1],
                w * q[..., 3] + z * q[..., 0],
            ],
            axis=-1,
        )
    if "vel" in blocks:
        vel = rotated[..., LINEAR_VELOCITY]
        vel[..., 0], vel[..., 1] = _rotate_planar(vel[..., 0].copy(), vel[..., 1].copy(), delta)
    if "cfrc" in blocks:
        wrench = rotated[..., CONTACT_FORCES].reshape(*rotated.shape[:-1], 13, 6)
        for start in (0, 3):  # Rotation (torque) then translation (force); z components are yaw-invariant.
            wrench[..., start], wrench[..., start + 1] = _rotate_planar(
                wrench[..., start].copy(), wrench[..., start + 1].copy(), delta
            )
        flat = wrench.reshape(*rotated.shape[:-1], 78)
        rotated[..., CONTACT_FORCES] = np.clip(flat, -CONTACT_LIMIT, CONTACT_LIMIT) if clip_wrenches else flat
    return rotated


def jacobian_block_decomposition(
    eval_fn: Callable[[np.ndarray], np.ndarray],
    observations: np.ndarray,
    *,
    delta: float = float(np.radians(2.0)),
    reference_vectors: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Local: central-difference Jacobians per observation block; global: measure Jensen norm shrinkage and block cosines."""
    obs = np.asarray(observations, dtype=np.float64)
    specs = {
        "all": ("quat", "vel", "cfrc"),
        "quat": ("quat",),
        "vel": ("vel",),
        "cfrc": ("cfrc",),
        "quat_vel": ("quat", "vel"),
    }
    means: dict[str, np.ndarray] = {}
    blocks: dict[str, Any] = {}
    for name, active in specs.items():
        plus = np.asarray(eval_fn(rotate_ant_observation_blocks(obs, delta, active)), dtype=np.float64)
        minus = np.asarray(eval_fn(rotate_ant_observation_blocks(obs, -delta, active)), dtype=np.float64)
        per_state = (plus - minus) / (2.0 * delta)
        mean_g = per_state.mean(axis=0)
        means[name] = mean_g
        mean_norm = float(np.linalg.norm(mean_g))
        state_norms = np.linalg.norm(per_state, axis=1)
        avg_state_norm = float(state_norms.mean())
        rms_state_norm = float(np.sqrt(np.mean(np.square(state_norms))))
        valid = state_norms > 1e-12
        avg_cos = float(((per_state[valid] @ mean_g) / (state_norms[valid] * mean_norm)).mean()) if (valid.any() and mean_norm > 1e-12) else 0.0
        entry: dict[str, Any] = {
            "mean_norm": mean_norm,
            "avg_state_norm": avg_state_norm,
            "rms_state_norm": rms_state_norm,
            "jensen_ratio": (avg_state_norm / mean_norm) if mean_norm > 1e-12 else None,
            "avg_state_cosine": avg_cos,
        }
        if reference_vectors:
            entry["cosines"] = {ref_name: _cos(ref_vec, mean_g) for ref_name, ref_vec in reference_vectors.items()}
        blocks[name] = entry
    pairwise = {
        f"{a}__vs__{b}": _cos(means[a], means[b])
        for idx, a in enumerate(specs)
        for b in list(specs)[idx + 1 :]
    }
    return {"delta_rad": float(delta), "n_states": int(len(obs)), "blocks": blocks, "pairwise_cosines": pairwise, "mean_vectors": means}


def unclipped_wrench_discrepancy(
    observations: np.ndarray,
    raw_cfrc_ext: np.ndarray,
    delta: float,
    eval_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Local: compare clip(R clip(f)) against exact clip(R f); global: quantify actual impact of Ant-v5 wrench clipping."""
    obs = np.asarray(observations, dtype=np.float64)
    raw = np.asarray(raw_cfrc_ext, dtype=np.float64)
    if obs.shape[0] != raw.shape[0] or obs.shape[-1] != 105 or raw.shape[1:] != (13, 6):
        raise ValueError("expected aligned (N, 105) observations and (N, 13, 6) raw cfrc_ext")
    # Historical comparator: rotates already-clipped obs[:, 27:105], then re-clips to [-1, 1].
    hist_rot = rotate_ant_observation_blocks(obs, delta, ("quat", "vel", "cfrc"), clip_wrenches=True)
    # Exact physical wrench rotation: substitute unclipped cfrc_ext, rotate, then clip once.
    unclipped_obs = obs.copy()
    unclipped_obs[:, CONTACT_FORCES] = raw.reshape(len(obs), 78)
    exact_rot = rotate_ant_observation_blocks(unclipped_obs, delta, ("quat", "vel", "cfrc"), clip_wrenches=True)
    diff_obs = hist_rot - exact_rot
    obs_linf = np.max(np.abs(diff_obs), axis=1)
    obs_l2 = np.linalg.norm(diff_obs, axis=1)
    differing = obs_linf > 1e-12
    # Check states that had any planar raw channel at or exceeding 1.0 (>= CONTACT_LIMIT) before rotation.
    planar_clipped = np.any(np.abs(raw[:, :, [0, 1, 3, 4]]) >= CONTACT_LIMIT, axis=(1, 2))
    report: dict[str, Any] = {
        "delta_rad": float(delta),
        "n_states": int(len(obs)),
        "n_states_planar_clipped": int(planar_clipped.sum()),
        "fraction_planar_clipped": float(planar_clipped.mean()),
        "n_states_differing": int(differing.sum()),
        "fraction_differing": float(differing.mean()),
        "max_obs_linf_diff": float(obs_linf.max()) if len(obs_linf) else 0.0,
        "mean_obs_l2_diff": float(obs_l2.mean()) if len(obs_l2) else 0.0,
        "max_obs_l2_diff": float(obs_l2.max()) if len(obs_l2) else 0.0,
    }
    if eval_fn is not None:
        h_hist = np.asarray(eval_fn(hist_rot), dtype=np.float64)
        h_exact = np.asarray(eval_fn(exact_rot), dtype=np.float64)
        h_diff = h_hist - h_exact
        h_l2 = np.linalg.norm(h_diff, axis=1)
        h_base = np.asarray(eval_fn(obs), dtype=np.float64)
        shift_exact = np.linalg.norm(h_exact - h_base, axis=1)
        report.update(
            activation_mean_l2_diff=float(h_l2.mean()),
            activation_max_l2_diff=float(h_l2.max()),
            activation_mean_shift_exact=float(shift_exact.mean()),
            activation_relative_mean_diff=float(h_l2.mean() / shift_exact.mean()) if shift_exact.mean() > 1e-12 else None,
            mean_shift_cosine=_cos((h_hist - h_base).mean(axis=0), (h_exact - h_base).mean(axis=0)),
        )
    return report


def activation_manifold_stats(
    activations: np.ndarray,
    vectors: dict[str, np.ndarray],
    *,
    alpha: float = -0.1,
    top_ks: tuple[int, ...] = (1, 5, 10, 20, 50, 100),
) -> dict[str, Any]:
    """Local: eigenspectrum, PC energy, and post-ReLU negativity; global: test on-manifold vs. isotropic null mismatch."""
    acts = np.asarray(activations, dtype=np.float64)
    if acts.ndim != 2 or acts.shape[0] < 2:
        raise ValueError("activations must be 2D with at least 2 rows")
    dim = acts.shape[1]
    active_frac = (acts > 0.0).mean(axis=0)
    centered = acts - acts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / len(centered)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eigvecs = eigvecs[:, ::-1]
    total_var = float(eigvals.sum())
    pr = float((total_var ** 2) / np.square(eigvals).sum()) if total_var > 1e-15 else 0.0
    ks = [k for k in top_ks if k <= dim]
    cum_var = {str(k): float(eigvals[:k].sum() / total_var) if total_var > 1e-15 else 0.0 for k in ks}
    # Subsample activations for fast exact post-ReLU negativity check when array is large.
    sample = acts[:: max(1, len(acts) // 5500)] if len(acts) > 10_000 else acts
    dead_mask = active_frac == 0.0
    vec_stats: dict[str, Any] = {}
    for name, vec in vectors.items():
        v = np.asarray(vec, dtype=np.float64)
        norm = float(np.linalg.norm(v))
        u = v / norm if norm > 1e-15 else np.zeros_like(v)
        proj_sq = np.square(u @ eigvecs)
        pc_energy = {str(k): float(proj_sq[:k].sum()) for k in ks}
        dead_frac = float(np.linalg.norm(v[dead_mask]) / norm) if (dead_mask.any() and norm > 1e-15) else 0.0
        neg_frac = float(((sample + alpha * v) < 0.0).mean())
        vec_stats[name] = {
            "norm": norm,
            "pc_energy": pc_energy,
            "dead_norm_fraction": dead_frac,
            "neg_post_relu_fraction": neg_frac,
        }
    return {
        "n_samples": int(acts.shape[0]),
        "dimension": int(dim),
        "active_gt_0": int((active_frac > 0.0).sum()),
        "active_gt_1pct": int((active_frac > 0.01).sum()),
        "active_gt_50pct": int((active_frac > 0.5).sum()),
        "dead_units": int(dead_mask.sum()),
        "total_variance": total_var,
        "pooled_rms": float(np.sqrt(total_var)),
        "participation_ratio": pr,
        "cumulative_variance": cum_var,
        "alpha_checked": float(alpha),
        "vectors": vec_stats,
    }


def bootstrap_rank_fragility(
    primary_per_seed: np.ndarray,
    null_matrix: np.ndarray,
    *,
    threshold: float = 0.05,
    resamples: int = 10_000,
    seed: int = AUDIT_SEED,
) -> dict[str, Any]:
    """Local: joint-seed bootstrap of a Monte Carlo comparison rank; global: quantify reset-sampling fragility near a decision boundary."""
    prim = np.asarray(primary_per_seed, dtype=np.float64)
    nulls = np.asarray(null_matrix, dtype=np.float64)
    if prim.ndim != 1 or nulls.ndim != 2 or nulls.shape[1] != prim.size:
        raise ValueError("expected primary (n_seeds,) and null_matrix (k_null, n_seeds)")
    k_null, n_seeds = nulls.shape
    obs_prim = float(abs(prim.mean()))
    obs_null = np.abs(nulls.mean(axis=1))
    observed_rank = float((1 + int(np.sum(obs_null >= obs_prim))) / (k_null + 1))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seeds, size=(resamples, n_seeds))
    prim_b = np.abs(prim[idx].mean(axis=1))
    # Compute in chunks so memory stays modest for large (k_null, resamples, n_seeds).
    exceed = np.zeros(resamples, dtype=np.int64)
    for row in nulls:
        exceed += (np.abs(row[idx].mean(axis=1)) >= prim_b)
    ranks = (1.0 + exceed) / (k_null + 1.0)
    return {
        "n_seeds": int(n_seeds),
        "k_null": int(k_null),
        "observed_primary_abs_mean": obs_prim,
        "observed_rank": observed_rank,
        "threshold": float(threshold),
        "prob_le_threshold": float((ranks <= threshold + 1e-15).mean()),
        "prob_gt_threshold": float((ranks > threshold + 1e-15).mean()),
        "quantiles": {
            label: float(val)
            for label, val in zip(
                ("q025", "q25", "q50", "q75", "q975"),
                np.quantile(ranks, [0.025, 0.25, 0.5, 0.75, 0.975]),
            )
        },
        "resamples": int(resamples),
        "seed": int(seed),
    }


def two_way_and_seed_even_summary(
    even_matrix: np.ndarray,
    *,
    resamples: int = 10_000,
    seed: int = AUDIT_SEED,
) -> dict[str, Any]:
    """Local: joint-seed and Owen (2007) two-way pigeonhole bootstrap CIs; global: test shared-baseline even drift accurately."""
    mat = np.asarray(even_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError("expected 2D (n_directions, n_seeds) matrix with at least 2 rows and 2 cols")
    k_dir, n_seeds = mat.shape
    dir_means = mat.mean(axis=1)
    seed_means = mat.mean(axis=0)
    rng = np.random.default_rng(seed)
    c_idx = rng.integers(0, n_seeds, size=(resamples, n_seeds))
    r_idx = rng.integers(0, k_dir, size=(resamples, k_dir))
    seed_boot = seed_means[c_idx].mean(axis=1)
    # Owen (2007) pigeonhole bootstrap independently resamples row and column factors.
    two_way_boot = np.array([mat[r][:, c].mean() for r, c in zip(r_idx, c_idx)], dtype=np.float64)
    return {
        "n_directions": int(k_dir),
        "n_seeds": int(n_seeds),
        "mean": float(mat.mean()),
        "median_direction_mean": float(np.median(dir_means)),
        "min_direction_mean": float(dir_means.min()),
        "max_direction_mean": float(dir_means.max()),
        "positive_directions": int((dir_means > 0.0).sum()),
        "seed_ci95": np.quantile(seed_boot, [0.025, 0.975]).tolist(),
        "two_way_ci95": np.quantile(two_way_boot, [0.025, 0.975]).tolist(),
        "resamples": int(resamples),
        "seed": int(seed),
    }


def check_markdown_links(
    root: Path,
    files: list[Path],
    *,
    forbidden_patterns: tuple[str, ...] = ("github.com/BurnyCoder/rl-locomotion-steering-vectors",),
) -> dict[str, Any]:
    """Local: audit local relative links and collect external URLs; global: detect broken/stale repository references."""
    root = Path(root).resolve()
    broken_local: list[dict[str, Any]] = []
    forbidden_urls: list[dict[str, Any]] = []
    external_urls: dict[str, list[str]] = {}
    for file_path in files:
        resolved_file = Path(file_path).resolve()
        rel_file = resolved_file.relative_to(root).as_posix()
        text = resolved_file.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for match in LINK_RE.finditer(line):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    if target.startswith(("http://", "https://")) and "{{" not in target and "}}" not in target:
                        clean_url = target.rstrip(".,;:")
                        external_urls.setdefault(clean_url, [])
                        if rel_file not in external_urls[clean_url]:
                            external_urls[clean_url].append(rel_file)
                    continue
                if "{{" in target or "}}" in target:
                    continue
                if rel_file.endswith(".md.in"):
                    continue  # Template links are relative to their rendered destination paths, checked via rendered outputs.
                local_target = target.split("#", 1)[0].split("?", 1)[0]
                if not local_target:
                    continue
                candidate = (resolved_file.parent / local_target).resolve()
                if not candidate.exists():
                    broken_local.append({"file": rel_file, "line": line_no, "target": target})
            for url_match in BARE_URL_RE.finditer(line):
                clean_url = url_match.group(0).rstrip(".,;:`'\"")
                if "{{" in clean_url or "}}" in clean_url:
                    continue
                external_urls.setdefault(clean_url, [])
                if rel_file not in external_urls[clean_url]:
                    external_urls[clean_url].append(rel_file)
                for pattern in forbidden_patterns:
                    if pattern in clean_url:
                        forbidden_urls.append({"file": rel_file, "line": line_no, "url": clean_url, "pattern": pattern})
    return {
        "files_checked": len(files),
        "broken_local": broken_local,
        "forbidden_urls": forbidden_urls,
        "external_urls": dict(sorted(external_urls.items())),
    }


def _fast_npz_summary(path: Path, warmup: int = 100, horizon: int = 1000) -> dict[str, Any]:
    """Local: read only scalar/1D arrays from one NPZ; global: audit 5,020 episodes fast without decompressing obs/actions."""
    with np.load(path, allow_pickle=False) as arc:
        length = int(arc["length"])
        dt = float(arc["dt"])
        terminated = bool(arc["terminated"])
        onset_hash = str(arc["onset_hash"])
        seed = int(arc["seed"])
        xv = np.asarray(arc["x_velocity"], dtype=np.float64)
        yv = np.asarray(arc["y_velocity"], dtype=np.float64)
        eff = np.asarray(arc["effort"], dtype=np.float64)
        rew = np.asarray(arc["reward"], dtype=np.float64)
        inv = np.asarray(arc["inversion"], dtype=np.float64)
        bad = np.asarray(arc["bad_contact"], dtype=np.float64)
        height = np.asarray(arc["height"], dtype=np.float64)
        yaw_rate = np.asarray(arc["yaw_rate"], dtype=np.float64)
    prefix_only = length <= warmup
    post = slice(warmup, length)
    mean_or_0 = lambda arr: 0.0 if prefix_only else float(arr[post].mean())
    inv_m, bad_m = mean_or_0(inv), mean_or_0(bad)
    phys_fail = bool(inv_m > 0.05 or bad_m > 0.05)
    failure = float(terminated or prefix_only or phys_fail)
    itt_steps = horizon - warmup
    return {
        "seed": seed,
        "length": length,
        "dt": dt,
        "terminated": terminated,
        "onset_hash": onset_hash,
        "prefix_only": prefix_only,
        "failure": failure,
        "x_velocity": mean_or_0(xv),
        "y_velocity": mean_or_0(yv),
        "yaw_rate": mean_or_0(yaw_rate),
        "effort": mean_or_0(eff),
        "reward": mean_or_0(rew),
        "inversion": inv_m,
        "bad_contact": bad_m,
        "height": mean_or_0(height),
        "final_height": float(height[-1]) if len(height) else 0.0,
        "total_return": float(rew.sum()),
        "y_displacement": 0.0 if prefix_only else float(yv[post].sum() * dt),
        # Intent-to-treat fixed-horizon average: zeros after early death over all (horizon - warmup) steps.
        "y_velocity_itt": 0.0 if prefix_only else float(yv[post].sum() / itt_steps),
        "x_velocity_itt": 0.0 if prefix_only else float(xv[post].sum() / itt_steps),
        "yv_post": yv[post] if not prefix_only else np.empty(0, dtype=np.float64),
    }


def _paired_ci_and_tests(diffs: np.ndarray, seed: int = AUDIT_SEED, resamples: int = 10_000) -> dict[str, Any]:
    """Local: SciPy percentile, BCa, sign-flip, and Wilcoxon tests; global: independent confirmation of statistical claims."""
    d = np.asarray(diffs, dtype=np.float64)
    pct = stats.bootstrap((d,), np.mean, n_resamples=resamples, method="percentile", random_state=seed).confidence_interval
    bca = stats.bootstrap((d,), np.mean, n_resamples=resamples, method="BCa", random_state=seed).confidence_interval
    flip = stats.permutation_test((d,), np.mean, permutation_type="samples", n_resamples=resamples, random_state=seed)
    nz = d[d != 0.0]
    wilc = float(stats.wilcoxon(nz).pvalue) if nz.size else 1.0
    return {
        "n": int(d.size),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "sd": float(d.std(ddof=1)),
        "percentile_ci": [float(pct.low), float(pct.high)],
        "bca_ci": [float(bca.low), float(bca.high)],
        "sign_flip_p": float(flip.pvalue),
        "wilcoxon_p": wilc,
        "positive_pairs": int((d > 0).sum()),
        "negative_pairs": int((d < 0).sum()),
        "zero_pairs": int((d == 0).sum()),
    }


def audit_ant_and_hc_raw(root: Path) -> dict[str, Any]:
    """Local: independently recompute Ant 005, fresh audit, and HalfCheetah 001-004 metrics from raw episodes."""
    root = Path(root).resolve()
    ant_run = root / "runs/ant-classic-005"
    audit_run = root / "runs/ant-005-independent-audit/episodes/audit"
    results = json.loads((root / "reports/ant-classic-005/results.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "reports/ant-classic-005/manifest.json").read_text(encoding="utf-8"))
    saved_audit = json.loads((root / "reports/ant-classic-005-independent-audit/audit.json").read_text(encoding="utf-8"))

    # 0. Ant 005 validation (88 conditions, 10 seeds): verify raw means and selection rule against selection.json.
    val_seeds = manifest["seed_splits"]["validation"]
    base_val = {s: _fast_npz_summary(ant_run / "episodes/validation/baseline" / f"{s}.npz") for s in val_seeds}
    selection = json.loads((root / "reports/ant-classic-005/selection.json").read_text(encoding="utf-8"))
    val_max_diff = 0.0
    val_onset_mismatches = 0
    for row in results["validation"]:
        cond = f"{row['vector']}__{row['alpha']:+.4f}"
        arm = {s: _fast_npz_summary(ant_run / "episodes/validation" / cond / f"{s}.npz") for s in val_seeds}
        if not all(base_val[s]["onset_hash"] == arm[s]["onset_hash"] for s in val_seeds):
            val_onset_mismatches += 1
        key = "yaw_rate" if row["behavior"] == "turning" else "y_velocity"
        val_diff = float(np.mean([arm[s][key] - base_val[s][key] for s in val_seeds]))
        val_max_diff = max(val_max_diff, abs(val_diff - row["effect"]["effect"]))
    # Independently check selection rule: largest eligible primary |effect|, preferring smaller |alpha| within 5%.
    elig_prim = [r for r in results["validation"] if r["vector"] == r["behavior"] and r["effect"]["gate"]]
    sel_match = False
    if elig_prim:
        best_abs = max(abs(r["effect"]["effect"]) for r in elig_prim)
        within_5pct = [r for r in elig_prim if abs(r["effect"]["effect"]) >= 0.95 * best_abs]
        recomputed_choice = min(within_5pct, key=lambda r: (abs(r["alpha"]), -abs(r["effect"]["effect"])))
        saved_choice = next(c for c in selection["conditions"] if c["role"] == "candidate")
        sel_match = (recomputed_choice["vector"] == saved_choice["vector"] and abs(recomputed_choice["alpha"] - saved_choice["alpha"]) < 1e-12)
    val_check = {
        "n_validation_conditions": len(results["validation"]),
        "n_seeds": len(val_seeds),
        "onset_mismatches": val_onset_mismatches,
        "max_abs_effect_diff": val_max_diff,
        "n_eligible_primary": len(elig_prim),
        "selection_rule_matches_saved": sel_match,
    }

    # 1. Ant 005 confirmation (30 pairs): verify exact metrics, failures, prefix-only, and ITT / matched-horizon estimands.
    conf_seeds = manifest["seed_splits"]["confirmation"]
    base_conf = {s: _fast_npz_summary(ant_run / "episodes/confirmation/baseline" / f"{s}.npz") for s in conf_seeds}
    conf_checks: dict[str, Any] = {}
    for row in results["confirmation"]:
        cond = f"{row['vector']}__{row['alpha']:+.4f}"
        arm = {s: _fast_npz_summary(ant_run / "episodes/confirmation" / cond / f"{s}.npz") for s in conf_seeds}
        onset_ok = all(base_conf[s]["onset_hash"] == arm[s]["onset_hash"] for s in conf_seeds)
        diffs_vy = np.array([arm[s]["y_velocity"] - base_conf[s]["y_velocity"] for s in conf_seeds])
        diffs_itt = np.array([arm[s]["y_velocity_itt"] - base_conf[s]["y_velocity_itt"] for s in conf_seeds])
        diffs_disp = np.array([arm[s]["y_displacement"] - base_conf[s]["y_displacement"] for s in conf_seeds])
        # Reproduce exact original 2,000-resample percentile bootstrap (seed 720).
        draws = np.random.default_rng(720).integers(0, len(conf_seeds), size=(2000, len(conf_seeds)))
        orig_ci = np.quantile(diffs_vy[draws].mean(axis=1), [0.025, 0.975]).tolist()
        base_vx = float(np.mean([base_conf[s]["x_velocity"] for s in conf_seeds]))
        arm_vx = float(np.mean([arm[s]["x_velocity"] for s in conf_seeds]))
        base_eff = float(np.mean([base_conf[s]["effort"] for s in conf_seeds]))
        arm_eff = float(np.mean([arm[s]["effort"] for s in conf_seeds]))
        base_rew = float(np.mean([base_conf[s]["reward"] for s in conf_seeds]))
        arm_rew = float(np.mean([arm[s]["reward"] for s in conf_seeds]))
        failed_base = [s for s in conf_seeds if base_conf[s]["failure"] > 0]
        failed_arm = [s for s in conf_seeds if arm[s]["failure"] > 0]
        conf_checks[cond] = {
            "onset_all_equal": onset_ok,
            "effect_mean": float(diffs_vy.mean()),
            "saved_effect_diff": abs(float(diffs_vy.mean()) - row["effect"]["effect"]),
            "orig_ci95": orig_ci,
            "saved_ci_max_diff": float(np.max(np.abs(np.array(orig_ci) - np.array(row["effect"]["ci95"])))),
            "forward_speed_retention_pct": 100.0 * arm_vx / base_vx,
            "effort_change_pct": 100.0 * (arm_eff / base_eff - 1.0),
            "baseline_reward": base_rew,
            "treated_reward": arm_rew,
            "failed_seeds_baseline": failed_base,
            "failed_seeds_treated": failed_arm,
            "y_velocity_itt_mean": float(diffs_itt.mean()),
            "y_velocity_itt_ci95": _paired_ci_and_tests(diffs_itt, seed=AUDIT_SEED, resamples=5000)["bca_ci"],
            "y_displacement_mean": float(diffs_disp.mean()),
            "x_distance_retention_pct": 100.0 * float(np.mean([arm[s]["x_velocity_itt"] for s in conf_seeds])) / float(np.mean([base_conf[s]["x_velocity_itt"] for s in conf_seeds])),
        }
        if cond == "lateral__-0.1000":
            # Detailed per-seed table for all failing episodes in either arm + alternative estimands.
            common_diffs = []
            for s in conf_seeds:
                n_common = min(len(base_conf[s]["yv_post"]), len(arm[s]["yv_post"]))
                if n_common > 0:
                    common_diffs.append(float(arm[s]["yv_post"][:n_common].mean() - base_conf[s]["yv_post"][:n_common].mean()))
            conf_checks[cond]["matched_horizon_n29"] = _paired_ci_and_tests(np.array(common_diffs), seed=AUDIT_SEED, resamples=5000)
            non_prefix = np.array([arm[s]["y_velocity"] - base_conf[s]["y_velocity"] for s in conf_seeds if not base_conf[s]["prefix_only"] and not arm[s]["prefix_only"]])
            both_surv = np.array([arm[s]["y_velocity"] - base_conf[s]["y_velocity"] for s in conf_seeds if base_conf[s]["failure"] == 0 and arm[s]["failure"] == 0])
            loo_means = [(diffs_vy.sum() - diffs_vy[i]) / (len(diffs_vy) - 1) for i in range(len(diffs_vy))]
            conf_checks[cond]["excluding_prefix_only_n29"] = _paired_ci_and_tests(non_prefix, seed=AUDIT_SEED, resamples=5000)
            conf_checks[cond]["both_arms_survive_n23"] = _paired_ci_and_tests(both_surv, seed=AUDIT_SEED, resamples=5000)
            conf_checks[cond]["trimmed_10pct_mean"] = float(stats.trim_mean(diffs_vy, 0.1))
            conf_checks[cond]["leave_one_out_range"] = [float(min(loo_means)), float(max(loo_means))]
            conf_checks[cond]["failing_episode_details"] = [
                {
                    "seed": s,
                    "baseline_length": base_conf[s]["length"],
                    "baseline_final_height": base_conf[s]["final_height"],
                    "baseline_vy": base_conf[s]["y_velocity"],
                    "baseline_failed": bool(base_conf[s]["failure"]),
                    "treated_length": arm[s]["length"],
                    "treated_final_height": arm[s]["final_height"],
                    "treated_inversion": arm[s]["inversion"],
                    "treated_vy": arm[s]["y_velocity"],
                    "treated_failed": bool(arm[s]["failure"]),
                }
                for s in sorted(set(failed_base) | set(failed_arm))
            ]

    # 2. Fresh audit cohort (20 seeds, 251 arms = 5,020 episodes): full onset check + raw P1/P2/S1/S2/M1/M2 & alternative P2 ranks.
    fresh_seeds = list(range(540000, 540020))
    base_fresh = {s: _fast_npz_summary(audit_run / "baseline" / f"{s}.npz") for s in fresh_seeds}
    base_fresh_vy = np.array([base_fresh[s]["y_velocity"] for s in fresh_seeds])
    base_fresh_itt = np.array([base_fresh[s]["y_velocity_itt"] for s in fresh_seeds])
    base_fresh_disp = np.array([base_fresh[s]["y_displacement"] for s in fresh_seeds])

    dir_names = list(saved_audit["fresh"]["directions"].keys())
    onset_mismatches = 0
    max_arm_diff = 0.0
    per_dir_odd: dict[str, np.ndarray] = {}
    per_dir_even: dict[str, np.ndarray] = {}
    per_dir_odd_itt: dict[str, np.ndarray] = {}
    per_dir_odd_disp: dict[str, np.ndarray] = {}
    per_dir_odd_matched: dict[str, np.ndarray] = {}
    per_dir_failures: dict[str, list[int]] = {}
    per_dir_minus: dict[str, np.ndarray] = {}
    per_dir_plus: dict[str, np.ndarray] = {}
    for name in dir_names:
        m_arm = {s: _fast_npz_summary(audit_run / f"{name}__-0.1000" / f"{s}.npz") for s in fresh_seeds}
        p_arm = {s: _fast_npz_summary(audit_run / f"{name}__+0.1000" / f"{s}.npz") for s in fresh_seeds}
        for s in fresh_seeds:
            if m_arm[s]["onset_hash"] != base_fresh[s]["onset_hash"] or p_arm[s]["onset_hash"] != base_fresh[s]["onset_hash"]:
                onset_mismatches += 1
        dm = np.array([m_arm[s]["y_velocity"] - base_fresh[s]["y_velocity"] for s in fresh_seeds])
        dp = np.array([p_arm[s]["y_velocity"] - base_fresh[s]["y_velocity"] for s in fresh_seeds])
        per_dir_minus[name], per_dir_plus[name] = dm, dp
        per_dir_odd[name] = (dp - dm) / 2.0
        per_dir_even[name] = (dp + dm) / 2.0
        dm_itt = np.array([m_arm[s]["y_velocity_itt"] - base_fresh[s]["y_velocity_itt"] for s in fresh_seeds])
        dp_itt = np.array([p_arm[s]["y_velocity_itt"] - base_fresh[s]["y_velocity_itt"] for s in fresh_seeds])
        per_dir_odd_itt[name] = (dp_itt - dm_itt) / 2.0
        dm_disp = np.array([m_arm[s]["y_displacement"] - base_fresh[s]["y_displacement"] for s in fresh_seeds])
        dp_disp = np.array([p_arm[s]["y_displacement"] - base_fresh[s]["y_displacement"] for s in fresh_seeds])
        per_dir_odd_disp[name] = (dp_disp - dm_disp) / 2.0
        matched_odds = []
        for s in fresh_seeds:
            nc = min(len(base_fresh[s]["yv_post"]), len(m_arm[s]["yv_post"]), len(p_arm[s]["yv_post"]))
            if nc > 0:
                matched_odds.append(0.5 * float(p_arm[s]["yv_post"][:nc].mean() - m_arm[s]["yv_post"][:nc].mean()))
            else:
                matched_odds.append(0.0)
        per_dir_odd_matched[name] = np.array(matched_odds)
        per_dir_failures[name] = [int(sum(m_arm[s]["failure"] for s in fresh_seeds)), int(sum(p_arm[s]["failure"] for s in fresh_seeds))]
        saved_entry = saved_audit["fresh"]["directions"][name]
        max_arm_diff = max(
            max_arm_diff,
            abs(float(dm.mean()) - saved_entry["minus_arm"]),
            abs(float(dp.mean()) - saved_entry["plus_arm"]),
        )
    # Check perception arms too.
    delta_rad = float(saved_audit["directions"]["delta_eq_rad"])
    perc_m = {s: _fast_npz_summary(audit_run / f"perceived_heading__{-delta_rad:+.6f}rad" / f"{s}.npz") for s in fresh_seeds}
    perc_p = {s: _fast_npz_summary(audit_run / f"perceived_heading__{delta_rad:+.6f}rad" / f"{s}.npz") for s in fresh_seeds}
    for s in fresh_seeds:
        if perc_m[s]["onset_hash"] != base_fresh[s]["onset_hash"] or perc_p[s]["onset_hash"] != base_fresh[s]["onset_hash"]:
            onset_mismatches += 1
    perc_dm = np.array([perc_m[s]["y_velocity"] - base_fresh[s]["y_velocity"] for s in fresh_seeds])
    perc_dp = np.array([perc_p[s]["y_velocity"] - base_fresh[s]["y_velocity"] for s in fresh_seeds])

    random_names = [n for n in dir_names if n.startswith("random")]
    shuffle_names = [n for n in dir_names if n.startswith("shuffled")]
    rand_odd_mat = np.stack([per_dir_odd[n] for n in random_names])
    rand_even_mat = np.stack([per_dir_even[n] for n in random_names])
    shuf_odd_mat = np.stack([per_dir_odd[n] for n in shuffle_names])
    shuf_even_mat = np.stack([per_dir_even[n] for n in shuffle_names])

    # Alternative P2 ranks: ITT fixed-horizon, Y-displacement, matched-horizon, and low-failure randoms (<= 2 failures/arm).
    p2_fragility = bootstrap_rank_fragility(per_dir_odd["lateral"], rand_odd_mat, threshold=0.05, resamples=10_000, seed=AUDIT_SEED)
    p2_itt_rank = float((1 + int(np.sum(np.abs([per_dir_odd_itt[n].mean() for n in random_names]) >= abs(per_dir_odd_itt["lateral"].mean())))) / (len(random_names) + 1))
    p2_disp_rank = float((1 + int(np.sum(np.abs([per_dir_odd_disp[n].mean() for n in random_names]) >= abs(per_dir_odd_disp["lateral"].mean())))) / (len(random_names) + 1))
    p2_matched_rank = float((1 + int(np.sum(np.abs([per_dir_odd_matched[n].mean() for n in random_names]) >= abs(per_dir_odd_matched["lateral"].mean())))) / (len(random_names) + 1))
    clean_rands = [n for n in random_names if max(per_dir_failures[n]) <= 2]
    clean_shufs = [n for n in shuffle_names if max(per_dir_failures[n]) <= 2]
    clean_rand_beating = [n for n in clean_rands if abs(per_dir_odd[n].mean()) >= abs(per_dir_odd["lateral"].mean())]
    clean_shuf_beating = [n for n in clean_shufs if abs(per_dir_odd[n].mean()) >= abs(per_dir_odd["lateral"].mean())]

    # 3. HalfCheetah 001-004 claimed summary verification from raw runs/hc-*/results.json & episodes.
    hc_checks: dict[str, Any] = {}
    max_hc_speed_gain_pct = -1e9
    total_hc_eval_conditions = 0
    for hc_name in ("hc-classic-001", "hc-running-002", "hc-height-speed-003", "hc-height-speed-004"):
        hc_res = json.loads((root / "runs" / hc_name / "results.json").read_text(encoding="utf-8"))
        val_rows = hc_res.get("validation", [])
        conf_rows = hc_res.get("confirmation", [])
        total_hc_eval_conditions += len(val_rows) + len(conf_rows)
        for row in (*val_rows, *conf_rows):
            b_sp = row["effect"]["baseline_means"]["speed"]
            t_sp = row["effect"]["treated_means"]["speed"]
            if b_sp > 0:
                max_hc_speed_gain_pct = max(max_hc_speed_gain_pct, 100.0 * (t_sp - b_sp) / b_sp)
        entry: dict[str, Any] = {
            "status": hc_res["status"],
            "n_validation": len(val_rows),
            "n_confirmation": len(conf_rows),
            "primary_val_passes": sum(1 for r in val_rows if r["vector"] == r["behavior"] and r["effect"]["gate"]),
            "control_val_passes": sum(1 for r in val_rows if r["vector"] != r["behavior"] and r["effect"]["gate"]),
        }
        if "extraction" in hc_res and "windows" in hc_res["extraction"]:
            entry["windows"] = hc_res["extraction"]["windows"]
        if hc_name == "hc-running-002":
            h05 = next(r for r in val_rows if r["vector"] == "height" and r["alpha"] == 0.05)
            entry["height_plus005"] = {
                "height_change_cm": 100.0 * h05["effect"]["effect"],
                "speed_change_pct": 100.0 * (h05["effect"]["treated_means"]["speed"] / h05["effect"]["baseline_means"]["speed"] - 1.0),
                "failures": round(h05["effect"]["treated_means"]["failure"] * h05["effect"]["n_pairs"]),
            }
        if hc_name == "hc-height-speed-003":
            s05 = next(r for r in val_rows if r["vector"] == "speed" and r["alpha"] == 0.05)
            entry["speed_plus005"] = {
                "speed_change_pct": 100.0 * s05["effect"]["effect"] / s05["effect"]["baseline_means"]["speed"],
                "failures": round(s05["effect"]["treated_means"]["failure"] * s05["effect"]["n_pairs"]),
            }
        if hc_name == "hc-height-speed-004":
            entry["confirmation_arms"] = [
                {
                    "vector": r["vector"],
                    "alpha": r["alpha"],
                    "effect": r["effect"]["effect"],
                    "pct_change": 100.0 * r["effect"]["effect"] / r["effect"]["baseline_means"]["speed"],
                    "ci95": r["effect"]["ci95"],
                    "failures": round(r["effect"]["treated_means"]["failure"] * r["effect"]["n_pairs"]),
                    "gate": r["effect"]["gate"],
                }
                for r in conf_rows
            ]
        hc_checks[hc_name] = entry

    return {
        "ant_validation": val_check,
        "ant_confirmation": conf_checks,
        "fresh_audit": {
            "n_arms": 1 + 2 * len(dir_names) + 2,
            "n_episodes": (1 + 2 * len(dir_names) + 2) * len(fresh_seeds),
            "onset_mismatches": onset_mismatches,
            "max_abs_arm_mean_diff_vs_saved": max_arm_diff,
            "baseline_vy_mean": float(base_fresh_vy.mean()),
            "baseline_vy_sd": float(base_fresh_vy.std(ddof=1)),
            "baseline_failures": int(sum(base_fresh[s]["failure"] for s in fresh_seeds)),
            "primary_minus_tests": _paired_ci_and_tests(per_dir_minus["lateral"], seed=20261016, resamples=10_000),
            "primary_odd_itt_mean": float(per_dir_odd_itt["lateral"].mean()),
            "perception_minus_mean": float(perc_dm.mean()),
            "perception_plus_mean": float(perc_dp.mean()),
            "perception_odd_mean": float(((perc_dp - perc_dm) / 2.0).mean()),
            "perception_even_mean": float(((perc_dp + perc_dm) / 2.0).mean()),
            "p2_fragility": p2_fragility,
            "p2_itt_rank": p2_itt_rank,
            "p2_y_displacement_rank": p2_disp_rank,
            "p2_matched_horizon_rank": p2_matched_rank,
            "clean_randoms_le2_fail_count": len(clean_rands),
            "clean_randoms_beating_lateral": clean_rand_beating,
            "clean_shuffles_le2_fail_count": len(clean_shufs),
            "clean_shuffles_beating_lateral": clean_shuf_beating,
            "random_abs_odd_median": float(np.median(np.abs(rand_odd_mat.mean(axis=1)))),
            "shuffled_abs_odd_median": float(np.median(np.abs(shuf_odd_mat.mean(axis=1)))),
            "random_even_summary": two_way_and_seed_even_summary(rand_even_mat, resamples=10_000, seed=AUDIT_SEED),
            "shuffled_even_summary": two_way_and_seed_even_summary(shuf_even_mat, resamples=10_000, seed=AUDIT_SEED),
            "per_dir_odd_means": {n: float(per_dir_odd[n].mean()) for n in dir_names},
            "per_dir_even_means": {n: float(per_dir_even[n].mean()) for n in dir_names},
        },
        "halfcheetah": {
            "experiments": hc_checks,
            "total_eval_conditions": total_hc_eval_conditions,
            "max_forward_speed_increase_pct": max_hc_speed_gain_pct,
        },
    }


def audit_live_runtime_and_physics(root: Path, raw_audit: dict[str, Any]) -> dict[str, Any]:
    """Local: exercise the real frozen Ant SAC checkpoint, Baukit hook, and MuJoCo physics on existing seeds only."""
    import torch
    from baukit import Trace
    from .runtime import MODEL_SPECS, actor_layer, parameter_hash, prepare_model, run_episode

    root = Path(root).resolve()
    torch.set_num_threads(1)
    model, provenance = prepare_model("ant", root)
    param_hash_before = parameter_hash(model)
    any_grad = any(p.requires_grad for p in model.policy.parameters())
    layer = actor_layer(model)

    vectors = load_arrays(root / "runs/ant-classic-005/vectors.npz")
    saved_biases = load_arrays(root / "runs/ant-classic-005/action_biases.npz")
    saved_dirs = load_arrays(root / "reports/ant-classic-005-independent-audit/directions.npz")
    saved_dir_info = json.loads((root / "reports/ant-classic-005-independent-audit/directions.json").read_text(encoding="utf-8"))
    lat_vec = vectors["lateral"]

    # 1. Verify Baukit Trace hook vs. manual layer-by-layer actor forward pass on 30 real observations from seed 520000.
    ep_520000 = load_arrays(root / "runs/ant-classic-005/episodes/confirmation/lateral__-0.1000/520000.npz")
    sample_obs = ep_520000["observations"][100:400:10]
    with torch.no_grad():
        base_act, _ = model.predict(sample_obs, deterministic=True)
        d_tensor = torch.as_tensor(lat_vec, dtype=torch.float32)
        with Trace(layer, retain_output=False, edit_output=lambda out: out + (-0.1) * d_tensor):
            hook_act, _ = model.predict(sample_obs, deterministic=True)
        post_hook_act, _ = model.predict(sample_obs, deterministic=True)
        # Manual forward pass bypassing Baukit completely.
        obs_t = torch.as_tensor(sample_obs, dtype=torch.float32)
        feats = model.actor.extract_features(obs_t, model.actor.features_extractor)
        h1 = model.actor.latent_pi[1](model.actor.latent_pi[0](feats)) + (-0.1) * d_tensor
        h2 = model.actor.latent_pi[3](model.actor.latent_pi[2](h1))
        squashed = torch.tanh(model.actor.mu(h2)).numpy()
        manual_act = model.policy.unscale_action(squashed)
    act_disp = hook_act - base_act
    disp_norms = np.linalg.norm(act_disp, axis=1)

    # 2. Replay 8 key historical episodes (4 phase/seed pairs × 2 arms: baseline + lateral -0.1) and verify exact reward formula (no reward hacking!).
    replay_targets = [
        ("validation", 510000),
        ("confirmation", 520000),
        ("confirmation", 520010),
        ("confirmation", 520025),
    ]
    replay_checks = []
    for phase, seed in replay_targets:
        for cond, vec, alpha in (("baseline", None, 0.0), ("lateral__-0.1000", lat_vec, -0.1)):
            saved = load_arrays(root / f"runs/ant-classic-005/episodes/{phase}/{cond}/{seed}.npz")
            fresh = run_episode(model, "ant", seed, vector=vec, alpha=alpha, warmup=100, max_steps=1000, deterministic=True)
            max_obs = float(np.max(np.abs(saved["observations"] - fresh["observations"])))
            max_act = float(np.max(np.abs(saved["actions"] - fresh["actions"])))
            max_rew = float(np.max(np.abs(saved["reward"] - fresh["reward"])))
            max_vy = float(np.max(np.abs(saved["y_velocity"] - fresh["y_velocity"])))
            replay_checks.append(
                {
                    "phase": phase,
                    "condition": cond,
                    "seed": seed,
                    "length_equal": int(saved["length"]) == int(fresh["length"]),
                    "terminated_equal": bool(saved["terminated"]) == bool(fresh["terminated"]),
                    "onset_hash_equal": str(saved["onset_hash"]) == str(fresh["onset_hash"]),
                    "max_abs_obs_diff": max_obs,
                    "max_abs_action_diff": max_act,
                    "max_abs_reward_diff": max_rew,
                    "max_abs_vy_diff": max_vy,
                }
            )

    # 3. Verify Ant-v5 default reward across all 10,000 steps (10 resets × 1,000 steps) & collect unclipped cfrc_ext across the 9,000 post-onset states (540000-540009).
    obs_list, raw_cfrc_list = [], []
    reward_formula_max_err = 0.0
    reward_formula_steps_checked = 0
    env_defaults: dict[str, Any] = {}
    with gym.make("Ant-v5") as env:
        unwrapped = env.unwrapped
        env_defaults = {
            "forward_reward_weight": float(unwrapped._forward_reward_weight),
            "ctrl_cost_weight": float(unwrapped._ctrl_cost_weight),
            "contact_cost_weight": float(unwrapped._contact_cost_weight),
            "healthy_reward": float(unwrapped._healthy_reward),
            "healthy_z_range": list(unwrapped._healthy_z_range),
            "contact_force_range": list(unwrapped._contact_force_range),
            "dt": float(unwrapped.dt),
        }
        for seed in range(540000, 540010):
            obs, _ = env.reset(seed=seed)
            for step in range(1000):
                if step >= 100:
                    obs_list.append(np.asarray(obs, dtype=np.float64).copy())
                    raw_cfrc_list.append(np.asarray(unwrapped.data.cfrc_ext[1:], dtype=np.float64).copy())
                with torch.no_grad():
                    action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                expected_r = float(info["reward_forward"] + info["reward_survive"] + info["reward_ctrl"] + info["reward_contact"])
                reward_formula_max_err = max(reward_formula_max_err, abs(float(reward) - expected_r))
                reward_formula_steps_checked += 1
                if terminated or truncated:
                    break

    collected_obs = np.stack(obs_list, axis=0)
    collected_cfrc = np.stack(raw_cfrc_list, axis=0)
    delta_eq = float(saved_dir_info["delta_eq_rad"])
    wrench_h1 = unclipped_wrench_discrepancy(
        collected_obs,
        collected_cfrc,
        -delta_eq,
        eval_fn=lambda x: first_relu(model, x),
    )
    wrench_act = unclipped_wrench_discrepancy(
        collected_obs,
        collected_cfrc,
        -delta_eq,
        eval_fn=lambda x: model.predict(x, deterministic=True)[0],
    )

    # 4. Recompute fitting vectors, action_biases.npz, g_yaw, g_omega, and full block decomposition on fitting states.
    from .analysis import fit_vectors
    from .runtime import quaternion_yaw

    fit_dir = root / "runs/ant-classic-005/episodes/fit/baseline"
    fit_eps = [load_arrays(p) for p in sorted(fit_dir.glob("*.npz"))]
    recomp_vecs, recomp_diag = fit_vectors(fit_eps, ["lateral", "turning"], seed=0, warmup=100, minimum_speed_fraction=0.5)
    vector_bitwise_equal = {k: bool(np.array_equal(recomp_vecs[k], vectors[k])) for k in vectors}
    baseline_yaw_rad = np.array([quaternion_yaw(q) for q in collected_obs[:, 1:5]], dtype=np.float64)
    baseline_gait_asymmetry = {
        "n_audit_baseline_states": int(len(collected_obs)),
        "circular_mean_yaw_deg": float(np.degrees(np.arctan2(np.sin(baseline_yaw_rad).mean(), np.cos(baseline_yaw_rad).mean()))),
        "mean_vx": float(collected_obs[:, 13].mean()),
        "mean_vy": float(collected_obs[:, 14].mean()),
        "mean_travel_angle_deg": float(np.degrees(np.arctan2(collected_obs[:, 14].mean(), collected_obs[:, 13].mean()))),
    }
    fit_obs = np.concatenate([ep["observations"][100:int(ep["length"]):10] for ep in fit_eps], axis=0)
    with torch.no_grad():
        fit_base_act, _ = model.predict(fit_obs, deterministic=True)
        with Trace(layer, retain_output=False, edit_output=lambda out: out + (-0.1) * d_tensor):
            fit_treat_act, _ = model.predict(fit_obs, deterministic=True)
    delta_a = fit_treat_act - fit_base_act
    recomp_bias = np.mean(delta_a, axis=0).astype(np.float32) / 0.5
    bias_max_diff = float(np.max(np.abs(recomp_bias - saved_biases["lateral_bias"])))
    action_phase_cancellation = {
        "norm_of_mean_delta_a": float(np.linalg.norm(delta_a.mean(axis=0))),
        "mean_of_norm_delta_a": float(np.linalg.norm(delta_a, axis=1).mean()),
        "jensen_cancellation_ratio": float(np.linalg.norm(delta_a, axis=1).mean() / np.linalg.norm(delta_a.mean(axis=0))),
    }

    recomp_g_yaw = perceived_heading_gradient(model, fit_obs)
    recomp_g_omega = feature_gradient(model, fit_obs, 18, 0.05)
    g_yaw_diff = float(np.max(np.abs(recomp_g_yaw - saved_dirs["g_yaw"])))
    g_omega_diff = float(np.max(np.abs(recomp_g_omega - saved_dirs["g_omega"])))

    # 5. Full mechanistic decomposition, manifold geometry, and multi-axis OLS vs. E1.
    ref_vecs = {
        "lateral": saved_dirs["lateral"].astype(np.float64),
        "turning": saved_dirs["turning"].astype(np.float64),
        "heading_orthogonal": saved_dirs["heading_orthogonal"].astype(np.float64),
    }
    decomp = jacobian_block_decomposition(lambda x: first_relu(model, x), fit_obs, reference_vectors=ref_vecs)
    mean_vecs = decomp.pop("mean_vectors")
    feat_grads: dict[str, Any] = {}
    for idx, fname in ((0, "z_height"), (13, "vx"), (14, "vy"), (15, "vz"), (18, "omega_z")):
        gf = feature_gradient(model, fit_obs, idx, 0.05)
        feat_grads[fname] = {
            "obs_index": idx,
            "norm": float(np.linalg.norm(gf)),
            "cos_lateral": _cos(ref_vecs["lateral"], gf),
            "cos_turning": _cos(ref_vecs["turning"], gf),
        }

    # Activation manifold stats on all post-onset fitting activations.
    fit_acts = np.concatenate([ep["activations"][100:int(ep["length"])] for ep in fit_eps], axis=0)
    named_keys = ("lateral", "turning", "heading_parallel", "heading_orthogonal", "heading_orthogonal_renorm", "heading_axis_renorm")
    all_vecs = {k: saved_dirs[k] for k in named_keys}
    rand_keys = [f"random{i:03d}" for i in range(99)]
    shuf_keys = [f"shuffled{i:02d}" for i in range(1, 20)]
    for k in (*rand_keys, *shuf_keys):
        all_vecs[k] = saved_dirs[k]
    manifold = activation_manifold_stats(fit_acts, all_vecs, alpha=-0.1)
    # Summarize random and shuffled distributions cleanly while retaining named vectors in full.
    named_manifold = {k: manifold["vectors"][k] for k in named_keys}
    summarize_group = lambda keys: {
        "n": len(keys),
        "pc10_mean": float(np.mean([manifold["vectors"][k]["pc_energy"]["10"] for k in keys])),
        "pc50_mean": float(np.mean([manifold["vectors"][k]["pc_energy"]["50"] for k in keys])),
        "pc50_min": float(np.min([manifold["vectors"][k]["pc_energy"]["50"] for k in keys])),
        "pc50_max": float(np.max([manifold["vectors"][k]["pc_energy"]["50"] for k in keys])),
        "neg_post_relu_mean": float(np.mean([manifold["vectors"][k]["neg_post_relu_fraction"] for k in keys])),
    }
    manifold["named_vectors"] = named_manifold
    manifold["random_group"] = summarize_group(rand_keys)
    manifold["shuffled_group"] = summarize_group(shuf_keys)
    del manifold["vectors"]

    # Multi-axis explanatory check: compare (g_yaw, g_omega) vs (g_quat, g_vel, g_omega) on randoms and shuffles.
    unit = lambda v: v / np.linalg.norm(v)
    u_yaw, u_quat, u_vel, u_omega = unit(mean_vecs["all"]), unit(mean_vecs["quat"]), unit(mean_vecs["vel"]), unit(recomp_g_omega)
    odd_means = raw_audit["fresh_audit"]["per_dir_odd_means"]

    def _fit_ols_loo(keys: list[str], axes: list[np.ndarray]) -> dict[str, Any]:
        X = np.column_stack([np.ones(len(keys)), *[[float(saved_dirs[k].astype(np.float64) @ ax) for k in keys] for ax in axes]])
        y = np.array([odd_means[k] for k in keys], dtype=np.float64)
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        pred = X @ coef
        r2 = float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
        loo = np.array([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0] for i in range(len(keys))])
        loo_r2 = float(1.0 - np.sum((y - loo) ** 2) / np.sum((y - y.mean()) ** 2))
        return {"coefficients": coef.tolist(), "in_sample_r2": r2, "loo_r2": loo_r2}

    multi_axis_ols = {
        "random99_g_yaw_g_omega": _fit_ols_loo(rand_keys, [u_yaw, u_omega]),
        "random99_g_quat_g_vel_g_omega": _fit_ols_loo(rand_keys, [u_quat, u_vel, u_omega]),
        "shuffled19_g_yaw_g_omega": _fit_ols_loo(shuf_keys, [u_yaw, u_omega]),
        "shuffled19_g_quat_g_vel_g_omega": _fit_ols_loo(shuf_keys, [u_quat, u_vel, u_omega]),
        "shuffled19_correlations": {
            label: {
                "signed_r": float(np.corrcoef([odd_means[k] for k in shuf_keys], [_cos(saved_dirs[k], vec) for k in shuf_keys])[0, 1]),
                "abs_r": float(np.corrcoef([abs(odd_means[k]) for k in shuf_keys], [abs(_cos(saved_dirs[k], vec)) for k in shuf_keys])[0, 1]),
            }
            for label, vec in (("primary", ref_vecs["lateral"]), ("g_yaw", u_yaw), ("g_quat", u_quat), ("g_vel", u_vel), ("g_omega", u_omega))
        },
        "random99_correlations": {
            label: {
                "signed_r": float(np.corrcoef([odd_means[k] for k in rand_keys], [_cos(saved_dirs[k], vec) for k in rand_keys])[0, 1]),
                "abs_r": float(np.corrcoef([abs(odd_means[k]) for k in rand_keys], [abs(_cos(saved_dirs[k], vec)) for k in rand_keys])[0, 1]),
            }
            for label, vec in (("primary", ref_vecs["lateral"]), ("g_yaw", u_yaw), ("g_quat", u_quat), ("g_vel", u_vel), ("g_omega", u_omega))
        },
    }

    param_hash_after = parameter_hash(model)
    return {
        "checkpoint": {
            "sha256_verified": provenance["sha256"] == MODEL_SPECS["ant"]["sha256"],
            "parameter_sha256_before": param_hash_before,
            "parameter_sha256_after": param_hash_after,
            "parameters_unchanged": param_hash_before == param_hash_after,
            "any_requires_grad": any_grad,
            "actor_training_mode": bool(model.actor.training),
        },
        "hook_vs_manual": {
            "n_states": int(len(sample_obs)),
            "max_abs_hook_vs_manual_diff": float(np.max(np.abs(hook_act - manual_act))),
            "max_abs_post_hook_cleanup_diff": float(np.max(np.abs(post_hook_act - base_act))),
            "action_disp_norm_min": float(disp_norms.min()),
            "action_disp_norm_max": float(disp_norms.max()),
            "action_disp_coord_min_sd": float(act_disp.std(axis=0).min()),
        },
        "replays": replay_checks,
        "env_defaults": env_defaults,
        "reward_formula_steps_checked": int(reward_formula_steps_checked),
        "reward_formula_max_err_9000_steps": reward_formula_max_err,  # Legacy key name retained for schema compatibility; covers all reward_formula_steps_checked (10,000) steps.
        "unclipped_wrench_h1": wrench_h1,
        "unclipped_wrench_action": wrench_act,
        "action_bias_check": {"max_abs_diff_vs_saved": bias_max_diff, **action_phase_cancellation},
        "fitting_extraction_check": {
            "all_vectors_bitwise_equal": all(vector_bitwise_equal.values()),
            "vector_bitwise_equal": vector_bitwise_equal,
            "activation_rms": float(recomp_diag["activation_rms"]),
            "eligible_windows": int(recomp_diag["windows"]["eligible_windows"]),
            "total_windows": int(recomp_diag["windows"]["total_windows"]),
            "lateral_split_half_cosine": float(recomp_diag["behaviors"]["lateral"]["split_half_cosine"]),
            "lateral_raw_norm": float(recomp_diag["behaviors"]["lateral"]["raw_norm"]),
        },
        "baseline_gait_asymmetry": baseline_gait_asymmetry,
        "gradient_recomputation": {"g_yaw_max_abs_diff": g_yaw_diff, "g_omega_max_abs_diff": g_omega_diff},
        "jacobian_decomposition": decomp,
        "feature_gradients": feat_grads,
        "activation_manifold": manifold,
        "multi_axis_ols": multi_axis_ols,
    }


def run_full_independent_audit(root: Path) -> dict[str, Any]:
    """Local: orchestrate raw, live-model, mechanistic, and link audits; global: produce one verified audit JSON."""
    root = Path(root).resolve()
    LOGGER.info("Starting independent raw data audit (Ant 005, fresh audit, HalfCheetah 001-004)")
    raw_audit = audit_ant_and_hc_raw(root)
    LOGGER.info("Starting independent live frozen-policy, hook, and MuJoCo physics audit")
    live_audit = audit_live_runtime_and_physics(root, raw_audit)
    LOGGER.info("Starting repository markdown/template/HTML link audit")
    md_files = sorted(
        p
        for p in (
            root / "README.md",
            root / "AGENTS.md",
            *(root / "docs").rglob("*.md"),
            *(root / "docs").rglob("*.md.in"),
            *(root / "reports").glob("*.md"),
            *(root / "reports").glob("*/README.md"),
            *(root / "reports").glob("*/report.md"),
            *(root / "reports/reviews").glob("*.md"),
            root / "reports/fact-check-2026-10-29/kinematics-follow-up.md",
            root / "reports/ant-publication/verification.md",
            root / "site/index.html",
        )
        if p.is_file()
    )
    links = check_markdown_links(root, md_files)
    # Remove bulky raw per-direction maps from the summary JSON after downstream analysis used them.
    raw_audit["fresh_audit"].pop("per_dir_odd_means", None)
    raw_audit["fresh_audit"].pop("per_dir_even_means", None)
    return {
        "schema_version": 1,
        "audit_date": "2026-12-05",
        "scope": "Independent first-principles audit of Ant world-Y steering (raw data, live frozen checkpoint, MuJoCo physics, mechanistic decomposition, null-model geometry, HalfCheetah records, and links).",
        "raw": raw_audit,
        "live": live_audit,
        "links": {
            "files_checked": links["files_checked"],
            "broken_local": links["broken_local"],
            "forbidden_urls": links["forbidden_urls"],
            "external_url_count": len(links["external_urls"]),
            "external_urls": links["external_urls"],
        },
    }
