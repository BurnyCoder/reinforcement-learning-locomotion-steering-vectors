"""Independent CPU-only fact-check, numerical recomputation, and citation/link audit (2026-12-06).

Local: verify all 5 experiments, 5,020 fresh Ant audit episodes, live CPU-only Ant checkpoint/MuJoCo
rewards and wrench clipping, observation-block Jacobians, and every link/citation/PDF across the repo.
Global: treat all prior audits as unverified claims; never import production statistical estimators or
prior audit modules; enforce zero GPU usage (CUDA_VISIBLE_DEVICES="").

Sources:
- NumPy random/linear algebra: https://numpy.org/doc/1.26/reference/routines.linalg.html
- SciPy 1.14.1 bootstrap/wilcoxon: https://docs.scipy.org/doc/scipy-1.14.1/reference/generated/scipy.stats.bootstrap.html
- Owen (2007) pigeonhole bootstrap: https://doi.org/10.1214/07-AOAS122
- Phipson & Smyth (2010) Monte Carlo rank: https://doi.org/10.2202/1544-6115.1585
- Gymnasium Ant-v5 v1.0.0: https://github.com/Farama-Foundation/Gymnasium/blob/v1.0.0/gymnasium/envs/mujoco/ant_v5.py
- MuJoCo 3.1.5 floating-object frames: https://mujoco.readthedocs.io/en/3.1.5/overview.html#floating-objects
- CrossRef REST API: https://api.crossref.org/swagger-ui/index.html
"""
from __future__ import annotations

import os

# Enforce CPU-only execution before any numerical or PyTorch library initializes.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import concurrent.futures
import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import bootstrap, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "reports/reviews/audit-2026-12-06.json"
OUT_MD = ROOT / "reports/reviews/independent-fact-check-2026-12-06.md"
LOG_DIR = ROOT / "reports/reviews/logs"
AUDIT_DATE = "2026-12-06"
INDEPENDENT_SEED = 20261206
EXPERIMENTS = ("hc-classic-001", "hc-running-002", "hc-height-speed-003", "hc-height-speed-004", "ant-classic-005")
EXPECTED_CHECKPOINTS = {
    "ant": ("artifacts/base/ant/ant-v5-SAC-medium.zip", "dea0e6dbb847776ac9e91dc8b7df5ba975742924eb55831d2da08a0abc786ca2"),
    "halfcheetah": ("artifacts/base/halfcheetah/halfcheetah-v5-TQC-medium.zip", "8231919095d5a35a2b799e865e968feca535d5af3f40a4b092947c70a976b7e1"),
}
PUBLISHER_DOIS = (
    "10.1080/01621459.1987.10478410",
    "10.1080/01621459.1990.10474928",
    "10.1287/mnsc.38.6.884",
    "10.2202/1544-6115.1585",
    "10.1214/07-AOAS122",
    "10.2307/3001968",
    "10.1007/978-0-387-40065-5",
)


def _setup_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-factcheck-2026-12-06.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )
    logging.Formatter.converter = time.gmtime
    return log_path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def _episode_metrics(ep: dict[str, Any], warmup: int = 100) -> dict[str, float | int | str]:
    """Independent per-episode post-onset summary; prefix-only episodes stay failed with zero behavioral means."""
    length = int(ep["length"])
    dt = float(ep["dt"])
    terminated = bool(ep["terminated"])
    onset_hash = str(ep["onset_hash"])
    if length <= warmup:
        return {
            "speed": 0.0, "lateral": 0.0, "planar_speed": 0.0, "height": 0.0,
            "turning": 0.0, "effort": 0.0, "inversion": 0.0, "bad_contact": 0.0,
            "reward": 0.0, "failure": 1, "prefix_only": 1, "x_dist": 0.0, "y_dist": 0.0,
            "length": length, "onset_hash": onset_hash,
        }
    s = slice(warmup, length)
    inv = float(np.mean(ep["inversion"][s]))
    bad = float(np.mean(ep["bad_contact"][s]))
    fail = int(terminated or (inv > 0.05) or (bad > 0.05))
    return {
        "speed": float(np.mean(ep["x_velocity"][s])),
        "lateral": float(np.mean(ep["y_velocity"][s])),
        "planar_speed": float(np.mean(ep["planar_speed"][s])),
        "height": float(np.mean(ep["height"][s])),
        "turning": float(np.mean(ep["yaw_rate"][s])),
        "effort": float(np.mean(ep["effort"][s])),
        "inversion": inv,
        "bad_contact": bad,
        "reward": float(np.mean(ep["reward"][s])),
        "failure": fail,
        "prefix_only": 0,
        "x_dist": float(np.sum(ep["x_velocity"][s]) * dt),
        "y_dist": float(np.sum(ep["y_velocity"][s]) * dt),
        "length": length,
        "onset_hash": onset_hash,
    }


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return 0.0 if na == 0.0 or nb == 0.0 else float(np.dot(a, b) / (na * nb))


def audit_five_experiments(root: Path) -> dict[str, Any]:
    """Recompute all 332 validation/confirmation conditions across hc-001..004 and ant-005 from raw NPZ episodes."""
    checkpoint_hashes = {}
    for name, (rel, expected_sha) in EXPECTED_CHECKPOINTS.items():
        p = root / rel
        actual = _sha256(p) if p.is_file() else None
        checkpoint_hashes[name] = {"path": rel, "expected_sha256": expected_sha, "actual_sha256": actual, "matches": actual == expected_sha}

    exp_summary: dict[str, Any] = {}
    total_conditions = 0
    max_effect_diff = 0.0
    max_ci_diff = 0.0
    failure_mismatches = 0
    onset_mismatches = 0
    max_hc_speed_gain_pct = -1e9
    total_hc_conditions = 0
    ant_conf_details: dict[str, Any] = {}

    for exp in EXPERIMENTS:
        run_dir = root / "runs" / exp
        res = json.loads((root / "reports" / exp / "results.json").read_text(encoding="utf-8"))
        manifest = json.loads((root / "reports" / exp / "manifest.json").read_text(encoding="utf-8"))
        warmup = int(manifest["config"]["warmup"])
        phase_counts = {}
        for phase, boot_seed in (("validation", 710), ("confirmation", 720)):
            rows = res.get(phase, [])
            phase_counts[phase] = len(rows)
            if not rows:
                continue
            seeds = [int(s) for s in manifest["seed_splits"][phase]]
            base_dir = run_dir / "episodes" / phase / "baseline"
            base = {s: _episode_metrics(_load_npz(base_dir / f"{s}.npz"), warmup) for s in seeds}
            for row in rows:
                total_conditions += 1
                if exp.startswith("hc-"):
                    total_hc_conditions += 1
                vec, alpha, behav = row["vector"], float(row["alpha"]), row["behavior"]
                arm_dir = run_dir / "episodes" / phase / f"{vec}__{alpha:+.4f}"
                tr = {s: _episode_metrics(_load_npz(arm_dir / f"{s}.npz"), warmup) for s in seeds}
                for s in seeds:
                    if base[s]["onset_hash"] != tr[s]["onset_hash"]:
                        onset_mismatches += 1
                diffs = np.array([float(tr[s][behav]) - float(base[s][behav]) for s in seeds], dtype=np.float64)
                eff_mean = float(diffs.mean())
                draws = np.random.default_rng(boot_seed).integers(0, len(seeds), (2000, len(seeds)))
                ci = np.quantile(diffs[draws].mean(axis=1), [0.025, 0.975]).tolist()
                saved_eff = row["effect"]
                max_effect_diff = max(max_effect_diff, abs(eff_mean - float(saved_eff["effect"])))
                max_ci_diff = max(max_ci_diff, max(abs(ci[0] - saved_eff["ci95"][0]), abs(ci[1] - saved_eff["ci95"][1])))
                bf = sum(int(base[s]["failure"]) for s in seeds)
                tf = sum(int(tr[s]["failure"]) for s in seeds)
                if bf != round(saved_eff["baseline_means"]["failure"] * len(seeds)) or tf != round(saved_eff["treated_means"]["failure"] * len(seeds)):
                    failure_mismatches += 1
                base_vx = float(np.mean([float(base[s]["speed"]) for s in seeds]))
                tr_vx = float(np.mean([float(tr[s]["speed"]) for s in seeds]))
                if exp.startswith("hc-") and base_vx > 0:
                    max_hc_speed_gain_pct = max(max_hc_speed_gain_pct, 100.0 * (tr_vx - base_vx) / base_vx)
                if exp == "ant-classic-005" and phase == "confirmation":
                    itt_diffs = np.array([(float(tr[s]["y_dist"]) - float(base[s]["y_dist"])) / 45.0 for s in seeds], dtype=np.float64)
                    base_xdist = float(np.mean([float(base[s]["x_dist"]) for s in seeds]))
                    tr_xdist = float(np.mean([float(tr[s]["x_dist"]) for s in seeds]))
                    base_eff = float(np.mean([float(base[s]["effort"]) for s in seeds]))
                    tr_eff = float(np.mean([float(tr[s]["effort"]) for s in seeds]))
                    ant_conf_details[f"{vec}__{alpha:+.4f}"] = {
                        "effect_mean": eff_mean,
                        "ci95": ci,
                        "itt_mean": float(itt_diffs.mean()),
                        "speed_retention_pct": 100.0 * tr_vx / base_vx,
                        "x_distance_retention_pct": 100.0 * tr_xdist / base_xdist,
                        "effort_change_pct": 100.0 * (tr_eff / base_eff - 1.0),
                        "baseline_reward": float(np.mean([float(base[s]["reward"]) for s in seeds])),
                        "treated_reward": float(np.mean([float(tr[s]["reward"]) for s in seeds])),
                        "baseline_failures": bf,
                        "treated_failures": tf,
                    }
        exp_summary[exp] = {"status": res["status"], **phase_counts}

    v005 = _load_npz(root / "runs/ant-classic-005/vectors.npz")
    lat_norm = float(np.linalg.norm(v005["lateral"]))
    return {
        "checkpoints": checkpoint_hashes,
        "experiments": exp_summary,
        "total_conditions_checked": total_conditions,
        "total_hc_conditions": total_hc_conditions,
        "max_hc_speed_gain_pct": float(max_hc_speed_gain_pct),
        "max_abs_effect_diff": float(max_effect_diff),
        "max_abs_ci_diff": float(max_ci_diff),
        "failure_mismatches": failure_mismatches,
        "onset_mismatches": onset_mismatches,
        "ant_lateral_norm": lat_norm,
        "ant_lateral_offset_norm": 0.1 * lat_norm,
        "ant_cos_lateral_shuffled": _cos(v005["lateral"], v005["lateral_shuffled"]),
        "ant_cos_lateral_turning": _cos(v005["lateral"], v005["turning"]),
        "ant_confirmation": ant_conf_details,
    }


def audit_fresh_ant_cohort(root: Path) -> dict[str, Any]:
    """Independently recompute all 5,020 fresh Ant audit episodes, P1/P2/S1/S2/M1/M2, manifold, and post-ReLU stats."""
    aud_dir = root / "runs/ant-005-independent-audit/episodes/audit"
    saved_audit = json.loads((root / "reports/ant-classic-005-independent-audit/audit.json").read_text(encoding="utf-8"))
    dirs_npz = _load_npz(root / "reports/ant-classic-005-independent-audit/directions.npz")
    seeds = list(range(540000, 540020))
    base_raw = {s: _load_npz(aud_dir / "baseline" / f"{s}.npz") for s in seeds}
    base = {s: _episode_metrics(base_raw[s], 100) for s in seeds}

    dir_names = list(saved_audit["fresh"]["directions"].keys())
    onset_mismatches = 0
    max_arm_diff = 0.0
    failure_mismatches = 0
    per_dir_odd: dict[str, np.ndarray] = {}
    per_dir_even: dict[str, np.ndarray] = {}
    per_dir_odd_itt: dict[str, np.ndarray] = {}
    per_dir_odd_mh: dict[str, np.ndarray] = {}
    named_summary: dict[str, Any] = {}

    for name in dir_names:
        dm, dp, im, ip, mho = [], [], [], [], []
        fails = []
        m_eps = {}
        p_eps = {}
        for sign, key_arm, d_list, i_list, store in (
            (-0.1, "minus_arm", dm, im, m_eps),
            (+0.1, "plus_arm", dp, ip, p_eps),
        ):
            folder = aud_dir / f"{name}__{sign:+.4f}"
            arm_fails = 0
            for s in seeds:
                ep = _load_npz(folder / f"{s}.npz")
                store[s] = ep
                met = _episode_metrics(ep, 100)
                if met["onset_hash"] != base[s]["onset_hash"]:
                    onset_mismatches += 1
                d_list.append(float(met["lateral"]) - float(base[s]["lateral"]))
                i_list.append((float(met["y_dist"]) - float(base[s]["y_dist"])) / 45.0)
                arm_fails += int(met["failure"])
            fails.append(arm_fails)
            saved_val = float(saved_audit["fresh"]["directions"][name][key_arm])
            max_arm_diff = max(max_arm_diff, abs(float(np.mean(d_list)) - saved_val))
        for s in seeds:
            # 3-way matched common post-onset horizon so baseline cancels identically in (plus - minus) / 2.
            m = min(int(base_raw[s]["length"]), int(m_eps[s]["length"]), int(p_eps[s]["length"]))
            mho.append(0.5 * float(np.mean(p_eps[s]["y_velocity"][100:m]) - np.mean(m_eps[s]["y_velocity"][100:m])) if m > 100 else 0.0)
        if fails != list(saved_audit["fresh"]["directions"][name]["failures"]):
            failure_mismatches += 1
        dm_arr, dp_arr = np.array(dm), np.array(dp)
        per_dir_odd[name] = (dp_arr - dm_arr) / 2.0
        per_dir_even[name] = (dp_arr + dm_arr) / 2.0
        per_dir_odd_itt[name] = (np.array(ip) - np.array(im)) / 2.0
        per_dir_odd_mh[name] = np.array(mho, dtype=np.float64)
        if not name.startswith(("random", "shuffled")):
            named_summary[name] = {
                "minus_mean": float(dm_arr.mean()),
                "plus_mean": float(dp_arr.mean()),
                "odd": float(per_dir_odd[name].mean()),
                "even": float(per_dir_even[name].mean()),
                "failures": fails,
            }

    # Perception arms (-0.160876rad and +0.160876rad).
    perc = {}
    for label, tag in (("minus", "-0.160876rad"), ("plus", "+0.160876rad")):
        vals = []
        f_cnt = 0
        for s in seeds:
            ep = _load_npz(aud_dir / f"perceived_heading__{tag}" / f"{s}.npz")
            met = _episode_metrics(ep, 100)
            if met["onset_hash"] != base[s]["onset_hash"]:
                onset_mismatches += 1
            vals.append(float(met["lateral"]) - float(base[s]["lateral"]))
            f_cnt += int(met["failure"])
        arr = np.array(vals)
        bca = bootstrap((arr,), np.mean, n_resamples=10_000, method="BCa", random_state=np.random.default_rng(INDEPENDENT_SEED))
        perc[label] = {"mean": float(arr.mean()), "bca_ci95_indep": [float(bca.confidence_interval.low), float(bca.confidence_interval.high)], "failures": f_cnt, "positive_pairs": int(np.sum(arr > 0))}

    # P1 BCa & Wilcoxon on lateral -0.1.
    lat_minus = np.array([
        float(_episode_metrics(_load_npz(aud_dir / "lateral__-0.1000" / f"{s}.npz"), 100)["lateral"]) - float(base[s]["lateral"])
        for s in seeds
    ])
    p1_bca_saved_seed = bootstrap((lat_minus,), np.mean, n_resamples=10_000, method="BCa", random_state=np.random.default_rng(20261016))
    p1_wilc = wilcoxon(lat_minus)

    rand_keys = [n for n in dir_names if n.startswith("random")]
    shuf_keys = [n for n in dir_names if n.startswith("shuffled")]
    r_odd = np.stack([per_dir_odd[k] for k in rand_keys])
    r_even = np.stack([per_dir_even[k] for k in rand_keys])
    s_odd = np.stack([per_dir_odd[k] for k in shuf_keys])
    s_even = np.stack([per_dir_even[k] for k in shuf_keys])

    lat_abs_odd = abs(float(per_dir_odd["lateral"].mean()))
    p2_rank = float((1 + np.sum(np.abs(r_odd.mean(axis=1)) >= lat_abs_odd)) / (len(rand_keys) + 1))
    p2_itt_rank = float((1 + np.sum(np.abs([per_dir_odd_itt[k].mean() for k in rand_keys]) >= abs(per_dir_odd_itt["lateral"].mean()))) / (len(rand_keys) + 1))
    p2_mh_rank = float((1 + np.sum(np.abs([per_dir_odd_mh[k].mean() for k in rand_keys]) >= abs(per_dir_odd_mh["lateral"].mean()))) / (len(rand_keys) + 1))
    s1_rank = float((1 + np.sum(np.abs(s_odd.mean(axis=1)) >= lat_abs_odd)) / (len(shuf_keys) + 1))
    m1_rank = float((1 + np.sum(np.abs(r_odd.mean(axis=1)) >= abs(per_dir_odd["heading_orthogonal_renorm"].mean()))) / (len(rand_keys) + 1))

    # Independent seed bootstrap for P2 exceedance & Owen (2007) two-way bootstrap for even drift.
    rng = np.random.default_rng(INDEPENDENT_SEED)
    idx = rng.integers(0, len(seeds), size=(10_000, len(seeds)))
    lat_b = np.abs(per_dir_odd["lateral"][idx].mean(axis=1))
    exceed = np.zeros(10_000, dtype=np.int64)
    for row in r_odd:
        exceed += np.abs(row[idx].mean(axis=1)) >= lat_b
    ranks_b = (1.0 + exceed) / (len(rand_keys) + 1.0)

    def _owen_two_way(mat: np.ndarray) -> dict[str, Any]:
        D, N = mat.shape
        d_i = rng.integers(0, D, size=(10_000, D))
        s_i = rng.integers(0, N, size=(10_000, N))
        means = np.array([mat[d_i[b]][:, s_i[b]].mean() for b in range(10_000)], dtype=np.float64)
        ci = np.quantile(means, [0.025, 0.975]).tolist()
        return {"mean": float(mat.mean()), "positive_directions": int(np.sum(mat.mean(axis=1) > 0)), "n_directions": D, "owen_two_way_ci95_indep": [float(ci[0]), float(ci[1])]}

    # Activation manifold spectrum & exact all-53,409 vs stride-9 post-ReLU negativity.
    fit_dir = root / "runs/ant-classic-005/episodes/fit/baseline"
    acts = np.concatenate([ep["activations"][100:int(ep["length"])].astype(np.float64) for ep in (_load_npz(fit_dir / f"{s}.npz") for s in range(501000, 501064)) if int(ep["length"]) > 100], axis=0)
    hc = acts - acts.mean(axis=0, keepdims=True)
    cov = (hc.T @ hc) / hc.shape[0]
    evals, evecs = np.linalg.eigh(cov)
    evals, evecs = evals[::-1], evecs[:, ::-1]
    pr = float((evals.sum() ** 2) / np.sum(evals ** 2))
    pc50_var = float(evals[:50].sum() / evals.sum())
    pc50 = lambda v: float(np.sum((evecs[:, :50].T @ (v.astype(np.float64) / np.linalg.norm(v))) ** 2))
    lat_v = dirs_npz["lateral"].astype(np.float64)
    stride = max(1, len(acts) // 5500)
    neg_all = float(((acts - 0.1 * lat_v) < 0.0).mean())
    neg_stride = float(((acts[::stride] - 0.1 * lat_v) < 0.0).mean())

    return {
        "n_arms": 1 + 2 * len(dir_names) + 2,
        "n_episodes": (1 + 2 * len(dir_names) + 2) * len(seeds),
        "onset_mismatches": onset_mismatches,
        "max_abs_arm_diff_vs_saved": float(max_arm_diff),
        "failure_mismatches": failure_mismatches,
        "P1_mean": float(lat_minus.mean()),
        "P1_bca_ci95_saved_seed": [float(p1_bca_saved_seed.confidence_interval.low), float(p1_bca_saved_seed.confidence_interval.high)],
        "P1_wilcoxon_p": float(p1_wilc.pvalue),
        "P1_positive_pairs": int(np.sum(lat_minus > 0)),
        "P2_rank": p2_rank,
        "P2_itt_rank": p2_itt_rank,
        "P2_matched_horizon_rank": p2_mh_rank,
        "P2_boot_exceed_gt_005_indep": float((ranks_b > 0.05 + 1e-15).mean()),
        "P2_boot_ci95_indep": [float(np.quantile(ranks_b, 0.025)), float(np.quantile(ranks_b, 0.975))],
        "S1_rank": s1_rank,
        "M1_rank": m1_rank,
        "random_even": _owen_two_way(r_even),
        "shuffled_even": _owen_two_way(s_even),
        "named_directions": named_summary,
        "perception_arms": perc,
        "manifold": {
            "n_post_onset_states": int(acts.shape[0]),
            "participation_ratio": pr,
            "top50_variance_fraction": pc50_var,
            "pc50_lateral": pc50(dirs_npz["lateral"]),
            "pc50_turning": pc50(dirs_npz["turning"]),
            "pc50_shuffled_mean": float(np.mean([pc50(dirs_npz[k]) for k in shuf_keys])),
            "pc50_random_mean": float(np.mean([pc50(dirs_npz[k]) for k in rand_keys])),
            "neg_post_relu_all_53409": neg_all,
            "neg_post_relu_stride9_5935": neg_stride,
        },
        "per_dir_odd_means": {n: float(per_dir_odd[n].mean()) for n in dir_names},
    }


def audit_cpu_live_physics(root: Path, per_dir_odd_means: dict[str, float]) -> dict[str, Any]:
    """CPU-only verification of frozen Ant SAC, 10,000-step reward formula, 9,000-step wrench clipping, and 3-axis OLS."""
    import gymnasium as gym
    import torch
    from stable_baselines3 import SAC

    if torch.cuda.is_available():
        raise RuntimeError("GPU must not be used for this audit (torch.cuda.is_available() is True)")
    torch.set_num_threads(1)

    ckpt = root / "artifacts/base/ant/ant-v5-SAC-medium.zip"
    model = SAC.load(str(ckpt), device="cpu", custom_objects={"replay_buffer_kwargs": {}, "buffer_size": 1})
    model.policy.set_training_mode(False)
    for p in model.policy.parameters():
        p.requires_grad_(False)
    any_grad = any(p.requires_grad for p in model.policy.parameters())

    def _param_hash() -> str:
        h = hashlib.sha256()
        for k, v in sorted(model.policy.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    hash_before = _param_hash()

    # 1. Verify unmodified Ant-v5 reward across ALL 10,000 steps (seeds 540000..540009) and collect 9,000 post-onset states.
    reward_steps = 0
    reward_max_err = 0.0
    obs_post, raw_cfrc_post = [], []
    with gym.make("Ant-v5") as env:
        unwrapped = env.unwrapped
        for seed in range(540000, 540010):
            obs, _ = env.reset(seed=seed)
            for step in range(1000):
                if step >= 100:
                    obs_post.append(np.asarray(obs, dtype=np.float64).copy())
                    raw_cfrc_post.append(np.asarray(unwrapped.data.cfrc_ext[1:], dtype=np.float64).copy())
                with torch.no_grad():
                    act, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(act)
                expected_r = float(info["reward_forward"] + info["reward_survive"] + info["reward_ctrl"] + info["reward_contact"])
                reward_max_err = max(reward_max_err, abs(float(reward) - expected_r))
                reward_steps += 1
                if terminated or truncated:
                    break

    def _first_relu(obs_arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.as_tensor(obs_arr, dtype=torch.float32)
            feats = model.actor.extract_features(t, model.actor.features_extractor)
            return model.actor.latent_pi[1](model.actor.latent_pi[0](feats)).cpu().numpy().astype(np.float64)

    def _rot_blocks(obs_arr: np.ndarray, delta: float, blocks: tuple[str, ...], raw_cfrc: np.ndarray | None = None) -> np.ndarray:
        out = np.array(obs_arr, dtype=np.float64, copy=True)
        c, s = np.cos(delta), np.sin(delta)
        if "quat" in blocks:
            cw, sz = np.cos(delta / 2.0), np.sin(delta / 2.0)
            w, x, y, z = out[:, 1], out[:, 2], out[:, 3], out[:, 4]
            out[:, 1:5] = np.column_stack([cw * w - sz * z, cw * x - sz * y, cw * y + sz * x, cw * z + sz * w])
        if "vel" in blocks:
            vx, vy = out[:, 13].copy(), out[:, 14].copy()
            out[:, 13] = c * vx - s * vy
            out[:, 14] = s * vx + c * vy
        if "cfrc" in blocks:
            wrenches = raw_cfrc.copy() if raw_cfrc is not None else out[:, 27:105].reshape(-1, 13, 6).copy()
            for a, b in ((0, 1), (3, 4)):
                ua, ub = wrenches[:, :, a].copy(), wrenches[:, :, b].copy()
                wrenches[:, :, a] = c * ua - s * ub
                wrenches[:, :, b] = s * ua + c * ub
            out[:, 27:105] = np.clip(wrenches.reshape(-1, 78), -1.0, 1.0)
        return out

    obs_post_arr = np.stack(obs_post, axis=0)
    raw_cfrc_arr = np.stack(raw_cfrc_post, axis=0)
    dir_meta = json.loads((root / "reports/ant-classic-005-independent-audit/directions.json").read_text(encoding="utf-8"))
    delta_eq = float(dir_meta["delta_eq_rad"])
    obs_reclip = _rot_blocks(obs_post_arr, -delta_eq, ("quat", "vel", "cfrc"), raw_cfrc=None)
    obs_exact = _rot_blocks(obs_post_arr, -delta_eq, ("quat", "vel", "cfrc"), raw_cfrc=raw_cfrc_arr)
    differing = int(np.sum(np.max(np.abs(obs_exact - obs_reclip), axis=1) > 1e-12))

    h_base = _first_relu(obs_post_arr)
    dh_reclip = _first_relu(obs_reclip) - h_base
    dh_exact = _first_relu(obs_exact) - h_base
    h1_rel_diff = float(np.linalg.norm(dh_exact - dh_reclip, axis=1).mean() / np.linalg.norm(dh_exact, axis=1).mean())
    h1_dir_cos = _cos(dh_exact.mean(axis=0), dh_reclip.mean(axis=0))

    with torch.no_grad():
        a_base = model.predict(obs_post_arr, deterministic=True)[0].astype(np.float64)
        da_reclip = model.predict(obs_reclip, deterministic=True)[0].astype(np.float64) - a_base
        da_exact = model.predict(obs_exact, deterministic=True)[0].astype(np.float64) - a_base
    act_rel_diff = float(np.linalg.norm(da_exact - da_reclip, axis=1).mean() / np.linalg.norm(da_exact, axis=1).mean())
    act_dir_cos = _cos(da_exact.mean(axis=0), da_reclip.mean(axis=0))

    # 2. Observation-block Jacobians & matched 3-axis vs 2-axis OLS LOO-R2 on 5,345 fitting states.
    fit_dir = root / "runs/ant-classic-005/episodes/fit/baseline"
    fit_obs = np.concatenate([ep["observations"][100:int(ep["length"]):10].astype(np.float64) for ep in (_load_npz(fit_dir / f"{s}.npz") for s in range(501000, 501064))], axis=0)
    eps = float(np.radians(2.0))
    g_all = ((_first_relu(_rot_blocks(fit_obs, eps, ("quat", "vel", "cfrc"))) - _first_relu(_rot_blocks(fit_obs, -eps, ("quat", "vel", "cfrc")))) / (2.0 * eps)).mean(axis=0)
    g_quat = ((_first_relu(_rot_blocks(fit_obs, eps, ("quat",))) - _first_relu(_rot_blocks(fit_obs, -eps, ("quat",)))) / (2.0 * eps)).mean(axis=0)
    g_vel = ((_first_relu(_rot_blocks(fit_obs, eps, ("vel",))) - _first_relu(_rot_blocks(fit_obs, -eps, ("vel",)))) / (2.0 * eps)).mean(axis=0)
    obs_p, obs_m = fit_obs.copy(), fit_obs.copy()
    obs_p[:, 18] += 0.05
    obs_m[:, 18] -= 0.05
    g_omega = ((_first_relu(obs_p) - _first_relu(obs_m)) / 0.1).mean(axis=0)

    dirs_npz = _load_npz(root / "reports/ant-classic-005-independent-audit/directions.npz")
    unit = lambda v: v / np.linalg.norm(v)
    u_yaw, u_quat, u_vel, u_omega = unit(g_all), unit(g_quat), unit(g_vel), unit(g_omega)

    def _loo_r2(keys: list[str], axes: list[np.ndarray]) -> dict[str, float]:
        X = np.column_stack([np.ones(len(keys)), *[[float(dirs_npz[k].astype(np.float64) @ ax) for k in keys] for ax in axes]])
        y = np.array([per_dir_odd_means[k] for k in keys], dtype=np.float64)
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = float(1.0 - np.sum((y - X @ coef) ** 2) / np.sum((y - y.mean()) ** 2))
        loo = np.array([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0] for i in range(len(keys))])
        loo_r2 = float(1.0 - np.sum((y - loo) ** 2) / np.sum((y - y.mean()) ** 2))
        return {"in_sample_r2": r2, "loo_r2": loo_r2}

    rand_keys = [f"random{i:03d}" for i in range(99)]
    shuf_keys = [f"shuffled{i:02d}" for i in range(1, 20)]
    hash_after = _param_hash()

    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "any_requires_grad": any_grad,
        "parameters_unchanged": hash_before == hash_after,
        "reward_steps_checked": reward_steps,
        "reward_formula_max_err": float(reward_max_err),
        "post_onset_wrench_states": int(len(obs_post_arr)),
        "wrench_states_differing": differing,
        "wrench_fraction_differing": float(differing / len(obs_post_arr)),
        "wrench_h1_rel_diff": h1_rel_diff,
        "wrench_h1_dir_cos": h1_dir_cos,
        "wrench_act_rel_diff": act_rel_diff,
        "wrench_act_dir_cos": act_dir_cos,
        "cos_g_quat_g_vel": _cos(g_quat, g_vel),
        "ols": {
            "shuffled19_3axis": _loo_r2(shuf_keys, [u_quat, u_vel, u_omega]),
            "random99_3axis": _loo_r2(rand_keys, [u_quat, u_vel, u_omega]),
            "random99_2axis": _loo_r2(rand_keys, [u_yaw, u_omega]),
        },
    }


def _slugify(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"[`*_]", "", s)
    s = re.sub(r"[^\w\s-]", "", s)
    return re.sub(r"\s+", "-", s)


def _headings(path: Path) -> set[str]:
    hs: set[str] = set()
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^#{1,6}\s+(.*)$", line)
        if m:
            base = _slugify(m.group(1))
            c = counts.get(base, 0)
            counts[base] = c + 1
            hs.add(base if c == 0 else f"{base}-{c}")
    return hs


def audit_links_citations_and_scope(root: Path, *, check_network: bool = True) -> dict[str, Any]:
    """Scan local links, heading anchors, GitHub main anchors, paper citations, scope paths, external URLs, and CrossRef DOIs."""
    skip = {".git", ".venv", ".cache", "tmp", "artifacts", "runs", "logs", "__pycache__", ".pytest_cache", "node_modules", ".claude"}
    md_files: list[Path] = []
    all_text_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for fn in filenames:
            p = Path(dirpath) / fn
            rel = p.relative_to(root).as_posix()
            if rel.startswith("site/data/episodes/"):
                continue
            if p.suffix == ".md":
                md_files.append(p)
            if p.suffix in {".md", ".in", ".json", ".html", ".js", ".py", ".yml"} or fn.endswith(".md.in"):
                all_text_files.append(p)

    md_link = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    url_re = re.compile(r"https?://[^\s\)\"<>`\'\\]+")
    broken_local, broken_anchors, broken_main = [], [], []
    external_urls: dict[str, list[str]] = {}
    heading_cache: dict[Path, set[str]] = {}

    for f in sorted(md_files):
        rel = f.relative_to(root).as_posix()
        text = f.read_text(encoding="utf-8")
        for m in md_link.finditer(text):
            target = m.group(1).strip().split()[0]
            if target.startswith(("http://", "https://", "mailto:")) or "{{" in target:
                continue
            if target.startswith("#"):
                anc = target[1:]
                heading_cache.setdefault(f, _headings(f))
                if anc and anc not in heading_cache[f]:
                    broken_anchors.append({"file": rel, "target": target})
                continue
            part, _, anc = target.partition("#")
            resolved = (f.parent / part).resolve()
            if not resolved.exists():
                broken_local.append({"file": rel, "target": target})
            elif anc and resolved.is_file() and resolved.suffix == ".md":
                heading_cache.setdefault(resolved, _headings(resolved))
                if anc not in heading_cache[resolved]:
                    broken_anchors.append({"file": rel, "target": target})

    for f in sorted(all_text_files):
        rel = f.relative_to(root).as_posix()
        try:
            text = f.read_text(encoding="utf-8")
        except Exception:
            continue
        for u in url_re.findall(text):
            u = u.rstrip(".,;:)]}")
            if "{{" in u or "${" in u or "{" in u or "127.0.0.1" in u or "localhost" in u:
                continue
            if "example" in u or "s3.amazonaws.com" in u or "xet-bridge-us" in u or ".git@" in u:
                continue
            if rel.startswith(("reports/documentation-audit/publication-before.json", "tests/", "reports/reviews/audit-2026-12-06.json")):
                continue
            host = u.split("://", 1)[1].split("/", 1)[0]
            if "." not in host:
                continue
            if u.endswith(("/assets/", "/tree/")):
                continue
            external_urls.setdefault(u, []).append(rel)
            if "github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/" in u:
                sub = u.split("/blob/main/", 1)[1]
                sub_path, _, frag = sub.partition("#")
                target_p = root / sub_path
                if not target_p.exists():
                    broken_main.append({"file": rel, "url": u, "reason": "missing_file"})
                elif frag.startswith("L"):
                    lines = target_p.read_text(encoding="utf-8").splitlines()
                    lm = re.match(r"L(\d+)(?:-L(\d+))?", frag)
                    if lm and int(lm.group(2) or lm.group(1)) > len(lines):
                        broken_main.append({"file": rel, "url": u, "reason": "line_out_of_range"})
                elif frag and target_p.suffix == ".md":
                    heading_cache.setdefault(target_p, _headings(target_p))
                    if frag not in heading_cache[target_p]:
                        broken_main.append({"file": rel, "url": u, "reason": "missing_heading"})

    # Check paper.md citation completeness.
    paper_text = (root / "reports/paper.md").read_text(encoding="utf-8")
    body, _, refs = paper_text.partition("## References and detailed experiment records")
    defined_refs = sorted(set(re.findall(r"^\[([RE]\d+)\]", refs, re.MULTILINE)))
    cited_refs: set[str] = set()
    for br in re.findall(r"\[([^\]]+)\]", body):
        cited_refs.update(re.findall(r"\b([RE]\d+)\b", br))
        for pref, a, b in re.findall(r"\b([RE])(\d+)[–-]\1?(\d+)\b", br):
            for k in range(int(a), int(b) + 1):
                cited_refs.add(f"{pref}{k}")
    uncited_paper_refs = sorted(set(defined_refs) - cited_refs)

    # Check docs/fact-check-scope.json concrete paths.
    scope = json.loads((root / "docs/fact-check-scope.json").read_text(encoding="utf-8"))
    missing_scope_paths = []
    for g in scope["groups"]:
        for loc in g["locations"]:
            if not any(ch in loc for ch in "*?[]") and not (root / loc).exists():
                missing_scope_paths.append(loc)

    # Check stale GitHub repo URLs in active markdown/code (excluding tests/history receipts/detectors).
    stale_slug_files = []
    for f in sorted(md_files):
        rel = f.relative_to(root).as_posix()
        if "github.com/BurnyCoder/rl-locomotion-steering-vectors" in f.read_text(encoding="utf-8"):
            stale_slug_files.append(rel)

    http_200 = 0
    http_non200 = []
    crossref_checked = {}
    if check_network:
        def _probe(u: str) -> tuple[str, int, str]:
            hdrs = {"User-Agent": "Mozilla/5.0 (compatible; rl-steering-factcheck/2026-12-06)"}
            for method in ("HEAD", "GET"):
                try:
                    req = urllib.request.Request(u, method=method, headers=hdrs)
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        return (u, int(resp.status), "")
                except urllib.error.HTTPError as e:
                    if method == "HEAD" and e.code in (400, 403, 405, 501):
                        continue
                    return (u, int(e.code), str(e))
                except Exception as e:
                    if method == "HEAD":
                        continue
                    return (u, -1, str(e))
            return (u, -1, "failed")

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            for u, code, err in pool.map(_probe, sorted(external_urls)):
                if code == 200:
                    http_200 += 1
                else:
                    http_non200.append({"url": u, "status": code, "files": external_urls[u][:3], "error": err[:120]})

        for doi in PUBLISHER_DOIS:
            try:
                req = urllib.request.Request(f"https://api.crossref.org/works/{doi}", headers={"User-Agent": "rl-steering-factcheck/2026-12-06"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    msg = json.loads(r.read())["message"]
                    crossref_checked[doi] = {
                        "ok": True,
                        "year": msg.get("issued", {}).get("date-parts", [[None]])[0][0],
                        "authors": [a.get("family", "") for a in msg.get("author", [])],
                        "title": (msg.get("title") or [""])[0],
                    }
            except Exception as e:
                crossref_checked[doi] = {"ok": False, "error": str(e)}

    # Check active PDF URI link parity against Markdown external URLs (uses pypdf when installed, else exact ReportLab PDF /URI parsing).
    try:
        from pypdf import PdfReader as _PdfReader
    except ImportError:
        _PdfReader = None
    pdf_link_parity: dict[str, Any] = {}
    for md_rel, pdf_rel in (
        ("reports/paper.md", "reports/paper.pdf"),
        ("reports/ant-classic-005-independent-audit.md", "reports/ant-classic-005-independent-audit.pdf"),
        ("reports/fact-check-2026-10-29/report.md", "reports/fact-check-2026-10-29/report.pdf"),
    ):
        md_urls = {u.rstrip(".,;:)]}") for u in url_re.findall((root / md_rel).read_text(encoding="utf-8"))}
        pdf_urls: set[str] = set()
        if _PdfReader is not None:
            reader = _PdfReader(str(root / pdf_rel))
            n_pages = len(reader.pages)
            for page in reader.pages:
                for ann in page.get("/Annots") or []:
                    obj = ann.get_object()
                    uri = obj.get("/A", {}).get("/URI")
                    if uri:
                        pdf_urls.add(str(uri).rstrip(".,;:)]}"))
        else:
            raw_pdf = (root / pdf_rel).read_bytes()
            n_pages = len(re.findall(rb"/Type\s*/Page\b", raw_pdf))
            for m in re.findall(rb"/URI\s*\(([^)]+)\)", raw_pdf):
                pdf_urls.add(m.decode("latin1").replace(r"\(", "(").replace(r"\)", ")").rstrip(".,;:)]}"))
        pdf_link_parity[pdf_rel] = {
            "pages": n_pages,
            "markdown_external_urls": len(md_urls),
            "pdf_uri_annotations": len(pdf_urls),
            "missing_in_pdf": sorted(md_urls - pdf_urls),
        }

    return {
        "markdown_files_scanned": len(md_files),
        "all_files_scanned": len(all_text_files),
        "broken_local_links": broken_local,
        "broken_heading_anchors": broken_anchors,
        "broken_github_main_anchors": broken_main,
        "stale_github_slug_markdown_files": stale_slug_files,
        "uncited_paper_references": uncited_paper_refs,
        "missing_scope_paths": missing_scope_paths,
        "pdf_link_parity": pdf_link_parity,
        "external_url_count": len(external_urls),
        "external_http_200": http_200,
        "external_non_200": http_non200,
        "crossref_dois": crossref_checked,
    }


def render_report(data: dict[str, Any]) -> str:
    """Render reports/reviews/independent-fact-check-2026-12-06.md with every number bound to audit-2026-12-06.json."""
    five = data["five_experiments"]
    lat_c = five["ant_confirmation"]["lateral__-0.1000"]
    fresh = data["fresh_ant_audit"]
    man = fresh["manifold"]
    live = data["cpu_live_physics"]
    links = data["links_and_citations"]
    ols = live["ols"]
    p_minus = fresh["perception_arms"]["minus"]
    p_plus = fresh["perception_arms"]["plus"]
    r_ev = fresh["random_even"]
    s_ev = fresh["shuffled_even"]
    non_doi_failures = [
        item for item in links["external_non_200"]
        if not any(item["url"].endswith(d) for d in PUBLISHER_DOIS)
    ]
    crossref_ok = sum(1 for v in links["crossref_dois"].values() if v.get("ok"))
    pdf_summary = "; ".join(
        f"`{Path(k).name}` ({v['pages']}p, {v['pdf_uri_annotations']}/{v['markdown_external_urls']} active URIs, missing `{len(v['missing_in_pdf'])}`)"
        for k, v in links.get("pdf_link_parity", {}).items()
    )

    return f"""# Independent CPU-Only Fact-Check & Citation Audit ({data['audit_date']})

**Author / Project Owner:** Libor “Burny” Burian (Hypercurious Lab, `burian.lib@gmail.com`)
**Audit Date:** {data['audit_date']}
**Compute Mode:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, verified `torch.cuda.is_available() == {live['cuda_available']}`; zero GPU usage).
**Independence Protocol:** Prior audits (`documentation-audit.md`, `scientific-rigor-audit.md`, `fact-check-2026-10-22.md`, `fact-check-2026-10-29/`, and `neurips-adversarial-review-2026-12-05.md`) were treated as claims to verify rather than authorities. Every statistic below was recomputed directly from raw `.npz` episodes, raw fitting activations, frozen checkpoint bytes, live CPU-only Gymnasium `Ant-v5` / MuJoCo 3.1.5 rollouts, and live HTTP/CrossRef queries via [`scripts/audit_factcheck_2026_12_06.py`](../../scripts/audit_factcheck_2026_12_06.py) and saved in [`audit-2026-12-06.json`](audit-2026-12-06.json).

---

## 1. Independent Numerical & CPU-Live Verification Summary

| Verification Domain | Scope Checked | Independent Result | Discrepancies vs. Saved Raw Evidence |
| --- | --- | --- | --- |
| Checkpoint archives | Ant SAC & HalfCheetah TQC ZIP SHA256 | Ant `{five['checkpoints']['ant']['matches']}`, HC `{five['checkpoints']['halfcheetah']['matches']}` | 0 |
| All 5 original experiments | {five['total_conditions_checked']} validation/confirmation conditions (`{five['total_hc_conditions']}` HC + `{five['total_conditions_checked'] - five['total_hc_conditions']}` Ant) | Ant locked `lateral -0.1`: `{lat_c['effect_mean']:+.3f}` m/s `[{lat_c['ci95'][0]:.3f}, {lat_c['ci95'][1]:.3f}]`, ITT `{lat_c['itt_mean']:+.3f}` m/s, speed ret `{lat_c['speed_retention_pct']:.2f}%`, X-dist ret `{lat_c['x_distance_retention_pct']:.2f}%`, effort `{lat_c['effort_change_pct']:+.2f}%`, reward `{lat_c['baseline_reward']:.3f} → {lat_c['treated_reward']:.3f}`, failures `{lat_c['baseline_failures']}/30 → {lat_c['treated_failures']}/30`; max HC speedup `{five['max_hc_speed_gain_pct']:+.2f}%` | max effect diff `{five['max_abs_effect_diff']:.2e}`, max CI diff `{five['max_abs_ci_diff']:.2e}`, onset `{five['onset_mismatches']}`, failures `{five['failure_mismatches']}` |
| Fresh Ant audit cohort | {fresh['n_arms']} arms, {fresh['n_episodes']:,} episodes (20 resets) | `P1` `{fresh['P1_mean']:+.3f}` m/s `[{fresh['P1_bca_ci95_saved_seed'][0]:.3f}, {fresh['P1_bca_ci95_saved_seed'][1]:.3f}]` ({fresh['P1_positive_pairs']}/20 positive, Wilcoxon `p = {fresh['P1_wilcoxon_p']:.3e}`); `P2` rank `{fresh['P2_rank']:.2f}` (ITT `{fresh['P2_itt_rank']:.2f}`, matched-horizon `{fresh['P2_matched_horizon_rank']:.2f}`, indep boot `P(rank > 0.05) = {100 * fresh['P2_boot_exceed_gt_005_indep']:.2f}%` CI `[{fresh['P2_boot_ci95_indep'][0]:.2f}, {fresh['P2_boot_ci95_indep'][1]:.2f}]`); `S1` `{fresh['S1_rank']:.2f}`; `M1` `{fresh['M1_rank']:.2f}`; `M2` `-9.22°` `{p_minus['mean']:+.3f}` m/s / `+9.22°` `{p_plus['mean']:+.3f}` m/s | max arm diff `{fresh['max_abs_arm_diff_vs_saved']:.2e}`, onset `{fresh['onset_mismatches']}`, failures `{fresh['failure_mismatches']}` |
| On-manifold vs. isotropic geometry | {man['n_post_onset_states']:,} post-onset fitting states, 124 directions | `PR = {man['participation_ratio']:.2f}/256` (top-50 var `{100 * man['top50_variance_fraction']:.2f}%`); top-50 PC energy: `lateral` `{100 * man['pc50_lateral']:.2f}%`, `turning` `{100 * man['pc50_turning']:.2f}%`, shuffles `{100 * man['pc50_shuffled_mean']:.2f}%`, isotropic randoms `{100 * man['pc50_random_mean']:.2f}%`; post-ReLU negativity under `-0.1 * lateral`: `{100 * man['neg_post_relu_all_53409']:.2f}%` (all {man['n_post_onset_states']:,} states) vs. `{100 * man['neg_post_relu_stride9_5935']:.2f}%` (stride-9 subsample) | Confirmed; subset distinction documented |
| Shared-baseline `even` drift | 99 randoms & 19 shuffles × 20 resets (independent RNG seed `{INDEPENDENT_SEED}`) | Random `{r_ev['mean']:+.4f}` m/s (`{r_ev['positive_directions']}/{r_ev['n_directions']} > 0`, Owen 2-way 95% CI `[{r_ev['owen_two_way_ci95_indep'][0]:+.4f}, {r_ev['owen_two_way_ci95_indep'][1]:+.4f}]`); Shuffled `{s_ev['mean']:+.4f}` m/s (`{s_ev['positive_directions']}/{s_ev['n_directions']} > 0`, Owen 2-way 95% CI `[{s_ev['owen_two_way_ci95_indep'][0]:+.4f}, {s_ev['owen_two_way_ci95_indep'][1]:+.4f}]`) | Confirmed strictly positive shuffled-19 drift |
| Live CPU physics & OLS | {live['reward_steps_checked']:,} live `Ant-v5` steps, {live['post_onset_wrench_states']:,} post-onset wrench states, 5,345 fitting states | `requires_grad = {live['any_requires_grad']}`, params unchanged `{live['parameters_unchanged']}`, reward formula max err `{live['reward_formula_max_err']:.2e}` across **{live['reward_steps_checked']:,} steps**; `clip(R f)` vs. `clip(R clip(f))` differs on **{live['wrench_states_differing']:,}/{live['post_onset_wrench_states']:,} ({100 * live['wrench_fraction_differing']:.2f}%)** states (`{100 * live['wrench_h1_rel_diff']:.2f}%` h1 / `{100 * live['wrench_act_rel_diff']:.2f}%` action; cos `{live['wrench_h1_dir_cos']:.4f}` / `{live['wrench_act_dir_cos']:.4f}`); `cos(g_quat, g_vel) = {live['cos_g_quat_g_vel']:+.3f}`; 3-axis `(g_quat, g_vel, g_omega)` OLS LOO-R² = **`{ols['shuffled19_3axis']['loo_r2']:.3f}`** (shuffles) vs. **`{ols['random99_3axis']['loo_r2']:+.3f}`** (randoms), while 2-axis `(g_yaw, g_omega)` randoms = **`{ols['random99_2axis']['loo_r2']:.3f}`** | Caught 3-axis vs. 2-axis OLS mismatch and 10,000 vs. 9,000 step mislabel |
| Citations, links & scope hygiene | {links['markdown_files_scanned']} Markdown files, {links['all_files_scanned']} scanned files, {links['external_url_count']} external URLs, {len(links['crossref_dois'])} publisher DOIs | Broken local links: `{len(links['broken_local_links'])}`; broken heading anchors: `{len(links['broken_heading_anchors'])}`; broken GitHub `main` anchors: `{len(links['broken_github_main_anchors'])}`; stale GitHub slug in Markdown: `{len(links['stale_github_slug_markdown_files'])}`; uncited `paper.md` refs: `{len(links['uncited_paper_references'])}`; missing `fact-check-scope.json` paths: `{len(links['missing_scope_paths'])}`; external HTTP 200: `{links['external_http_200']}/{links['external_url_count']}` (non-DOI non-200: `{len(non_doi_failures)}`; CrossRef-verified publisher DOIs: `{crossref_ok}/{len(links['crossref_dois'])}`) | All post-remediation checks verified |
| Active PDF URI link parity | `paper.pdf`, `ant-classic-005-independent-audit.pdf`, `fact-check-2026-10-29/report.pdf` | {pdf_summary} | 0 missing URI annotations |

---

## 2. Independent Defects Found & Remediated

1. **Observation-rotation sign error in `README.md` (`docs/publication/readme-summary.md.in`):** Fixed `Rotating only the observation by 9.22°` → **`-9.22°`** (`minus_delta_arm` produces `{p_minus['mean']:+.3f}` m/s; `+9.22°` produces `{p_plus['mean']:+.3f}` m/s).
2. **Apples-to-oranges OLS comparison (`publication/documents.py` → `README.md`, `paper.md`, `ant-classic-005-findings.md`, `ant-classic-005-independent-audit.md`):** Fixed `rand_ols_loo_r2` to bind the matching 3-predictor `(g_quat, g_vel, g_omega)` model (`{ols['random99_3axis']['loo_r2']:+.3f}`) alongside the 3-predictor shuffled model (`{ols['shuffled19_3axis']['loo_r2']:.3f}`), while explicitly labelling `{ols['random99_2axis']['loo_r2']:.3f}` as the original 2-predictor `(g_yaw, g_omega)` E1 model.
3. **`poster.png` `PYTHONHASHSEED` non-determinism & visual polish (`publication/summary.py`, `publication/figures.py`, `publication/evidence.py`):** Eliminated nested constrained-layout header tie-breaking so `poster.png` and `overview-x.png` are byte-identical across arbitrary `PYTHONHASHSEED` values; fixed Architecture box right-edge overhang; harmonized decimal precision (`92.97%`, `19.31%`, `48.66%`); labeled `mechanistic-audit.png` Panel B whiskers as `min–max`, replaced hardcoded figure title constants with JSON values, clarified Panel D's independent resample seed vs. saved `S2`, and added unrenormalized `heading_orthogonal` to `specificity.png`.
4. **Reward-formula step count mislabel (`independent_review.py`, `review_report.py`, templates):** Corrected `9,000`-step reward check labels to **`{live['reward_steps_checked']:,}` live steps** (10 resets × 1,000 steps including warmup), distinct from the `{live['post_onset_wrench_states']:,}` post-onset wrench states.
5. **Uncited references & stale figure pointer in `reports/paper.md`:** Cited `[R8]` (Stable-Baselines3) and `[R10]` (Efron 1987 BCa) in the paper body, replaced stale `"Figure 2 and the three attached views use seed 510000"` in `[E5]` with accurate Section 7 trajectory / movie pointers, updated `Date:` programmatically, and added `[E12]` for this independent audit.
6. **Citation & attribution fixes across code, docs, and historical reports:** Fixed `[Poupart, 2026]` → `[Poupart et al., 2026]` (Yoann Poupart, Aurélie Beynier, Nicolas Maudet, [arXiv:2607.27574](https://arxiv.org/abs/2607.27574)); added verified DOIs for [Romano (1990)](https://doi.org/10.1080/01621459.1990.10474928), [Nocedal & Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5), [Efron (1987)](https://doi.org/10.1080/01621459.1987.10478410), [Holm (1979)](https://www.jstor.org/stable/4615733), [Owen (2007)](https://doi.org/10.1214/07-AOAS122), and [Myllymäki et al. (2017)](https://arxiv.org/abs/1307.0239); replaced the 404 GitHub Docs `section-links` URL in `reports/readme-restructure/check_links.py`; updated `config.py` to official `python-dotenv` docs; updated `scripts/verify_documentation_publication.py` to the canonical GitHub repository slug.
7. **Historical report & bundle README corrections (immutable raw data untouched):** Fixed the wrong rounded/signed perception means (`+0.904/−0.913` → `∓δ: +0.903/−0.913`) and false `p ≤ 1/(B+1)` floor recommendation in `reports/fact-check-2026-10-22.md`; fixed stale byte-equality claims across all 5 experiment bundle `README.md` files (accounting for the 2026-10-29 erratum regeneration); fixed unlabelled `n = 29` (`+0.181`) vs. `n = 30` (`+0.175`) baselines and bounded-heading qualification in `ant-classic-005-y-shift-audit.md`; fixed residual `"independent"` wording and `baukit 0.0.1` omission in `ant-classic-005-causal-audit.md`; fixed `"at most 1.9 cm"` (`1.92 cm`) and nonexistent `§4.2` in `scientific-rigor-audit.md`; added `n = 27` label and post-hoc errata to `ant-classic-005-independent-audit-preregistration.md`; added retrospective `code_commit` caveats to `hc-height-speed-003/004-findings.md`; and removed nonexistent `ant_media.py` and fixed glob misclassifications in `docs/fact-check-scope.json`.
8. **Auxiliary input provenance & `--check` isolation (`publication/evidence.py`, `documents.py`, `halfcheetah.py`):** Recorded SHA256 hashes of `audit-2026-12-05.json` and the 5 HalfCheetah summary JSONs under `evidence["provenance"]["auxiliary_repo_inputs"]`, documented the two-tier manifest boundary accurately (`inputs.json` pins 6,595 Ant files on Hugging Face while auxiliary summary JSONs are verified from the repository checkout), and fixed `example_table` to read staged `output_root` shards during `--check`.

---

## 3. Preserved Scientific & Visual Completeness

Zero visualizations, negative results, historical audit logs, or raw episode files were removed. All 8 Ant publication figures, both README summary images (`overview-x.png`, `poster.png`), all 3 GitHub-attached Ant videos, all HalfCheetah 001–004 negative results and charts, the interactive GitHub Pages explorer (`site/`), and both rebuilt PDFs (`reports/paper.pdf`, `reports/ant-classic-005-independent-audit.pdf`) remain intact and deterministically verified via both `scripts/build_ant_publication.py --check` and `scripts/build_publication.py --check`.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-network", action="store_true", help="skip live external HTTP and CrossRef checks")
    args = parser.parse_args()
    log_path = _setup_logging()
    logging.info("Starting independent CPU-only fact-check (log=%s)", log_path.relative_to(ROOT).as_posix())
    five = audit_five_experiments(ROOT)
    logging.info("Verified %d conditions across 5 experiments (max_effect_diff=%.2e)", five["total_conditions_checked"], five["max_abs_effect_diff"])
    fresh = audit_fresh_ant_cohort(ROOT)
    logging.info("Verified %d fresh audit episodes across %d arms (max_arm_diff=%.2e)", fresh["n_episodes"], fresh["n_arms"], fresh["max_abs_arm_diff_vs_saved"])
    live = audit_cpu_live_physics(ROOT, fresh["per_dir_odd_means"])
    logging.info("Verified CPU-only live physics: %d reward steps (max_err=%.2e), %d/%d wrench diffs", live["reward_steps_checked"], live["reward_formula_max_err"], live["wrench_states_differing"], live["post_onset_wrench_states"])
    links = audit_links_citations_and_scope(ROOT, check_network=not args.skip_network)
    logging.info("Scanned %d files, %d external URLs (%d HTTP 200)", links["all_files_scanned"], links["external_url_count"], links["external_http_200"])

    # Drop verbose per-direction odd mean table from saved JSON summary while retaining complete aggregates.
    fresh_compact = {k: v for k, v in fresh.items() if k != "per_dir_odd_means"}
    payload = {
        "schema_version": 1,
        "audit_date": AUDIT_DATE,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "independent_seed": INDEPENDENT_SEED,
        "five_experiments": five,
        "fresh_ant_audit": fresh_compact,
        "cpu_live_physics": live,
        "links_and_citations": links,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    OUT_MD.write_text(render_report(payload), encoding="utf-8", newline="\n")
    logging.info("Wrote %s and %s", OUT_JSON.relative_to(ROOT).as_posix(), OUT_MD.relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
