"""Local: thin CLI wrapper for the 2026-12-05 independent audit.
Global: run all raw, live-policy, physics, mechanistic, and link checks and save machine-readable evidence.

Usage: uv run --locked --no-sync python scripts/audit_independent_2026_12_05.py
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_locomotion_steering_vectors.independent_review import run_full_independent_audit
from rl_locomotion_steering_vectors.review_report import render_neurips_review
from rl_locomotion_steering_vectors.storage import load_json, save_json, start_logging


def main() -> int:
    """Run the independent audit, render the NeurIPS review, and fail on raw/replay mismatches."""
    parser = argparse.ArgumentParser(description="Run independent 2026-12-05 scientific audit and render NeurIPS review.")
    parser.add_argument("--render-only", action="store_true", help="Re-render Markdown review from existing audit-2026-12-05.json.")
    args = parser.parse_args()
    out_dir = ROOT / "reports/reviews"
    out_path = out_dir / "audit-2026-12-05.json"
    review_path = out_dir / "neurips-adversarial-review-2026-12-05.md"
    start_logging(out_dir / "logs")
    logging.info("Independent audit started; log_dir=%s render_only=%s", out_dir / "logs", args.render_only)
    if args.render_only:
        report = load_json(out_path)
    else:
        report = run_full_independent_audit(ROOT)
        save_json(out_path, report)
        logging.info("Wrote independent audit JSON: %s", out_path)
    review_path.write_text(render_neurips_review(report), encoding="utf-8", newline="\n")
    logging.info("Wrote NeurIPS adversarial review: %s", review_path)

    # Hard integrity assertions on raw recomputation & live replay.
    raw_val = report["raw"]["ant_validation"]
    if raw_val["onset_mismatches"] != 0 or raw_val["max_abs_effect_diff"] > 1e-12 or not raw_val["selection_rule_matches_saved"]:
        raise AssertionError(f"Validation / selection mismatch: {raw_val}")
    raw_conf = report["raw"]["ant_confirmation"]
    for cond, entry in raw_conf.items():
        if not entry["onset_all_equal"] or entry["saved_effect_diff"] > 1e-12 or entry["saved_ci_max_diff"] > 1e-12:
            raise AssertionError(f"Confirmation mismatch for {cond}: {entry}")
    fresh = report["raw"]["fresh_audit"]
    if fresh["onset_mismatches"] != 0 or fresh["max_abs_arm_mean_diff_vs_saved"] > 1e-12:
        raise AssertionError(f"Fresh audit mismatch: {fresh}")
    live = report["live"]
    if not live["checkpoint"]["sha256_verified"] or not live["checkpoint"]["parameters_unchanged"] or live["checkpoint"]["any_requires_grad"]:
        raise AssertionError(f"Checkpoint integrity failure: {live['checkpoint']}")
    if live["hook_vs_manual"]["max_abs_hook_vs_manual_diff"] > 1e-6 or live["hook_vs_manual"]["max_abs_post_hook_cleanup_diff"] > 0.0:
        raise AssertionError(f"Hook integrity failure: {live['hook_vs_manual']}")
    for rep in live["replays"]:
        if not (rep["length_equal"] and rep["terminated_equal"] and rep["onset_hash_equal"]) or rep["max_abs_obs_diff"] > 1e-6 or rep["max_abs_reward_diff"] > 1e-6:
            raise AssertionError(f"Replay mismatch: {rep}")
    if live["reward_formula_max_err_9000_steps"] > 1e-10:
        raise AssertionError(f"Ant-v5 reward formula mismatch: {live['reward_formula_max_err_9000_steps']}")
    if live["action_bias_check"]["max_abs_diff_vs_saved"] > 1e-6:
        raise AssertionError(f"Action bias recomputation mismatch: {live['action_bias_check']}")
    if live["gradient_recomputation"]["g_yaw_max_abs_diff"] > 1e-5 or live["gradient_recomputation"]["g_omega_max_abs_diff"] > 1e-5:
        raise AssertionError(f"Gradient recomputation mismatch: {live['gradient_recomputation']}")

    logging.info("All raw, live-checkpoint, hook, replay, reward, bias, and gradient integrity checks PASSED.")
    logging.info("Link audit: files=%d broken_local=%d forbidden_urls=%d external_urls=%d",
                 report["links"]["files_checked"], len(report["links"]["broken_local"]),
                 len(report["links"]["forbidden_urls"]), report["links"]["external_url_count"])
    print(json.dumps({
        "p2_fragility": fresh["p2_fragility"],
        "p2_itt_rank": fresh["p2_itt_rank"],
        "p2_matched_horizon_rank": fresh["p2_matched_horizon_rank"],
        "clean_randoms_beating_lateral": fresh["clean_randoms_beating_lateral"],
        "clean_shuffles_beating_lateral": fresh["clean_shuffles_beating_lateral"],
        "shuffled_even_summary": fresh["shuffled_even_summary"],
        "random_even_summary": fresh["random_even_summary"],
        "unclipped_wrench_h1": live["unclipped_wrench_h1"],
        "unclipped_wrench_action": live["unclipped_wrench_action"],
        "action_bias_check": live["action_bias_check"],
        "multi_axis_ols": live["multi_axis_ols"],
        "broken_local_links": report["links"]["broken_local"],
        "forbidden_urls": report["links"]["forbidden_urls"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
