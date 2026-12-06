"""Measured Ant figures from the publication schema, never a simulator rerun.

Uses Matplotlib's documented plot, error-bar and layout APIs:
https://matplotlib.org/stable/users/explain/axes/arranging_axes.html
https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.errorbar.html
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREEN, GRAY = "#2864b7", "#b95519", "#16816a", "#6e7480"
# Local: arms drawn in trajectories.png. Global: the README example table reports these same episodes.
# Ids absent from a cohort are skipped (e.g. heading_parallel/heading_orthogonal exist only in fresh_audit).
TRAJECTORY_ARMS = ("baseline", "lateral__-0.1000", "turning__-0.1000", "lateral_random1__-0.1000", "heading_parallel__-0.1000", "heading_orthogonal__-0.1000")


def trajectory_rows(cohort: dict) -> list[dict]:
    """Select plotted arms by identity and sign only, never by measured outcome."""
    return [row for row in cohort["conditions"] if row["id"] in TRAJECTORY_ARMS or (row["kind"] == "perception" and row["alpha"] < 0)]


def _color(row: dict) -> str:
    """Keep the same arm colors across trajectory, reward and comparison figures."""
    return {"baseline": GRAY, "primary": BLUE, "other_label": ORANGE, "random": "#8058aa", "shuffled": "#a25578", "action_bias": "#8e7220", "perception": "#952d2d", "ablation": GREEN}[row["kind"]]


def _cohort(evidence: dict, name: str) -> dict:
    """Select an existing cohort, failing if its evidence is absent."""
    return next(item for item in evidence["cohorts"] if item["id"] == name)


def _save(figure, path: Path) -> Path:
    """Deterministic PNG metadata and a common resolution support exact regeneration checks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, facecolor="white", metadata={"Software": "Ant saved-evidence publication"})
    plt.close(figure)
    return path


def _comparison(rows: list[dict], title: str, path: Path) -> Path:
    """Show every chosen arm with its historical or explicitly descriptive paired interval."""
    figure, axis = plt.subplots(figsize=(8.6, max(3.4, .42 * len(rows) + 1.5)), layout="constrained")
    draw_comparison(axis, rows)
    figure.suptitle(title, fontsize=11.5)
    figure.supxlabel("95% intervals; exact methods and all conditions in evidence.json. Failed episodes remain included.", fontsize=8)
    return _save(figure, path)


def draw_comparison(axis, rows: list[dict], labelsize: float = 8) -> None:
    """Local: forest plot of paired world-Y changes on one axis. Global: reused by figures and summary images."""
    for index, row in enumerate(rows):
        value, interval = row["pairedEffect"]["mean"], row["pairedEffect"]["ci95"]
        color = _color(row)
        axis.plot(value, index, "o", color=color, markersize=5)
        if interval is not None:
            axis.hlines(index, interval[0], interval[1], color=color, linewidth=1.5)
    labels = [f"{row['label']}  ·  failures {row['metrics']['failures']}/{row['n_pairs']}" for row in rows]
    axis.set(yticks=range(len(rows)), yticklabels=labels, xlabel="Paired change in world-Y velocity (m/s)")
    axis.invert_yaxis()
    axis.axvline(0, color=GRAY, linewidth=.8, linestyle="--")
    axis.grid(axis="x", alpha=.18)
    axis.tick_params(axis="y", labelsize=labelsize)


def _strength(evidence: dict, path: Path) -> Path:
    """Keep label families apart while plotting the same measured world coordinate."""
    rows = _cohort(evidence, "validation")["conditions"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained", sharey=True)
    for axis, family in zip(axes, ("lateral", "turning")):
        vectors = sorted({row["vector"] for row in rows if row["vector"].startswith(family)})
        for vector in vectors:
            points = sorted((row for row in rows if row["vector"] == vector), key=lambda row: row["alpha"])
            # Anchor each curve at the exact unsteered reference (0, 0) so linear segments do not imply a nonzero intercept at alpha=0.
            xs = [row["alpha"] for row in points if row["alpha"] < 0] + [0.0] + [row["alpha"] for row in points if row["alpha"] > 0]
            ys = [row["pairedEffect"]["mean"] for row in points if row["alpha"] < 0] + [0.0] + [row["pairedEffect"]["mean"] for row in points if row["alpha"] > 0]
            line, = axis.plot(xs, ys, ".-", linewidth=1.2, label=vector)
            for row in points:
                interval = row["pairedEffect"]["ci95"]
                axis.vlines(row["alpha"], interval[0], interval[1], color=line.get_color(), alpha=.35)
        axis.axhline(0, color=GRAY, linewidth=.8, linestyle="--")
        axis.axvline(0, color=GRAY, linewidth=.6, linestyle=":")
        axis.set(xlabel="Activation strength (bias uses its own scale)", title=f"{family.capitalize()} extraction family")
        axis.legend(fontsize=7, frameon=False)
        axis.grid(alpha=.15)
    axes[0].set_ylabel("Paired world-Y velocity change (m/s)")
    figure.suptitle("Original validation: strength selection data (anchored at exact α=0 reference), not held-out confirmation")
    return _save(figure, path)


def _specificity(evidence: dict, path: Path) -> Path:
    """Show all random/shuffle controls and mechanism directions on one common scale."""
    table = evidence["audit"]["fresh"]["directions"]
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), layout="constrained")
    draw_specificity(axes, table)
    figure.suptitle("Fresh audit: sign-dependent response and sign-independent drift (including orthogonal ablation)")
    return _save(figure, path)


def draw_specificity(axes, table: dict, legend_size: float = 7) -> None:
    """Local: odd-response histogram and odd/even scatter on two axes. Global: shared with the poster."""
    randoms = [item for name, item in table.items() if name.startswith("random")]
    shuffled = [item for name, item in table.items() if name.startswith("shuffled")]
    axes[0].hist([abs(item["odd"]) for item in randoms], bins=16, color=GRAY, edgecolor="white", label=f"Random directions (n={len(randoms)})")
    axes[0].plot([abs(item["odd"]) for item in shuffled], [-.5] * len(shuffled), "|", color=ORANGE, markersize=7, label=f"Shuffled labels (n={len(shuffled)})")
    named_specs = (
        ("lateral", "Primary (lateral)", BLUE, "o"),
        ("turning", "Other label (turning)", ORANGE, "s"),
        ("heading_parallel", "Heading parallel", "#2a9d8f", "*"),
        ("heading_orthogonal", "Heading orthogonal", "#1f7a8c", "v"),
        ("heading_axis_renorm", "Heading axis renorm", GREEN, "P"),
        ("heading_orthogonal_renorm", "Orthogonal renorm", "#8e3a80", "D"),
    )
    for name, label, color, marker in named_specs:
        if name not in table:
            continue
        axes[0].axvline(abs(table[name]["odd"]), color=color, linewidth=1.5, linestyle="--" if "orthogonal" in name else "-", label=label)
        axes[1].scatter(table[name]["odd"], table[name]["even"], color=color, marker=marker, label=label, s=42, zorder=5)
    axes[1].scatter([item["odd"] for item in randoms], [item["even"] for item in randoms], color=GRAY, s=11, alpha=.6, label=f"Random (n={len(randoms)})")
    axes[1].scatter([item["odd"] for item in shuffled], [item["even"] for item in shuffled], edgecolors=ORANGE, facecolors="none", marker="^", s=22, label=f"Shuffled (n={len(shuffled)})")
    axes[0].set(xlabel="Absolute odd world-Y response (m/s)", ylabel="Direction count")
    axes[0].set_xlim(right=max(abs(item["odd"]) for item in table.values()) * 1.08)
    axes[1].set(xlabel="Odd world-Y response (m/s)", ylabel="Even world-Y response (m/s)")
    axes[1].axhline(0, color=GRAY, linewidth=.7)
    axes[1].axvline(0, color=GRAY, linewidth=.7)
    # Place legends cleanly in top-right / upper-left empty quadrants so no line or data point is obscured.
    axes[0].legend(fontsize=legend_size, loc="upper right", framealpha=0.92, edgecolor="#d4dce2")
    axes[1].legend(fontsize=legend_size, loc="upper left", framealpha=0.92, edgecolor="#d4dce2")
    for axis in axes:
        axis.grid(alpha=.12)


def _reward(evidence: dict, path: Path) -> Path:
    """Plot recorded rewards and the actual available-episode count, with no post-failure fill."""
    figure, axes = plt.subplots(2, 2, figsize=(10, 5.2), layout="constrained", height_ratios=[3, 1], sharex="col")
    dt = evidence["metadata"]["dt"]
    for column, cohort_id in enumerate(("confirmation", "fresh_audit")):
        rows = _cohort(evidence, cohort_id)["conditions"]
        chosen = [row for row in rows if row["id"] in ("baseline", "lateral__-0.1000", "heading_parallel__-0.1000", "lateral_shuffled__-0.2000") or (row["kind"] == "perception" and row["alpha"] < 0)]
        for row in chosen:
            windows = row["reward_windows"]
            seconds = [point["start"] * dt for point in windows]
            counts = [point["n"] for point in windows]
            line, = axes[0, column].plot(seconds, [point["mean"] for point in windows], ".-", linewidth=1.4, color=_color(row), label=row["label"])
            # Extend the post-step count to the final window's end time so the last 100-step bin is visible.
            axes[1, column].step(seconds + [windows[-1]["end"] * dt], counts + [counts[-1]], where="post", color=line.get_color())
        axes[0, column].set(title=_cohort(evidence, cohort_id)["label"], ylabel="Original reward / recorded transition")
        axes[0, column].legend(fontsize=7, frameon=False)
        axes[1, column].set(xlabel="Simulation time (s; reward plotted at 100-step window start)", ylabel="Episodes")
        for axis in axes[:, column]:
            axis.axvline(evidence["metadata"]["warmup"] * dt, color=GRAY, linestyle="--", linewidth=.8)
            axis.grid(alpha=.15)
    figure.suptitle("Evaluation reward, not training curves · equal available-episode means in 100-step windows")
    return _save(figure, path)


def _trajectories(evidence: dict, root: Path, path: Path) -> Path:
    """The first predetermined reset illustrates arms without selecting for visual success."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for axis, cohort_id in zip(axes, ("validation", "fresh_audit")):
        draw_trajectories(axis, _cohort(evidence, cohort_id), root)
    figure.supxlabel("Positions integrate saved velocities from reset; equal axis scale. Cross marks a failed episode endpoint.", fontsize=8)
    return _save(figure, path)


def draw_trajectories(axis, cohort: dict, root: Path, legend_size: float = 6.5) -> None:
    """Local: first predetermined reset of each plotted arm. Global: shared with summary images."""
    for row in trajectory_rows(cohort):
        shard = json.loads((root / "site" / row["episodesUrl"]).read_text(encoding="utf-8"))
        arm = shard["episodes"][0]["treated"]
        style = "--" if "orthogonal" in row["vector"] else "-"
        axis.plot(arm["x"], arm["y"], label=row["label"], linewidth=1.3, color=_color(row), linestyle=style)
        axis.plot(arm["x"][-1], arm["y"][-1], "x" if arm["failed"] else "o", color=_color(row), markersize=4)
    axis.set(xlabel="World X displacement (m)", ylabel="World Y displacement (m)", title=f"{cohort['id']}: predetermined seed {cohort['seeds'][0]}")
    axis.set_aspect("equal", adjustable="datalim")
    axis.legend(fontsize=legend_size, frameon=False)
    axis.grid(alpha=.15)


def _architecture(path: Path) -> Path:
    """Explain the actual frozen-policy data flow, not a hypothetical training architecture."""
    figure, axis = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
    draw_architecture(axis)
    figure.suptitle("Ant activation steering: policy weights frozen; publication reads saved evidence only")
    return _save(figure, path)


def draw_architecture(axis, fontsize: float = 9) -> None:
    """Local: boxes-and-arrows data flow on one axis. Global: shared with the poster."""
    axis.set(xlim=(0, 10), ylim=(0, 3))
    axis.axis("off")
    labels = [(1.3, 2.1, "Saved fitting episodes\ncontrastive activation means"), (4.5, 2.1, "Frozen SAC actor\nfirst ReLU + alpha × vector"), (8, 2.1, "Saved paired evaluation\nworld-Y, reward, failures"), (4.5, .5, "Validation locks strength\nconfirmation tests the choice"), (8, .5, "Evidence + provenance\ntables, figures, explorer")]
    for x, y, text in labels:
        axis.text(x, y, text, ha="center", va="center", fontsize=fontsize, bbox={"boxstyle": "round,pad=0.6", "fc": "#eef4fa", "ec": BLUE})
    for start, end in (((2.6, 2.1), (3.1, 2.1)), ((5.9, 2.1), (6.5, 2.1)), ((4.5, 1.55), (4.5, 1.0)), ((8, 1.55), (8, 1.0)), ((5.9, .5), (6.5, .5))):
        axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": GRAY})


def _mechanistic_audit(evidence: dict, path: Path) -> Path:
    """Visualize independent 2026-12-05 mechanistic & null-model findings from saved review JSON."""
    rev = evidence["independent_review"]
    bl = rev["jacobian_decomposition"]["blocks"]
    fg = rev["feature_gradients"]
    man = rev["activation_manifold"]
    p2f = rev["p2_fragility"]
    r_even = rev["random_even_summary"]
    s_even = rev["shuffled_even_summary"]

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), layout="constrained")

    # Panel A: Observation-block Jacobian cosines with lateral vs. turning.
    ax = axes[0, 0]
    block_labels = ["all\n(g_yaw)", "quat\nobs[1:5]", "vel\nobs[13:15]", "cfrc\nobs[27:]", "omega_z\nobs[18]"]
    lat_cos = [bl["all"]["cosines"]["lateral"], bl["quat"]["cosines"]["lateral"], bl["vel"]["cosines"]["lateral"], bl["cfrc"]["cosines"]["lateral"], fg["omega_z"]["cos_lateral"]]
    turn_cos = [bl["all"]["cosines"]["turning"], bl["quat"]["cosines"]["turning"], bl["vel"]["cosines"]["turning"], bl["cfrc"]["cosines"]["turning"], fg["omega_z"]["cos_turning"]]
    x = np.arange(len(block_labels))
    ax.bar(x - 0.18, lat_cos, width=0.35, color=BLUE, label="lateral")
    ax.bar(x + 0.18, turn_cos, width=0.35, color=ORANGE, label="turning")
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set(
        xticks=x,
        xticklabels=block_labels,
        ylabel="Cosine with first-ReLU gradient",
        ylim=(-0.85, 1.05),
        title=f"A. Block cosines (cos(g_quat, g_vel) = {rev['jacobian_decomposition']['pairwise_cosines']['quat__vs__vel']:+.2f})",
    )
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.15)

    # Panel B: Activation-manifold top-50 PC energy (on-manifold vs. isotropic randoms).
    ax = axes[0, 1]
    groups = [
        "lateral",
        "turning",
        "heading\nparallel",
        "heading\north.",
        f"shuffled\n(n={man['shuffled_group']['n']})",
        f"random\n(n={man['random_group']['n']})",
    ]
    pc50 = [
        100 * man["named_vectors"]["lateral"]["pc_energy"]["50"],
        100 * man["named_vectors"]["turning"]["pc_energy"]["50"],
        100 * man["named_vectors"]["heading_parallel"]["pc_energy"]["50"],
        100 * man["named_vectors"]["heading_orthogonal"]["pc_energy"]["50"],
        100 * man["shuffled_group"]["pc50_mean"],
        100 * man["random_group"]["pc50_mean"],
    ]
    bar_colors = [BLUE, ORANGE, GREEN, "#8e3a80", "#a25578", GRAY]
    bars = ax.bar(np.arange(len(groups)), pc50, color=bar_colors, width=0.6)
    # Show min-max range for shuffled and isotropic random ensembles, placing labels above whisker tops.
    shuf_max = 100 * man["shuffled_group"]["pc50_max"]
    rand_max = 100 * man["random_group"]["pc50_max"]
    ax.errorbar([4, 5], [pc50[4], pc50[5]],
                yerr=[[pc50[4] - 100 * man["shuffled_group"]["pc50_min"], pc50[5] - 100 * man["random_group"]["pc50_min"]],
                      [shuf_max - pc50[4], rand_max - pc50[5]]],
                fmt="none", ecolor="#222222", capsize=3, linewidth=1.2)
    label_tops = [pc50[0], pc50[1], pc50[2], pc50[3], shuf_max, rand_max]
    for bar, val, top in zip(bars, pc50, label_tops):
        ax.text(bar.get_x() + bar.get_width() / 2, top + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set(
        xticks=np.arange(len(groups)),
        xticklabels=groups,
        ylabel="Vector energy in top-50 PCs (%)",
        ylim=(0, 116),
        title=f"B. Top-50 PC energy (PR={man['participation_ratio']:.1f}/{man['dimension']}; min–max)",
    )
    ax.grid(axis="y", alpha=0.15)

    # Panel C: P2 comparison-rank fragility across estimands & 10,000 seed resamples.
    ax = axes[1, 0]
    y_pos = np.arange(3)
    ranks = [p2f["observed_rank"], rev["p2_matched_horizon_rank"], rev["p2_itt_rank"]]
    labels = ["Recorded |odd|\n(95% seed boot CI)", "Matched-horizon\n|odd|", "ITT fixed-horizon\n|odd|"]
    ax.plot(ranks, y_pos, "o", color=BLUE, markersize=6)
    ax.hlines(0, p2f["quantiles"]["q025"], p2f["quantiles"]["q975"], color=BLUE, linewidth=2.2, label="95% bootstrap CI")
    ax.hlines(0, p2f["quantiles"]["q25"], p2f["quantiles"]["q75"], color=BLUE, linewidth=5.0, alpha=0.45, label="IQR (25%–75%)")
    ax.axvline(0.05, color="#b22222", linestyle="--", linewidth=1.2, label="0.05 threshold")
    for idx, val in enumerate(ranks):
        offset_y = 0.28 if idx == 0 else -0.22
        ax.text(val + 0.003, idx + offset_y, f"{val:.2f}", fontsize=8, color="#1a2634", va="center")
    ax.set(yticks=y_pos, yticklabels=labels, xlabel=f"Comparison rank vs. {sum(key.startswith('random') for key in evidence['audit']['fresh']['directions'])} isotropic randoms", xlim=(0.0, 0.12), ylim=(-0.5, 2.45), title=f"C. P2 fragility: P(rank > 0.05) = {100 * p2f['prob_gt_threshold']:.1f}%")
    ax.invert_yaxis()
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.15)

    # Panel D: On-manifold shuffled-19 vs. off-manifold isotropic random-99 even drift.
    ax = axes[1, 1]
    ev_means = [r_even["mean"], s_even["mean"]]
    ev_cis = [r_even["two_way_ci95"], s_even["two_way_ci95"]]
    ev_labels = [f"{name} (n={item['n_directions']})\n{item['positive_directions']}/{item['n_directions']} > 0" for name, item in (("Random", r_even), ("Shuffled", s_even))]
    for idx, (m, ci, col) in enumerate(zip(ev_means, ev_cis, (GRAY, ORANGE))):
        ax.plot(m, idx, "o", color=col, markersize=6)
        ax.hlines(idx, ci[0], ci[1], color=col, linewidth=2.2)
        ax.text(m, idx - 0.22, f"{m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]", ha="center", fontsize=7.5)
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=0.9)
    ax.set(
        yticks=[0, 1],
        yticklabels=ev_labels,
        xlabel="Even world-Y shift (m/s; 10k Owen 2-way 95% CI)",
        ylim=(-0.6, 1.5),
        title="D. On-manifold even drift (seed 20261205)",
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15)

    figure.suptitle(f"Independent {rev['audit_date']} audit: observation-block structure, manifold mismatch, P2 fragility & even drift")
    return _save(figure, path)


def build_figures(evidence: dict, output_root: Path) -> list[Path]:
    """Build the complete Ant figure set from the shared data and episode shards."""
    folder = output_root / "reports/ant-publication/figures"
    confirmation = _cohort(evidence, "confirmation")["conditions"]
    fresh = _cohort(evidence, "fresh_audit")["conditions"]
    # Show both negative and positive named audit arms so positive-arm failures (e.g. heading_orthogonal_renorm +0.1) remain visible.
    ablations = [row for row in fresh if row["kind"] in ("baseline", "primary", "other_label", "ablation", "perception")]
    paths = [
        _comparison(confirmation, "Original confirmation: locked conditions and their costs", folder / "confirmation.png"),
        _comparison(ablations, "Fresh audit: primary, other-label and mechanism interventions (both signs)", folder / "ablations.png"),
        _strength(evidence, folder / "strength-response.png"),
        _specificity(evidence, folder / "specificity.png"),
        _reward(evidence, folder / "reward.png"),
        _trajectories(evidence, output_root, folder / "trajectories.png"),
        _architecture(folder / "architecture.png"),
    ]
    if evidence.get("independent_review"):
        paths.append(_mechanistic_audit(evidence, folder / "mechanistic-audit.png"))
    evidence["figures"] = [{"path": path.relative_to(output_root).as_posix(), "name": path.stem} for path in paths]
    return paths
