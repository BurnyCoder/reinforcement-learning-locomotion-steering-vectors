"""README summary images: one X/Twitter-sized overview and one NeurIPS-shaped poster.

Local: compose existing drawing helpers and evidence-formatted text into two landscape PNGs.
Global: every number shown comes from documents.source_context (saved results and audits), so the
images cannot drift from the README tables. They are presentations, not evidence: they are not listed
in evidence["figures"], which keeps evidence.json and its Hugging Face mirror unchanged.

Layout APIs: https://matplotlib.org/stable/users/explain/axes/constrainedlayout_guide.html and
https://matplotlib.org/stable/gallery/subplots_axes_and_figures/subfigures.html
Poster shape: NeurIPS 2026 main-conference posters are 140 cm wide x 90 cm high, landscape
(https://neurips.cc/Conferences/2026/PosterInstructions, checked 2026-12-06).
"""

from __future__ import annotations

import json
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt

from .documents import SITE, source_context
from .figures import BLUE, GRAY, GREEN, ORANGE, _cohort, _color, _save, draw_comparison, draw_specificity, trajectory_rows
from .halfcheetah import context as halfcheetah_context

REPO = "github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors"
RED = "#a23a32"
SHORT_EFFECT_LABEL = "Paired Δ world-Y velocity (m/s)"  # Narrow poster axes; same quantity as figures.draw_comparison.


def headline_lines(context: dict) -> list[str]:
    """Local: positive headline sentences. Global: the same fields the README summary block uses."""
    c = context
    return [
        f"Adding a {c['hidden_dim']}-d activation vector at strength {c['alpha']} shifted world-Y velocity by {c['effect']} m/s",
        f"95% CI {c['ci']}, {c['n']} held-out paired resets, {c['retention']}% of forward speed retained",
        f"Separate audit cohort: {c['fresh_effect']} m/s {c['fresh_ci']} on {c['fresh_n']} resets",
        f"Original outcome {c['status']}: squared action {c['effort_change']}%, failures {c['baseline_failures']}/{c['n']} → {c['treated_failures']}/{c['n']}",
    ]


def failure_lines(context: dict) -> list[str]:
    """Local: negative results stated as plainly as the positive ones. Global: no claim beyond saved evidence."""
    c = context
    return [
        f"Full acceptance gate failed; reward per step {c['baseline_reward']} → {c['treated_reward']}",
        f"Label specificity unsupported: turning-derived vector {c['turning_effect']} vs lateral {c['fresh_effect']} m/s",
        f"Random-direction rank {c['random_p']} is fragile: {c['p2_exceed_pct']}% bootstrap exceedance, ITT rank {c['p2_itt_rank']}",
        f"Isotropic null is off-manifold: {c['pc50_rand_pct']}% vs {c['pc50_lat_pct']}% top-50 PC energy",
        f"HalfCheetah runs: {c['hc001_status']}, {c['hc002_status']}, {c['hc003_status']}, {c['hc004_status']}",
        "One frozen checkpoint; no formal replication, application or cross-seed generalization",
    ]


METHOD_STEPS = (
    "Roll out the frozen policy and record its first-layer (post-ReLU) activations",
    "Contrast high- vs low-world-Y windows; scale the difference to the activation RMS",
    "Add strength × vector to that layer during inference; weights never change",
    "Pick the strength on validation, lock it, test on held-out paired resets with controls",
)
CONTROLS = ("Controls: norm-matched random and shuffled-label directions, constant action bias, "
            "another extraction label, heading projections and an observation rotation.")
BUILT_ON = ("Builds on contrastive activation addition (Panickssery et al., 2024) and activation steering of an RL "
            "maze policy (Mini et al., 2023). Uses Baukit forward hooks, Stable-Baselines3, Gymnasium and MuJoCo. "
            "Sources and adaptations: docs/sources.md.")
QUESTION = ("Question: can adding one fixed vector to a frozen reward-trained policy's hidden activations steer "
            "where it walks, and at what cost to effort, reward and reliability?")
MOTIVATION = ("LLMs are increasingly trained with RL from verifiable rewards, and RL can teach behaviours no human "
              "demonstrated. Can we find and steer what reward-only RL agents represent? We start with the simplest "
              "case: a MuJoCo locomotion policy and activation steering.")


def _text_panel(axis, title: str, lines: list[str], color: str, *, size: float, width: int, bullet: str = "•", spacing: float = 1.35) -> None:
    """Local: wrapped bullet list on a hidden axis. Global: shared text styling for both images."""
    axis.axis("off")
    axis.text(0, 1, title, transform=axis.transAxes, ha="left", va="top", fontsize=size + 2, fontweight="bold", color=color)
    body = "\n".join(textwrap.fill(line, width, initial_indent=f"{bullet} " if bullet else "", subsequent_indent="   " if bullet else "") for line in lines)
    axis.annotate(body, xy=(0, 1), xycoords="axes fraction", xytext=(0, -2.1 * (size + 2)), textcoords="offset points",
                  ha="left", va="top", fontsize=size, linespacing=spacing, color="#1d2733")


def _compact(axis, size: float) -> None:
    """Local: shrink tick, label and title text. Global: keeps neighbouring poster panels from colliding."""
    axis.tick_params(labelsize=size - .6)
    axis.xaxis.label.set_size(size)
    axis.yaxis.label.set_size(size)
    axis.title.set_size(size + .8)


def _steps(axis, context: dict, size: float, width: int, *, network: bool = True) -> None:
    """Local: numbered method steps, optionally with the measured network shapes as text. Global: same steps in both images."""
    shapes = (f"Network: observation ({context['observation_dim']}) → Linear → ReLU ({context['hidden_dim']}) "
              f"+ strength × vector → remaining actor layers → action ({context['action_dim']})")
    lines = [f"{index}. {step}" for index, step in enumerate(METHOD_STEPS, 1)] + ([shapes] if network else []) + [CONTROLS]
    _text_panel(axis, "How it works", lines, BLUE, size=size, width=width, bullet="")


def _network(axis, context: dict, size: float) -> None:
    """Local: vertical block diagram of the steered actor. Global: the poster's architecture panel, with
    dimensions from saved evidence; it mirrors the README's network Mermaid diagram."""
    axis.axis("off")
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.text(0, 1, "Architecture", transform=axis.transAxes, ha="left", va="top", fontsize=size + 2, fontweight="bold", color=BLUE)
    box = {"boxstyle": "round,pad=0.32", "fc": "#eef4fa", "ec": BLUE}
    rows = [(.76, f"Observation ({context['observation_dim']})"), (.585, f"Linear → ReLU: h₁ ({context['hidden_dim']})"),
            (.41, "+"), (.235, "Remaining actor layers (frozen)"), (.06, f"Action ({context['action_dim']})")]
    for y, label in rows:
        axis.text(.31, y, label, ha="center", va="center", fontsize=size - .2, bbox={**box, "boxstyle": "circle,pad=0.2"} if label == "+" else box)
    for (top, _), (bottom, _) in zip(rows, rows[1:]):
        axis.annotate("", xy=(.31, bottom + .05), xytext=(.31, top - .05), arrowprops={"arrowstyle": "->", "color": GRAY})
    axis.text(.74, .41, f"strength × vector\n(α = {context['alpha']}, ‖v‖ = {context['norm']})", ha="center", va="center",
              fontsize=size - 1.1, bbox={"boxstyle": "round,pad=0.26", "fc": "#fbf1e6", "ec": ORANGE})
    axis.annotate("", xy=(.35, .41), xytext=(.53, .41), arrowprops={"arrowstyle": "->", "color": ORANGE})


def _draw_lateral_time(axis, cohort: dict, root: Path, warmup_seconds: float, legend_size: float) -> None:
    """Local: world-Y position over time for the plotted arms of one reset. Global: the README trajectories,
    redrawn against time so a small sideways drift stays visible next to large forward travel."""
    for row in trajectory_rows(cohort):
        arm = json.loads((root / "site" / row["episodesUrl"]).read_text(encoding="utf-8"))["episodes"][0]["treated"]
        axis.plot(arm["time"], arm["y"], label=row["label"], linewidth=1.4, color=_color(row), linestyle="--" if "orthogonal" in row["vector"] else "-")
        axis.plot(arm["time"][-1], arm["y"][-1], "x" if arm["failed"] else "o", color=_color(row), markersize=4)
    axis.axvline(warmup_seconds, color=GRAY, linestyle="--", linewidth=.8)
    axis.text(warmup_seconds, .97, " steering on", transform=axis.get_xaxis_transform(), fontsize=legend_size, color=GRAY, va="top")
    axis.axhline(0, color=GRAY, linewidth=.6)
    axis.set(xlabel="Simulation time (s)", ylabel="World-Y displacement (m)")
    axis.legend(fontsize=legend_size, frameon=False, loc="center left")
    axis.grid(alpha=.15)


def _overview(context: dict, evidence: dict, root: Path, path: Path) -> Path:
    """Local: 16:9 single-image summary for an X/Twitter post. Global: method, result, controls, failures."""
    figure = plt.figure(figsize=(12, 6.75), layout="constrained")
    header, middle, bottom = figure.subfigures(3, 1, height_ratios=[.27, 1.4, .87])
    head = header.add_subplot()
    head.axis("off")
    head.text(0, .95, "Steering a frozen reward-trained RL policy by adding a vector to its hidden activations",
              transform=head.transAxes, ha="left", va="top", fontsize=15.5, fontweight="bold", color="#13202d")
    head.text(0, .5, QUESTION, transform=head.transAxes, ha="left", va="center", fontsize=10.5, color="#13202d")
    head.text(0, .0, f"Ant-v5 SAC policy · no retraining, no behavioral cloning · world-Y ground-plane velocity, not body-relative sidestepping · {REPO}",
              transform=head.transAxes, ha="left", va="bottom", fontsize=8.6, color=GRAY)
    steps, time_panel, forest_panel = middle.subfigures(1, 3, width_ratios=[.95, 1.1, 1.15])
    _steps(steps.add_subplot(), context, 8.8, 44)
    lateral = time_panel.add_subplot()
    _draw_lateral_time(lateral, _cohort(evidence, "validation"), root, float(context["onset_seconds"]), 7)
    lateral.set_title(f"One reset, baseline vs steered (validation seed {context['validation_seed']})", fontsize=9)
    forest = forest_panel.add_subplot()
    draw_comparison(forest, _cohort(evidence, "confirmation")["conditions"], labelsize=7)
    forest_panel.suptitle("Held-out confirmation, 95% intervals", fontsize=9)  # Centered on the panel, not the narrow axis.
    forest.tick_params(axis="x", labelsize=7.5)
    forest.xaxis.label.set_size(8)
    good, bad = bottom.subfigures(1, 2)
    _text_panel(good.add_subplot(), "✓ Measured", headline_lines(context), GREEN, size=9, width=80)
    _text_panel(bad.add_subplot(), "✗ Did not hold", failure_lines(context), RED, size=9, width=80)
    return _save(figure, path)


def _poster(context: dict, evidence: dict, root: Path, path: Path) -> Path:
    """Local: four-column landscape poster at NeurIPS 2026 proportions. Global: whole paper on one page.

    Every panel is its own subfigure, so text panels are not squeezed by neighbouring tick labels.
    """
    figure = plt.figure(figsize=(14, 9), layout="constrained")
    # Place the poster banner in fixed figure coordinates rather than a constrained top subfigure so
    # Matplotlib's kiwisolver tie-breaking cannot shift the subtitle line across PYTHONHASHSEED values.
    figure.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.905))
    figure.text(.5, .982, "Causal activation steering in frozen RL locomotion policies",
                ha="center", va="top", fontsize=24, fontweight="bold", color="#13202d")
    figure.text(.5, .922, f"Libor “Burny” Burian · Hypercurious Lab · {REPO}",
                ha="center", va="bottom", fontsize=11, color=GRAY)
    columns = figure.subfigures(1, 4, width_ratios=[1, 1.15, 1.2, 1], wspace=.02)
    for column, color in zip(columns, ("#f3f7fb", "#f4f8f6", "#f8f5f2", "#faf3f2")):
        column.set_facecolor(color)

    motivation, method, network, sources = columns[0].subfigures(4, 1, height_ratios=[.45, .87, .56, .4], facecolor="none")
    _text_panel(motivation.add_subplot(), "Motivation", [MOTIVATION], "#13202d", size=9.2, width=40, bullet="")
    _steps(method.add_subplot(), context, 9.2, 40, network=False)
    _network(network.add_subplot(), context, 8)
    _text_panel(sources.add_subplot(), "Built on", [BUILT_ON], GRAY, size=8.2, width=44, bullet="")

    headline, time_panel, forest_panel = columns[1].subfigures(3, 1, height_ratios=[.5, 1, 1.05], facecolor="none")
    _text_panel(headline.add_subplot(), "Main result (Ant)", headline_lines(context), GREEN, size=8.6, width=50)
    lateral = time_panel.add_subplot()
    _draw_lateral_time(lateral, _cohort(evidence, "validation"), root, float(context["onset_seconds"]), 6.5)
    lateral.set_title(f"One reset, baseline vs steered (validation seed {context['validation_seed']})")
    _compact(lateral, 7.4)
    forest = forest_panel.add_subplot()
    draw_comparison(forest, _cohort(evidence, "confirmation")["conditions"], labelsize=6.8)
    _compact(forest, 7.4)
    forest.set_xlabel(SHORT_EFFECT_LABEL)
    forest_panel.suptitle("Held-out confirmation arms and failures", fontsize=8.2)
    forest.tick_params(axis="y", labelsize=6.6)

    ablation_panel, specificity_panel = columns[2].subfigures(2, 1, height_ratios=[1.45, 1], facecolor="none")
    ablations = ablation_panel.add_subplot()
    fresh = [row for row in _cohort(evidence, "fresh_audit")["conditions"] if row["kind"] in ("baseline", "primary", "other_label", "ablation", "perception")]
    draw_comparison(ablations, fresh, labelsize=6.2)
    _compact(ablations, 7.4)
    ablations.set_xlabel(SHORT_EFFECT_LABEL)
    ablation_panel.suptitle("Audit cohort: heading ablations, both signs", fontsize=8.2)
    ablations.tick_params(axis="y", labelsize=6)
    specificity = specificity_panel.subplots(1, 2)
    draw_specificity(specificity, evidence["audit"]["fresh"]["directions"], legend_size=4.6)
    specificity[0].get_legend().remove()  # The scatter legend names the same arms with the same colors.
    for axis in specificity:
        _compact(axis, 6.8)
    specificity_panel.suptitle("Audit cohort: primary vs random and shuffled controls", fontsize=8.2)

    failures, limits, reproduce = columns[3].subfigures(3, 1, height_ratios=[1.27, 1.33, .45], facecolor="none")
    _text_panel(failures.add_subplot(), "What did not hold", failure_lines(context), RED, size=8.6, width=44)
    _text_panel(limits.add_subplot(), "Limitations", evidence["metadata"]["limitations"], ORANGE, size=8.2, width=46)
    _text_panel(reproduce.add_subplot(), "Reproduce from saved evidence", [
        "uv sync --locked",
        "uv run --locked --no-sync python scripts/build_ant_publication.py",
        f"Explorer: {SITE.removeprefix('https://')}",
    ], BLUE, size=7.4, width=52)
    return _save(figure, path)


def build_summary_images(evidence: dict, output_root: Path, root: Path) -> list[Path]:
    """Build both README summary images from saved evidence; episode shards are read from output_root."""
    context = source_context(root, evidence, shard_root=output_root, include_example_table=False)
    context.update(halfcheetah_context(root))
    folder = output_root / "reports/ant-publication/summary"
    return [_overview(context, evidence, output_root, folder / "overview-x.png"), _poster(context, evidence, output_root, folder / "poster.png")]
