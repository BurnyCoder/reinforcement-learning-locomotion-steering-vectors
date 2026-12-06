# Independent NeurIPS-Style Adversarial Review & Scientific Audit (2026-12-05)

**Subject:** Ant sideways (`lateral` / world-Y velocity) steering vector result (`ant-classic-005` & `ant-005-independent-audit`) alongside full repository, paper, math, code, visual, UI, and Hugging Face verification.
**Author / Project Owner:** Libor “Burny” Burian (Hypercurious Lab, `burian.lib@gmail.com`)
**Audit Date:** 2026-12-05
**Independence Protocol:** Prior audit reports (`scientific-rigor-audit.md`, `documentation-audit.md`, `fact-check-2026-10-22.md`, `fact-check-2026-10-29/`) were treated as unverified claims, not authorities. Every number below is recomputed directly from raw `.npz` episodes, raw fitting activations, the pinned frozen checkpoint, and live unmodified Gymnasium `Ant-v5` / MuJoCo 3.1.5 replays via [`scripts/audit_independent_2026_12_05.py`](../../scripts/audit_independent_2026_12_05.py) and saved in [`audit-2026-12-05.json`](audit-2026-12-05.json).

---

## 1. Executive Summary & Overall Scientific Soundness Verdict

**Overall Assessment (NeurIPS Area-Chair Triage):**

### Tier A — Scientifically Sound & Independently Verified (No Invalidating Implementation/Data Error)

Adding the saved 256-dimensional `lateral` vector at `alpha = -0.1` after `actor.latent_pi[1]` in the frozen [`farama-minari/Ant-v5-SAC-medium`](https://huggingface.co/farama-minari/Ant-v5-SAC-medium/tree/de5978d34b0118341df2b0a30232c5d2bfcb148e) checkpoint causes a **genuine, reproducible, non-reward-hacked shift in world-Y ground-plane velocity**:

- **Original held-out confirmation (`n = 30` pairs):** **+0.402 m/s** (paired percentile 95% CI [0.308, 0.491]; forward speed retained **96.83%**; X-distance retained **97.50%**; intent-to-treat fixed-horizon Δv_y **+0.387 m/s** [0.270, 0.475]; matched-horizon `n = 29` **+0.392 m/s** [0.283, 0.464]; excluding prefix-only `n = 29` **+0.416 m/s** [0.314, 0.494]; both-arms-survive `n = 23` **+0.434 m/s** [0.358, 0.507]; 10% trimmed mean **+0.424 m/s**; leave-one-seed-out range **[0.388, 0.431] m/s**; Y-displacement **+17.408 m**). Validation check: all **88** validation conditions match saved effects within `0.0e+00` (`0` onset mismatches) and the selection rule independently reproduces locked `lateral -0.1` (`True`).
- **Separate audit cohort (`n = 20` resets, 251 arms, 5,020 episodes):** **+0.462 m/s** (BCa 95% CI [0.343, 0.587], 19/20 positive pairs, Wilcoxon `p = 3.815e-06`).
- **Zero reward hacking, zero behavioral cloning, zero weight mutation, zero split leakage, and exact live replay fidelity:** Live checkpoint SHA256 verified (`True`), parameter hash identical before/after (`3c6a121a5e9eeffd…`), `requires_grad = False`, Baukit hook vs. manual forward pass max error **0.0**, post-hook cleanup error **0.0**, 8 full live MuJoCo replays match saved arrays to **0.0** max error across observations/actions/rewards/velocities, unmodified `Ant-v5` reward matches `forward + survive + ctrl + contact` within **`8.88e-16`** across 10,000 live steps (all transitions of 10 full 1,000-step audit baseline seeds, including the 9,000 post-onset wrench-check states), all 10 fitting vectors are bitwise identical (`True`), `action_biases.npz` and neural gradients `(g_yaw, g_omega)` match to **0.0**, and all 5,020 audit episodes have **0** onset-hash mismatches and **0.0** arm-mean discrepancy.

### Tier B — Major Scientific Weaknesses, Confounds & Falsified Stronger Claims (Red-Team Findings)

While the *existence* of a causal world-Y path shift in this single frozen checkpoint is verified, **seven substantive methodological, statistical, and mechanistic findings** — several uncovered for the first time in this audit — sharply bound what can be claimed and rule out interpreting this result as specific semantic sideways steering or a validated locomotion controller:

1. **Formal acceptance failed (`confirmation_failed`) and physical safety degrades on fresh resets:** Original confirmation had `4/30 → 4/30` failures on partly different seeds (including shared pre-onset termination at step 34 on seed 520025 and 21.5% inversion on treated seed 520010); the separate audit cohort had `0/20 → 2/20` failures (failing the 5-percentage-point physical quality limit); squared-action effort rises **+17.84%** and post-onset reward drops from **6.239** to **5.864**.
2. **On-manifold vs. isotropic null confound & `P2` fragility (`P(rank > 0.05) = 48.66%`, ITT rank = `0.06`):** Fitting activations have participation ratio **12.63/256** (top-50 PCs explain **92.42%** of variance). `lateral` concentrates **92.97%** of its energy in the top-50 PCs (`turning`: **98.00%**; 19 shuffles: mean **90.55%**), whereas the 99 isotropic random directions in `P2` put only **19.31%** (range 10.8–27.7%) in the top-50 PCs. Even against this weakened off-manifold null, `lateral`'s `rank = 0.05` is a **coin flip** under reset resampling (10,000 joint-seed resamples: `P(rank > 0.05) = 48.66%`, 95% CI `[0.02, 0.10]`) and **exceeds `0.05` under intent-to-treat fixed-horizon velocity and Y-displacement** (`rank = 0.06` / `0.06`, vs. 3-way matched-horizon `0.04`). Nuanced quality-matched comparison: **0/45** low-failure (≤ 2 failures/arm) isotropic randoms beat `lateral`, whereas **3/5** low-failure on-manifold shuffled controls (`shuffled15, shuffled16, shuffled19`) plus `turning` (`1/0` failures) beat `lateral`.
3. **Closed-loop negative-feedback sign inversion vs. open-loop CAA ([Panickssery et al., 2024](https://arxiv.org/abs/2312.06681)):** Adding `+0.1 * lateral` *decreases* world-Y velocity (`-0.331 m/s`) while *subtracting* `-0.1 * lateral` *increases* it (`+0.462 m/s`) — opposite to open-loop CAA. Across 9,000 live audit baseline states, this frozen seed-0 SAC checkpoint runs with a **chiral diagonal crab gait**: circular mean torso yaw **+45.05°**, mean `v_x = 6.495 m/s`, mean `v_y = +0.145 m/s` (travel angle **+1.28°**). Because unmodified `Ant-v5` maximizes `+x` velocity with zero `y`-penalty, the actor implements a closed-loop PD heading stabilizer; layer-1 activations represent *sensory error*, so subtracting high-`v_y` activations mimics a `-Y` drift and elicits a `+Y` corrective turn.
4. **Observation-block decomposition `(g_quat, g_vel, g_cfrc, g_omega)` resolves the `turning` and `E1` paradoxes:** Decomposing `rotate_ant_observation` over all 5,345 fitting states gives `||E[g_quat]|| = 3.015`, `||E[g_vel]|| = 2.980`, and `||E[g_cfrc]|| = 0.072` (**2.47%** of `||E[g_yaw]|| = 2.927`). Crucially, `cos(g_quat, g_vel) = -0.524` (strongly anti-aligned). `lateral` aligns with their **sum** `g_quat + g_vel` (`cos = +0.913`), whereas `turning` aligns with their **difference** `g_quat - g_vel` (`cos_quat = +0.672`, `cos_vel = -0.637`) plus `g_omega` (`cos = +0.740`) — explaining why `turning` appeared orthogonal to `g_yaw` (`cos = +0.049`) while producing a stronger world-Y shift. On the 19 on-manifold shuffled controls, `corr(odd, cos g_omega) = -0.811` and 3-axis OLS on `(g_quat, g_vel, g_omega)` achieves **`R² = 0.747`, `LOO-R² = 0.599`** (vs. matched 3-axis **`R² = 0.094`, `LOO-R² = +0.007`** and original 2-axis `E1` `(g_yaw, g_omega)` **`LOO-R² = -0.012`** on the 99 off-manifold isotropic randoms).
5. **Jensen's-inequality shrinkage (`1.55×` on `delta_eq`, `2.08×` on `lateral_bias`) & `46.8%` post-ReLU negativity:** Averaging state-varying ReLU Jacobians shrinks `||E[g(x)]|| = 2.927` by **1.550×** vs. `E[||g(x)||] = 4.537` (mean cosine 0.650). Consequently, `perceived_heading -9.22°` applies a mean per-state `h1` shift of norm **0.815** (vs. `0.471` for `heading_parallel`) while keeping all ReLU outputs ≥ 0 (`0/20` failures, `+0.24%` effort), explaining the **2.29×** `M2` overshoot (`-0.908` vs. `-0.397 m/s`). Conversely, adding `-0.1 * lateral` after `ReLU` pushes **46.84%** of hidden entries strictly negative on the stride-9 post-onset fitting subsample (`46.83%` across all 53,409 post-onset fitting states; only 40/256 units are active > 50% of the time). Likewise, `lateral_bias` suffers **2.08×** gait-phase cancellation (`||E[Δa]|| = 0.1058` vs. `E[||Δa||] = 0.2202`).
6. **Exact live quantification of `clip(R f)` vs. `clip(R clip(f))` wrench clipping (`9,000` live MuJoCo states):** Exactly **1,400/9,000 (15.56%)** post-onset audit baseline states differ between the historical re-clipped comparator and true physical wrench rotation, with **14.93%** mean relative first-ReLU shift discrepancy (`max L2 = 4.680`, `max obs Linf = 1.827`) and **11.38%** mean relative action shift discrepancy (`max L2 = 1.472`), yet the *mean* shift direction cosine remains **0.9971** in `h1` and **0.9985** in action space.
7. **Unreported statistically significant on-manifold `+Y` `even` drift:** While `S2` (99 isotropic off-manifold randoms) yielded **+0.0336 m/s** (two-way 95% CI [-0.0310, 0.0997], includes 0), **all 19/19** on-manifold shuffled controls show a positive `even` drift: mean **+0.0923 m/s**, joint-seed 95% CI **[0.0276, 0.1611]**, and [Owen (2007)](https://doi.org/10.1214/07-AOAS122) two-way 95% CI **[0.0217, 0.1664]** (strictly above zero), despite the fresh-audit baseline (`0.1690 m/s`) matching the confirmation baseline (`0.1747 m/s` in `runs/ant-classic-005/results.json`).

![Independent mechanistic and statistical audit diagnostics](../ant-publication/figures/mechanistic-audit.png)

---

## 2. Independent Verification Tables

### 2.1 Live Frozen-Policy Replay & Reward Integrity (`Ant-v5`, MuJoCo 3.1.5)

| Phase | Condition | Seed | Length eq | Term eq | Onset eq | Max obs diff | Max act diff | Max rew diff | Max v_y diff |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| validation | `baseline` | 510000 | True | True | True | 0.0 | 0.0 | 0.0 | 0.0 |
| validation | `lateral__-0.1000` | 510000 | True | True | True | 0.0 | 0.0 | 0.0 | 0.0 |
| confirmation | `baseline` | 520000 | True | True | True | 0.0 | 0.0 | 0.0 | 0.0 |
| confirmation | `lateral__-0.1000` | 520000 | True | True | True | 0.0 | 0.0 | 0.0 | 0.0 |
| confirmation | `baseline` | 520010 | True | True | True | 0.0 | 0.0 | 0.0 | 0.0 |
| confirmation | `lateral__-0.1000` | 520010 | True | True | True | 0.0 | 0.0 | 0.0 | 0.0 |
| confirmation | `baseline` | 520025 | True | True | True | 0.0 | 0.0 | 0.0 | 0.0 |
| confirmation | `lateral__-0.1000` | 520025 | True | True | True | 0.0 | 0.0 | 0.0 | 0.0 |

Unmodified `Ant-v5` defaults verified: `forward_reward_weight = 1.0`, `ctrl_cost_weight = 0.5`, `contact_cost_weight = 0.0005`, `healthy_reward = 1.0`, `healthy_z_range = [0.2, 1.0]`, `contact_force_range = [-1.0, 1.0]`, `dt = 0.05`. Across all 10,000 live steps of 10 full 1,000-step episodes (`seeds 540000–540009`, including the 9,000 post-onset wrench states), the maximum deviation from `reward_forward + reward_survive + reward_ctrl + reward_contact` is `8.88e-16`.

### 2.2 Original Confirmation Arms: Recorded vs. Intent-to-Treat & X-Distance Retention (`n = 30`)

| Arm | Recorded Δv_y (m/s) | Orig 95% CI | ITT fixed-horizon Δv_y (95% BCa) | Speed retained | X-dist retained | Effort Δ | Failures |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| `lateral__-0.1000` | +0.402 | [0.308, 0.491] | +0.387 [0.270, 0.475] | 96.83% | 97.50% | +17.84% | 4/30 → 4/30 |
| `lateral_bias__+0.5000` | +0.134 | [0.076, 0.197] | +0.137 [0.071, 0.194] | 99.40% | 104.69% | +1.21% | 4/30 → 1/30 |
| `lateral_random0__-0.0500` | +0.155 | [0.095, 0.217] | +0.150 [0.079, 0.213] | 97.90% | 100.33% | -4.58% | 4/30 → 3/30 |
| `lateral_random1__-0.1000` | +0.253 | [0.195, 0.311] | +0.196 [0.112, 0.267] | 95.72% | 86.70% | +7.34% | 4/30 → 7/30 |
| `lateral_random2__-0.0500` | +0.155 | [0.089, 0.219] | +0.122 [0.057, 0.185] | 96.31% | 91.34% | -6.22% | 4/30 → 9/30 |
| `lateral_shuffled__-0.2000` | +0.890 | [0.771, 0.980] | +0.743 [0.575, 0.867] | 88.31% | 77.74% | +14.12% | 4/30 → 9/30 |

### 2.3 Per-Seed Confirmation Failure Audit (`lateral -0.1000` vs. `baseline`)

| Seed | Base len | Base end z (m) | Base v_y | Base | Steer len | Steer end z (m) | Steer inv | Steer v_y | Steer |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 520004 | 807 | 1.002 | +0.092 | fail | 1000 | 0.579 | 0.0% | +0.639 | ok |
| 520007 | 696 | 1.078 | +0.123 | fail | 1000 | 0.587 | 0.0% | +0.693 | ok |
| 520010 | 1000 | 0.535 | +0.357 | ok | 193 | 1.075 | 21.5% | +0.548 | fail |
| 520020 | 1000 | 0.607 | +0.429 | ok | 541 | 1.183 | 0.0% | +0.002 | fail |
| 520025 | 34 | 1.010 | +0.000 | fail | 34 | 1.010 | 0.0% | +0.000 | fail |
| 520026 | 1000 | 0.617 | +0.114 | ok | 891 | 1.027 | 0.0% | +0.508 | fail |
| 520027 | 197 | 1.004 | +0.030 | fail | 1000 | 0.455 | 0.0% | +0.853 | ok |

All 7 distinct early-ending confirmation episodes cross Ant's upper healthy-height threshold (`z > 1.0 m`), and treated seed `520010` spends 21.5% of its 93 post-onset transitions inverted before terminating at step 193. Seed `520025` terminates identically at step 34 in both arms (before warmup step 100), triggering the strict prefix-only veto (`confirmation_failed`).

### 2.4 Observation-Block Jacobian Decomposition (`n = 5,345` Fitting States, `δ = ±2°`)

| Block | `||E[g]||` | `E[||g(x)||]` | Jensen ratio | `E[cos(g(x), E[g])]` | `cos(lateral, g)` | `cos(turning, g)` | `cos(orth, g)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` (`g_yaw`) | 2.9273 | 4.5366 | 1.550 | 0.650 | +0.9142 | +0.0486 | -0.0000 |
| `quat` (`obs[1:5]`) | 3.0151 | 4.2758 | 1.418 | 0.709 | +0.3801 | +0.6720 | -0.1918 |
| `vel` (`obs[13:15]`) | 2.9800 | 4.6272 | 1.553 | 0.651 | +0.5111 | -0.6370 | +0.1908 |
| `cfrc` (`obs[27:105]`) | 0.0723 | 0.2199 | 3.042 | 0.324 | +0.1123 | +0.1975 | +0.1369 |
| `quat_vel` | 2.9242 | 4.5064 | 1.541 | 0.652 | +0.9126 | +0.0437 | -0.0033 |

Single-coordinate feature gradients: `g_vy` (`obs[14]`, `cos_lat = +0.5081`, `cos_turn = -0.6442`); `g_omega` (`obs[18]`, `cos_lat = +0.3063`, `cos_turn = +0.7403`); `g_z` (`obs[0]`, `cos_lat = +0.1962`); `g_vx` (`obs[13]`, `cos_lat = +0.0165`).

### 2.5 HalfCheetah 001–004 Independent Cross-Check

All 238 HalfCheetah evaluation conditions were cross-checked directly against `runs/hc-*/results.json`:

- `hc-classic-001`: `extraction_rejected_before_validation`, `517/576` windows.
- `hc-running-002`: `no_validation_candidate`, `564/576` windows, 120 validation conditions (0 primary / 8 control passes), `height +0.05` gives **+4.5048 cm** with **-12.85%** speed change and 0/10 failures.
- `hc-height-speed-003`: `no_validation_candidate`, 40 validation conditions (0 primary / 2 control passes), `speed +0.05` gives **-17.01%** speed change and 2/10 failures.
- `hc-height-speed-004`: `confirmation_failed`, 72 validation (6 primary passes), locked confirmation `speed (-0.02)` gives **-5.359 m/s** (-31.89%), 95% CI [-6.986, -3.999], 10/30 failures. Maximum forward-speed increase across all 238 HalfCheetah conditions: **+0.40%**.

---

## 3. Code & Mathematical Fidelity Review Against Primary Literature

1. **CAA Adaptation ([Panickssery et al., 2024](https://arxiv.org/abs/2312.06681)):** Standard CAA computes the mean activation difference across paired positive/negative prompts and adds `+alpha * v` to increase the target trait. Here, `analysis.py` computes episode-balanced quartile differences over observational stochastic rollouts, scales by episode-balanced centered timestep RMS (`E||h||² - ||E[h]||²` holds identically under equal episode weights), and injects post-ReLU at `actor.latent_pi[1]`. Two crucial domain divergences from LLM CAA occur: (i) closed-loop feedback reverses the sign of `alpha`, and (ii) post-ReLU addition pushes 46.8% of units negative, whereas transformer residual streams are unconstrained real vectors.
2. **RL Activation Steering Precedents ([Mini et al., 2023](https://arxiv.org/abs/2310.08043); [Turner et al., 2023](https://turntrout.com/top-right-steering-vector); [Poupart et al., 2026](https://arxiv.org/abs/2607.27574)):** Properly cited; paused PGS adapter (`pgs.py`) correctly uses detached unsquashed Gaussian samples `u` and SB3's `SquashedDiagGaussianDistribution.log_prob`, and remains explicitly paused/unrun.
3. **Simulator & Frame Mathematics ([Gymnasium Ant-v5 v1.0.0](https://github.com/Farama-Foundation/Gymnasium/blob/v1.0.0/gymnasium/envs/mujoco/ant_v5.py); [MuJoCo 3.1.5](https://mujoco.readthedocs.io/en/3.1.5/overview.html#floating-objects)):** Quaternion Hamilton product `q_yaw ⊗ q`, scalar-first ZYX yaw `atan2(2(wz+xy), 1-2(y²+z²))`, wrapped angle differences, `mjSTATE_INTEGRATION` onset hashing, and `qpos` vs. `xpos` velocity distinction are mathematically exact and verified against live MuJoCo states.
4. **Statistical Estimators ([Efron, 1987](https://doi.org/10.1080/01621459.1987.10478410); [Wilcoxon, 1945](https://doi.org/10.2307/3001968); [Phipson & Smyth, 2010](https://doi.org/10.2202/1544-6115.1585); [Holm, 1979](https://www.jstor.org/stable/4615733); [Owen, 2007](https://doi.org/10.1214/07-AOAS122); [Myllymäki et al., 2017](https://arxiv.org/abs/1307.0239); [Romano, 1990](https://doi.org/10.1080/01621459.1990.10474928); [Chung & Romano, 2013](https://arxiv.org/abs/1304.5939); [Glasserman & Yao, 1992](https://doi.org/10.1287/mnsc.38.6.884); [Cawley & Talbot, 2010](https://jmlr.csail.mit.edu/papers/volume11/cawley10a/cawley10a.pdf)):**
   - SciPy 1.14.1 `bootstrap` (BCa/percentile), 1-sample `permutation_test(..., permutation_type="samples")` (sign-flip), and `wilcoxon` are used correctly.
   - `two_way_bootstrap` in `specificity.py` implements Owen (2007)'s pigeonhole bootstrap (independently resampling rows and columns, slightly conservative on the interaction variance component) — citation added in `specificity.py` and `docs/sources.md`.
   - `P2`'s rank formula `(1 + #{null >= obs}) / (k + 1)` matches Phipson & Smyth (2010), but lacks exchangeability for a selected on-manifold contrast against isotropic off-manifold directions; Holm (1979) inherits that boundary.

---

## 4. NeurIPS Paper Checklist Audit

| Checklist Criterion | Status | Evidence & Audit Notes |
| --- | --- | --- |
| **1. Claims match empirical & theoretical evidence** | **Pass after remediation** | Original confirmation failure, failed specificity, clipped-wrench error, on-manifold null confound, `P2` fragility, sign inversion, and shuffled-19 even drift are explicitly reported. |
| **2. Limitations explicitly discussed** | **Pass** | Single seed-0 policy per env, single layer, single audit magnitude, failed formal gate, consumed application cohort, no real-robot/domain generalization, unresolved upstream/Baukit licenses. |
| **3. Theory / mathematical assumptions stated** | **Pass after remediation** | Exchangeability for ranks, sign-flip symmetry/weak-null, Owen (2007) two-way conservatism, Jensen norm shrinkage, and `clip(R clip(f))` vs. `clip(R f)` are explicit. |
| **4. Reproducibility & determinism** | **Pass** | Pinned `uv.lock`, pinned HF checkpoint & evidence revisions with SHA256 hashes, deterministic `--check` rebuilds, live 0.0-error replay verified across 8 episodes. |
| **5. Open access to data & code** | **Pass** | Public GitHub repo, GitHub Pages explorer, and pinned Hugging Face artifact repository; upstream weights referenced without unauthorized repackaging. |
| **6. Experimental settings, hyperparameters, splits** | **Pass with chronology caveat** | All splits, grids, seeds, and rules recorded in manifests; original Ant preregistration Git timestamp follows diagnostic/fitting start (explicitly disclosed); later audit consumed reserved application seeds `540000–540009` (disclosed & guarded in `seed_cohorts.json`). |
| **7. Error bars, CIs & statistical significance** | **Pass** | Whole-episode paired percentile/BCa 95% CIs, sign-flip/Wilcoxon/two-way CIs, arm correlations, and `P2` rank bootstrap fragility reported; MC floors labelled as estimates. |
| **8. Baselines, controls & ablations** | **Partial (Structural Limitation)** | Strong suite (action bias, 99 isotropic randoms, 19 shuffled redraws, `turning` other-label, 4 heading-projection ablations, observation rotation); **missing** activation-covariance Gaussian null draws and multi-seed policy checkpoints (explicitly listed as limitations). |
| **9. Graph integrity (no graph crimes)** | **Pass after remediation** | Fixed four concrete visual issues (`(0,0)` anchor in `strength-response.png`, legend overlap & missing `heading_orthogonal_renorm` in `specificity.png`, missing `+0.1` arms in `ablations.png`, final step window in `reward.png`) and added `mechanistic-audit.png`. |
| **10. External assets & licenses** | **Pass (Disclosed)** | Missing upstream checkpoint license and missing root Baukit LICENSE file are explicitly documented in `docs/sources.md` and `docs/huggingface-model-card.md`. |

---

## 5. Surface-by-Surface Fact-Check & Remediation Ledger

| Surface | Defects Found Independently | Action Taken |
| --- | --- | --- |
| [`docs/sources.md`](../../docs/sources.md) | L88 falsely stated `reports/build_paper.py` uses ReportLab's Symbol font for Greek letters (code substitutes ASCII names); missing citations for Owen (2007), Efron (1987), Wilcoxon (1945), Henderson et al. (2018), Lipton & Steinhardt (2018), Lones (2021). | Fixed L88 factual error and added all verified DOI/arXiv citations. |
| [`src/.../specificity.py`](../../src/rl_locomotion_steering_vectors/specificity.py) | `two_way_bootstrap` lacked citation to Owen (2007) pigeonhole bootstrap and its conservatism property. | Added verified citations in docstring/header comments. |
| [`reports/ant-classic-005/README.md`](../ant-classic-005/README.md) | Stale L16 claim that 2026-10-22 was the only regeneration of `report.md`/`report.pdf` (2026-10-29 added Interpretation erratum); L3 omitted fresh-audit `0/20 → 2/20` failures and application-cohort overlap. | Updated L3 and L16 accurately while preserving all historical provenance. |
| Stale GitHub repo URL (`rl-locomotion-steering-vectors`) | Found 7 pre-remediation occurrences across 3 historical files (all HTTP 301→200 redirecting to `reinforcement-learning-locomotion-steering-vectors`); post-remediation check finds 0 remaining occurrences. | Normalized links to canonical `reinforcement-learning-locomotion-steering-vectors` (preserving historical text & provenance notes). |
| Figures (`reports/ant-publication/figures/`) | `strength-response.png` interpolated across `alpha = 0` without `(0, 0)`; `specificity.png` legend overlapped vertical line and omitted `heading_orthogonal_renorm` and `heading_parallel`; `ablations.png` hid `+0.1000` failure-heavy arms; `reward.png` ended step line at 45 s. | Fixed all 4 figures in `publication/figures.py`, preserved all 7 existing figures, and added [`mechanistic-audit.png`](../ant-publication/figures/mechanistic-audit.png). |
| Interactive Explorer (`site/`) | Missing `oddEven` for `perceived_heading`; 124-row unhighlighted odd/even panel; lacked link to this review. | Added `perceived_heading` `oddEven` in `publication/evidence.py`, added vector highlight + filter in `site/app.js`, updated limitations & links in `site/index.html`. |
| Paper (`reports/paper.md`, `paper.pdf`), `README.md`, `docs/methodology.md`, `docs/huggingface-model-card.md`, `AGENTS.md`, `reports/experiments.md`, `reports/ant-classic-005-findings.md`, `reports/ant-classic-005-independent-audit.md` | Missing new independent findings (sign inversion, `(g_quat, g_vel, g_cfrc, g_omega)` decomposition, Jensen `1.55×` & 46.8% post-ReLU negativity, exact 9,000-state unclipped-wrench quantification, on-manifold vs. isotropic null confound, `P2` 48.7% bootstrap fragility / ITT rank `0.06`, and shuffled-19 positive even drift); paper header lacked `Hypercurious Lab`, `burian.lib@gmail.com`, and `2026-12-05` date. | Integrated all script-generated findings across templates and docs, updated paper header & AI statement, verified deterministic rebuilds and visual PDF/UI rendering. |
| External URLs (225 checked across 55 files) | 0 dead links: 221 public external URLs returned HTTP 200; 3 publisher DOIs (Efron 1987, Glasserman & Yao 1992, Phipson & Smyth 2010) returned bot-challenge 403/202 and were verified via CrossRef API; 1 link is the documented local preview address `http://127.0.0.1:8765`. Broken local links: 0. | Verified and documented; zero broken citations remain. |

---

## 6. Questions & Next Discriminating Experiments (For Future Work)

1. **On-manifold Gaussian covariance null:** Draw ≥ 99 norm-matched Gaussian directions from `N(0, Σ_h)` (fitting activation covariance) and test whether `lateral` or `turning` exceeds on-manifold random directions when controlling for both `|odd|` and failure count.
2. **Pre-ReLU vs. post-ReLU steering:** Inject the direction *before* `actor.latent_pi[1]` (`ReLU`) to test whether eliminating the 46.8% negative post-ReLU coordinates removes the `+17.8%` effort penalty and `2/20`–`4/30` failures.
3. **Decoupled observation-block interventions:** Run closed-loop rollouts rotating `quat` alone, `vel` alone, and exact unclipped `cfrc` alone (reading `data.cfrc_ext` before clipping) to separate proportional heading feedback from linear-velocity feedback and contact-wrench clipping.
4. **Multi-seed policy generalization ([Henderson et al., 2018](https://arxiv.org/abs/1709.06560)):** Train ≥ 5 independent online-RL Ant-v5 SAC policies (different training seeds, no behavioral cloning) and measure whether the closed-loop heading-stabilizer alignment and world-Y steering generalize beyond this single chiral seed-0 checkpoint.
