# Causal activation steering in frozen RL locomotion policies

**Featured result: Ant lateral steering on fresh episodes, alongside four earlier HalfCheetah experiments**

Author: Libor “Burny” Burian · Hypercurious Lab · burian.lib@gmail.com

Date: 2026-12-06

Evidence cutoff: **2026-09-08 (experiments 001–005)**. Later 2026-10-16 reanalyses (one with fresh seeds [E9]), a 2026-10-22 fact-check [E10], [2026-10-29 verification](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/fact-check-2026-10-29/report.md), the [documentation audit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/documentation-audit.md), and independent 2026-12-05/06 live-CPU audits [E11, E12] test code, math, statistics, citations, and claims without altering recorded numbers or gate decisions. Research snapshot, not peer-reviewed.

## Abstract

We investigate whether a constant hidden-activation intervention can alter locomotion in a frozen reinforcement-learning policy without behavioral cloning or weight updates. Earlier HalfCheetah attempts produced posture changes and slowdowns but did not establish a useful replicated controller. The featured Ant experiment extracts an episode-weighted difference of activation means from natural world-Y velocity variation and selects intervention strength on separate validation episodes. The locked strength -0.1 changes world-Y ground-plane velocity by +0.402 m/s, paired percentile-bootstrap 95% interval [0.308, 0.491], on 30 confirmation pairs (fixed-horizon ITT +0.387 m/s [0.270, 0.475]; X-distance retained 97.50%), retaining 96.83% of mean forward speed. Its status remains `confirmation_failed`: both arms have 4/30 failures and a shared pre-onset ending triggers a strict rejection rule. A later audit reproduces +0.462 m/s [0.343, 0.587] on 20 further resets, while failures increase from 0 to 2. Its sign-dependent response has comparison rank 0.05 against 99 isotropic directions; an independent 2026-12-05 audit verifies live replays and unmodified rewards to numerical precision, yet shows that this rank is fragile (48.66% bootstrap exceedance, ITT rank 0.06) and confounded by manifold geometry (92.97% vs. 19.31% top-50 PC energy), while 19/19 on-manifold shuffles exhibit positive even drift +0.092 m/s [0.022, 0.166]. Lateral-label specificity is not supported. Projection ablations and an observation intervention support a heading-related explanation driven by opposing quaternion and linear-velocity sensitivities (cosine -0.524), but contact-wrench clipping causes 14.93% hidden-shift and 11.38% action-shift discrepancies across 9,000 live states, preventing general physical-heading equivalence. We publish the positive effect, failed quality gates, complete controls, raw episodes, and a saved-data publication workflow. The evidence is specific to the evaluated checkpoint and simulator; cross-training-seed generalization remains untested. [E5, E9, E11, E12; generated values from the accompanying evidence bundle.]

## 1. Research question and scope

The objective is to find an interesting, useful causal change in RL locomotion, not to require a particular speed effect or an internal concept with a predetermined name. Contrastive activation addition (CAA) offers an existing construction based on differences of hidden means [R1]; Baukit supplies reusable PyTorch intervention hooks [R2]. We adapt those components to continuous control and physical measurements. We do not claim novelty of activation steering, a complete literature comparison, or that the original language-model findings validate locomotion control.

| Policy used | Verified actor and interface | Upstream training record |
| --- | --- | --- |
| HalfCheetah-v5 TQC medium | Two 256-unit ReLU hidden layers; 17 observations, 6 actions | Saved seed 0; 5,920,000 recorded environment timesteps |
| Ant-v5 SAC medium | Two 256-unit ReLU hidden layers; 105 observations, 8 actions | Saved seed 0; 8,770,000 recorded environment timesteps |

Both checkpoints are public Farama-Minari releases [R3, R4]. Training seed and step counts were read from their ZIP metadata without executing serialized objects. Saved optimizer settings include learning rate 0.0003, discount 0.99, batch size 256, and replay capacity 1,000,000; these are provenance, not hyperparameters tuned here. Curriculum, full learning curves, and upstream training history were not independently reproduced. There was **no local policy training, fine-tuning, action-demonstration fitting, or behavioral cloning**. Each environment is represented by one evaluated checkpoint; many evaluation resets do not establish generalization across separately trained policies.

<!-- pagebreak -->

## 2. Methods: data and interventions

### 2.1 Frozen inference and behavioral measurements

The actor maps observations to bounded continuous motor actions through frozen Stable-Baselines3 SAC/TQC inference [R8]. We intervene at `actor.latent_pi[1]`, the first ReLU of the verified architecture, leaving all learned parameters fixed. The rule is `h_new = h + alpha * d_scaled`, applied after a common 100-step unsteered prefix. A later nonlinear layer makes state-dependent action effects possible. Every episode runs for at most 1,000 steps; the simulator control timestep is 0.05 seconds. Model revision, file hash, parameter hash, software versions, environment interface and selected layer are recorded per run.

Measured targets are forward velocity (m/s), lateral velocity on the ground (m/s), mean torso height (m), yaw rate (rad/s), and an effort proxy: mean squared normalized actions. Lateral is the world's ground-plane y velocity; it does not establish body-frame sidestepping or jumping. Forward-speed retention is a ratio of episode-averaged speeds, not retained distance traveled or full-horizon completion. The effort proxy is not motor energy, work, or battery consumption. Turning uses quaternion-derived orientation with wrapped angle differences; no quaternion coordinate is treated as an angle. Original reward, action saturation, inversion, inappropriate ground contact and episode failure are recorded alongside target effects [R5, R6].

### 2.2 Contrastive extraction

Each new fitting study starts with 16 stochastic diagnostic episodes and 64 stochastic fitting episodes. Full, non-overlapping 100-step windows after startup provide local variation even when whole-episode behavior is nearly constant. Nonfinite windows and windows exceeding 5% inversion or forbidden head/torso-ground contact are excluded from fitting with recorded counts. Short tails do not supply incomplete windows. Failed evaluation episodes are never removed to improve results.

Upper and lower behavior quartiles define the contrast groups. Each group must have at least eight independent contributing episodes. Window contributions are averaged within episode before averaging episodes, so long or frequent contributions do not become extra independent observations. The raw direction is `d_raw = mean(h_high) - mean(h_low)`. Effort contrasts are formed within up to five forward-speed bins, with equal bin weighting; residual confounding remains possible. Quartile gaps and vector norms must exceed small numerical tolerances before normalization.

The direction's norm is scaled using `S = sqrt(E_fit[||h - mean(h)||_2^2])` and `d_scaled = S * d_raw / ||d_raw||_2`. This is the centered vector-norm RMS, with no division by hidden dimension. The expectation uses eligible timesteps, including within-window variation, with equal episode weighting. Alpha is relative to this source activation scale, not a physical-unit command. Split-half cosine and fitting sensitivity diagnose extraction stability; they do not prove causal effectiveness.

Experiment 001 used health-only eligibility. Following fitting-only sensitivity analysis, 002 added a forward-speed floor: retain finite healthy fitting windows strictly above half their median forward speed. This 0.5 fraction is a project pilot heuristic. It excluded no additional windows in the fresh 002 or 005 samples, so their results cannot be attributed empirically to the floor removing observations in those samples. Experiments 003 and 004 reuse the exact 002 height family and fitting evidence without refitting; only the evaluated target and fresh evaluation partitions change.

### 2.3 Controls and treatment identity

Each fitted primary family in these studies has three random directions and a shuffled-label direction, all matched in norm and given the same validation strength grid. The general extraction procedure can skip a shuffled contrast that fails eligibility checks; no missing control is silently counted as evaluated. When a primary candidate qualifies, a constant action-bias comparator is fitted using every tenth post-startup source observation. It averages steered-minus-baseline deterministic actions at the selected hidden strength and divides by the largest absolute comparator-grid strength. Multiplication by that positive magnitude reproduces the fitted mean displacement before runtime clipping. This is a fixed action offset, not a learned imitation policy. Exact vectors, control provenance, action biases and source mappings remain saved. In retargeted runs, an alias such as `speed` can denote a height-derived array; the original extraction label remains explicit. The [bias construction](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/src/rl_locomotion_steering_vectors/experiment.py#L72) records its normalization.

<!-- pagebreak -->

## 3. Evaluation, acceptance and adaptive chronology

Evaluation uses deterministic actions and paired reset seeds. Each pair reaching intervention must have matching complete simulator-state hashes at onset. Per-episode summaries average available post-onset steps; all planned pairs remain in the estimator. Prefix-only episodes receive zero behavioral summaries but still count as failures. Effects are equal-weight means of paired episode differences, not pooled timestep averages or fixed-horizon travel. Confidence intervals use 2,000 percentile-bootstrap resamples of paired episodes; seeds are 710 for validation and 720 for confirmation. Intervals are nominal, with no correction for the many exploratory conditions. The [summary implementation](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/src/rl_locomotion_steering_vectors/analysis.py#L194) defines these conventions.

The [implemented target gates](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/src/rl_locomotion_steering_vectors/analysis.py) define the following thresholds on episode means; library defaults do not supply them. A passing mean effect need not persist across windows or every transition. The [analytic transient-effect regression case](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/tests/test_analysis.py) demonstrates this limitation without simulation.

| Target | Practical change threshold | Movement preservation |
| --- | --- | --- |
| Forward speed | At least 5% absolute change | At least 50% baseline forward speed |
| Effort proxy | At least 10% reduction | Forward speed within 5% of baseline |
| Torso height | At least 0.03 m absolute change | Forward speed within 10% of baseline |
| Lateral velocity | At least 0.2 m/s absolute change | At least 80% baseline forward speed |
| Yaw rate | At least 0.1 rad/s absolute change | At least 80% baseline planar speed |

All targets also require an interval excluding zero and quality acceptance. The quality-increase rule permits at most five percentage points additional failure, inversion, or forbidden contact. After the 002 measurement review, an individual episode is physically failed when its post-onset inversion or forbidden-contact fraction exceeds 5%, combined with explicit termination/runtime failure. Episode-averaged time fractions remain separately reported. A further implementation criterion requires zero **prefix-only** episodes in both arms: an episode with no post-onset steps disqualifies the full condition. Such pairs remain in the denominator with the project's zero-value summary convention. This is not a general missing-data method. It determines Ant 005's formal outcome and must be distinguished from intervention-induced failure.

Primary candidates are selected on ten validation seeds using the largest absolute eligible effect, preferring a smaller absolute strength only if within 5% of that best effect. Controls retain their strongest informative comparison even if they fail validation. The exact primary and control choices are saved before thirty fresh confirmation episodes. A separate thirty-episode replication is attempted only after successful primary confirmation. A later fixed-target application uses another fresh set and its own locked specification. None of these studies reached replication or application.

| Run | Fitting provenance | Validation seeds | Confirmation / replication seeds |
| --- | --- | --- | --- |
| 001 | Fresh 1000–1063 | 10000–10009, unused | 20000–20029 / 30000–30029, unused |
| 002 | Fresh 101000–101063 | 110000–110009 | 120000–120029 / 130000–130029, unused |
| 003 | Reuse 002 unchanged | 210000–210009 | 220000–220029 / 230000–230029, unused |
| 004 | Reuse 002 unchanged | 310000–310009 | 320000–320029 used / 330000–330029 unused |
| 005 | Fresh 501000–501063 | 510000–510009 | 520000–520029 used / 530000–530029 unused |

This is an adaptive research sequence. Each subsequent hypothesis may use earlier fitting/validation findings, with fresh outcome partitions for its test. The original signed grid is ±0.05, ±0.1, ±0.2, ±0.5. Run 004 replaces it with ±0.01, ±0.02, ±0.025, ±0.03, ±0.035, ±0.04. The 002 quality measurement was revised during validation, before selection or held-out inspection, and old estimates remain archived. Later reports do not choose different strengths, drop failed episodes, or rewrite those historical decisions.

<!-- pagebreak -->

## 4. HalfCheetah: negative results and informative controls

The first attempt stopped with `extraction_rejected_before_validation`. Its fitting-only inspection found sensitivity to recovery windows and unwrapped posture history; no validation or confirmation effect was measured. A later speed-floor proposal was informed by those observations, so it is an adaptive design choice rather than independent confirmation of the original hypothesis [E1].

Run 002 retained 564/576 fitting windows, with 0 additional windows removed by its speed floor. Its 120 validation settings produced 0 primary gate passes and 8 control passes; the outcome is `no_validation_candidate`. The height contrast also correlates with speed in fitting data, so its extraction label does not establish a speed-independent internal concept. Episode-level physical-failure classification was revised during exploratory validation; both the earlier pooled-quality estimates and the final analysis remain saved [E2].

Run 003 reused the exact 002 height family as a proposed speed intervention. Its 40 fresh validation comparisons yielded 0 primary passes and 2 control passes, with `no_validation_candidate`. Run 004 then tested a finer grid: 6 primary strengths passed among 72 total validation comparisons. The frozen primary choice was strength -0.02. This reuse is a new evaluation of an already extracted direction, not another independent fitting study [E3, E4].

On 30 confirmation pairs, the locked primary changes forward speed by **-5.359 m/s**, paired percentile 95% interval **[-6.986, -3.999]**. Failures change from 0 to 10. The outcome remains **`confirmation_failed`**; alternative validation strengths were not substituted after observing confirmation. Every selected primary/control arm is shown below [E4].

| Locked condition | Speed change | 95% interval (m/s) | Failures | Pilot gate |
| --- | ---: | --- | ---: | --- |
| speed (-0.02) | -31.89% | [-6.986, -3.999] | 10/30 | fail |
| speed_bias (-0.025) | -0.67% | [-0.162, -0.064] | 0/30 | fail |
| speed_random0 (+0.04) | -4.84% | [-0.877, -0.767] | 0/30 | fail |
| speed_random1 (-0.035) | -5.09% | [-0.969, -0.763] | 0/30 | pass |
| speed_random2 (-0.035) | -3.29% | [-0.977, -0.319] | 1/30 | fail |
| speed_shuffled (-0.035) | -13.92% | [-3.198, -1.862] | 1/30 | pass |

The shuffled and random controls demonstrate that passing a pilot gate is not unique to the extracted primary. A pass can permit failures under the registered difference threshold. Across 238 HalfCheetah evaluation settings, the maximum forward-speed increase was +0.40%. Predominantly sign-independent slowdowns do not establish bidirectional speed control, near-optimality or a unique degradation mechanism. No primary completed successful confirmation and replication; no application is established. [Full original conditions and extraction](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/fact-check-2026-10-29/verification.json) · [all-experiment register](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/experiments.md).

<!-- pagebreak -->

## 5. Ant: a directional world-Y effect

The frozen SAC checkpoint receives 105 observation coordinates and emits 8 continuous actions. We add the saved 256-dimensional contrast at the first ReLU. Diagnostics and fitting use 16 and 64 episodes respectively. Complete 100-step windows after the 100-step warmup supply natural variation; 531/531 are eligible. The lateral contrast's split-half cosine is 0.966. Its norm is 5.15135 after RMS scaling. These extraction statistics do not establish useful control [E5].

The difference-of-means construction adapts CAA [R1] with episode balancing, physical filters and pilot gates. Frozen RL activation interventions precede this work: [Mini et al.'s maze-policy study](https://arxiv.org/abs/2310.08043) identifies and modifies goal-related activations, and the [top-right vector report](https://turntrout.com/top-right-steering-vector) applies a directional activation addition. The present experiment concerns continuous actions and ground-plane velocity; it is not the first example of RL policy steering.

![Ant evidence flow: frozen policy, fitting contrast, locked selection and paired evaluation.](ant-publication/figures/architecture.png)

The original run evaluates 88 validation conditions and locks lateral strength -0.1 before 6 confirmation comparisons. Each control uses its own validation-selected strength. Turning is another extraction label, not a label-free control. Random and shuffled vectors must be interpreted alongside their alignment, norm and physical cost [E5, E7, E9].

![Validation world-Y response across evaluated strengths.](ant-publication/figures/strength-response.png)

## 6. Ant confirmation and later audit

### 6.1 Original confirmation

Across 30 paired resets, mean world-Y velocity changes from 0.175 to 0.577 m/s: **+0.402 m/s [0.308, 0.491]**, the original paired percentile-bootstrap 95% interval. Mean forward speed changes from 6.262 to 6.063 m/s, retaining 96.83%. The coordinate is world-Y in the ground plane; this does not establish body-relative sidestepping [E5].

| Condition (strength) | Δ world-Y m/s | 95% interval | Forward speed retained | Squared-action change | Failures baseline → treated | Full gate |
| --- | --- | --- | --- | --- | --- | --- |
| lateral (-0.1) | +0.402 | [0.308, 0.491] | 96.83% | +17.84% | 4/30 → 4/30 | fail |
| lateral_bias (+0.5) | +0.134 | [0.076, 0.197] | 99.40% | +1.21% | 4/30 → 1/30 | fail |
| lateral_random0 (-0.05) | +0.155 | [0.095, 0.217] | 97.90% | -4.58% | 4/30 → 3/30 | fail |
| lateral_random1 (-0.1) | +0.253 | [0.195, 0.311] | 95.72% | +7.34% | 4/30 → 7/30 | fail |
| lateral_random2 (-0.05) | +0.155 | [0.089, 0.219] | 96.31% | -6.22% | 4/30 → 9/30 | fail |
| lateral_shuffled (-0.2) | +0.890 | [0.771, 0.980] | 88.31% | +14.12% | 4/30 → 9/30 | fail |

Every pair remains in the primary denominator. Available post-onset steps are averaged within each episode; a pre-onset ending receives zero summary outcomes and counts as a failure. The original full status is **`confirmation_failed`**, because a shared pre-intervention ending violates the additional strict prefix criterion. Baseline and treatment each have 4/30 failures on partly different seeds. Squared action increases +17.84%, and mean post-onset reward falls from 6.239 to 5.864 per step. Neither equal failure counts nor retained speed establishes preserved gait or per-episode safety [E5, E8].

![Original confirmation effect intervals and failures.](ant-publication/figures/confirmation.png)

### 6.2 Separate audit cohort

The later preregistered audit contains 5020 episodes across 251 arms on 20 resets. Its locked-primary effect is **+0.462 m/s [0.343, 0.587]** (BCa 95% interval [R10]), with 19 positive pairs. Failures increase from 0/20 to 2/20, independently of the original equal-count result. These audit resets include a formerly reserved application cohort and are not the formal replication split [E9].

| Test | Saved statistic | Interpretation |
| --- | --- | --- |
| P1: locked arm | +0.462 [0.343, 0.587] m/s | effect reproduced; physical gate fails |
| P2: isotropic comparison | comparison rank = 0.05 | descriptive ensemble ranking |
| S1: label specificity | shuffle rank = 0.40 | not supported; turning is stronger |
| S2: generic drift | +0.034 [-0.032, 0.104] m/s | interval includes zero |
| M1: component ablation | orthogonal norm-matched comparison rank = 0.21 | original falsification criterion not met |
| M2: observation transform | +0.903 [0.816, 0.998] m/s at negative rotation | specified transform produces a shift; not exact physical-heading equivalence |

The rank comparison uses 99 isotropic directions at matched norm and gives 0.05. The stronger turning-label vector and shuffled redraws do not support lateral-label specificity. P1's Monte Carlo estimate is 0.00019998, at the procedure's floor; it is not an upper confidence bound on the exact p-value. Exact sign-flip calibration requires symmetry under sign changes, not merely zero mean. Original decisions are retained [E9].

An independent 2026-12-05 audit [E11] verifies live checkpoint hashes, Baukit hook equivalence, 8 deterministic MuJoCo replays, and the unmodified `Ant-v5` reward formula across all 10,000 live transitions of 10 full episodes to numerical precision, and confirms fixed-horizon confirmation ITT (**+0.387 m/s [0.270, 0.475]**, **97.50%** X-distance retention). It also establishes two sharp statistical limits on the fresh cohort: (1) fitting activations concentrate in a low-dimensional manifold (participation ratio **12.63**/256, top-50 PCs = **92.42%** variance), so on-manifold vectors (`lateral` 92.97%, `turning` 98.00%, shuffles 90.55%) are not geometrically comparable to the 99 isotropic randoms (19.31% top-50 PC energy), and `P2` exhibits **48.66%** bootstrap exceedance above 0.05 (95% CI [0.02, 0.10]; ITT rank 0.06, matched-horizon 0.04; low-failure <= 2/arm rank beats: 0/45 randoms vs. 3/5 shuffles); and (2) all **19/19** on-manifold shuffles display positive sign-independent `even` drift (**+0.092 m/s**, Owen two-way 95% CI **[0.022, 0.166]** [R9]), aligning with the seed-0 baseline's chiral gait (circular mean torso yaw +45.05°, travel angle +1.28°).

These ranks describe comparisons with the specified control ensembles. Treating them as calibrated p-values requires exchangeability under an explicit null; norm matching alone does not make a label-derived, selected primary exchangeable with random directions. See [statistical assumptions](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/docs/methodology.md#statistical-assumptions-and-rank-interpretation).

![Ablation and observation-comparator effects, separate audit cohort.](ant-publication/figures/ablations.png)

## 7. Visual and mechanistic evidence

Existing paired movies replay predetermined validation seed 510000. They illustrate saved evidence and do not add evaluation units. Fixed-camera trails and rings are annotations. The [video reproduction record](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/docs/ant-videos.md) retains replay verification and upstream movie links.

![Paired ground trajectories from saved episodes; both axes are metres with equal scale.](ant-publication/figures/trajectories.png)

![Observed evaluation reward with available-episode counts; no training curve is inferred.](ant-publication/figures/reward.png)

Projection ablations and a specified observation transformation support a heading-related account. The observation comparator at negative 9.22 degrees produces +0.903 m/s [0.816, 0.998] without an activation addition. It rotates quaternion and world linear-velocity coordinates, plus world-oriented contact wrenches that Ant already clipped. For those channels the operation is `clip(R clip(f))`, generally different from physical rotation's `clip(R f)`. The physical-frame test covers an unsaturated regime, and the saturated-wrench counterexample in `tests/test_ant_publication.py` documents that boundary. Exact physical-heading equivalence and unique semantic mediation are unestablished.

| Saved cohort | States with clipped planar wrench component | Post-onset states | Pooled fraction |
| --- | --- | --- | --- |
| fitting | 8444 | 53409 | 15.81% |
| audit baseline | 2801 | 18000 | 15.56% |

These are descriptive counts from saved observations. In live MuJoCo rollouts across 9,000 post-onset audit baseline states at `-9.22°` [E11], comparing exact `clip(R f)` against `clip(R clip(f))` shows discrepancies on **1,400 (15.56%)** states, yielding **14.93%** relative mean `h1` shift error and **11.38%** action-shift error (mean direction cosine 0.9971 / 0.9985). Decomposing `g_yaw` by observation block reveals opposing quaternion and linear-velocity sensitivities (cosine **-0.524**; `g_cfrc` is **2.47%** of `||E[g_yaw]||`): `lateral` aligns with `g_quat + g_vel` (`+0.380`, `+0.511`), while `turning` aligns with `g_quat - g_vel` (`+0.672`, `-0.637`) plus `g_omega` (`+0.740`), giving 3-axis `(g_quat, g_vel, g_omega)` OLS LOO-R² **0.599** (in-sample **0.747**) on on-manifold shuffles vs. matched 3-axis LOO-R² **+0.007** (and original 2-axis E1 `(g_yaw, g_omega)` LOO-R² **-0.012**) on isotropic randoms. State-wise averaging into a constant offset incurs **1.55×** Jensen shrinkage (`lateral_bias` incurs **2.08×** phase cancellation in action space), and `-0.1 * lateral` pushes **46.84%** of post-ReLU entries negative, operating through closed-loop sign-inverted heading feedback. Earlier overly categorical “perceived-heading direction” wording is superseded by this bounded interpretation.

![Mechanistic and statistical diagnostics from the 2026-12-05 independent audit.](ant-publication/figures/mechanistic-audit.png)

## 8. Discussion, limitations and conclusion

Three distinctions remain essential: extraction association differs from intervention effect; intervention effect differs from practical usefulness; and a control's positive response limits specificity rather than disappearing from the record. The Ant effect is a world-frame path change under a fixed checkpoint. Its failed gate remains a negative result, alongside the earlier HalfCheetah failures.

The historical audits examine alternative estimands, shared-baseline uncertainty, pairing correlations, sign-dependent versus sign-independent responses, and heading/path kinematics. Their complete numerical evidence remains linked in [E6–E9]. The evaluated alternative estimands retain a positive Ant effect; this is not a guarantee across all possible estimands. A travel angle calculated from displacement supplies no independent mechanism evidence. No finding here establishes a body-relative sideways concept, rigid gait preservation, or superiority across independently trained policies.

The result is confined to the tested checkpoint, simulator, layer, horizons, resets and strengths. The fresh audit checks a single magnitude. Cross-training-seed robustness [R11], domain shift, real robots, sustained target-following, formal replication and practical application remain untested. Separating exploratory mechanistic hypotheses from confirmed claims [R12] and noting that the original locally dated protocol cannot be retroactively made preregistered before diagnostics remain central methodological limits. Upstream training curves and complete training history were not reproduced, and action effort is not physical energy.

**Conclusion.** The original held-out effect is +0.402 m/s with 96.83% mean forward-speed retention and `confirmation_failed`. The later audit reproduces a target effect but increases observed failures. Its interventions support heading involvement while leaving exact physical-state equivalence and unique mediation unresolved. This is a documented causal effect with explicit limits, not a validated general locomotion controller.

## 9. Reproducibility and artifact provenance

The implementation uses native Windows/Python 3.12, Torch 2.5.1 CPU, Torchvision 0.20.1 CPU, Stable-Baselines3 2.4.1, sb3-contrib 2.4.0, Gymnasium 1.0.0 and MuJoCo 3.1.5. Baukit is pinned to commit `9d51abd51ebf29769aecc38c4cbef459b731a36e`; its generic hook API avoids language-model token assumptions. Four isolated rollout workers and one Torch thread per worker were used in later studies. The source repository's `uv.lock`, `.env` configuration, timestamped logs and complete manifests are the execution record [R7].

HalfCheetah checkpoint revision: `b4ce04da6f246f06ae4c4258b8ab39624e6600b4`; Ant: `de5978d34b0118341df2b0a30232c5d2bfcb148e`. Archive and parameter hashes remain in each manifest. Run 001's recorded `6fb6381` is retrospective: its commit occurred during the run, so it is not an independently established invocation-time source pin. Run 002 lacks that field. Runs 003/004 record `6600176`/`2377452`, and Ant 005 records `8ad6ce3`; in all three the field was written into the manifest after creation. Ant 005 diagnosis/fitting used `8ad6ce3`; its [phase audit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/d0cd2c07e3641531c39037223eb98e309f44c4dc/reports/ant-classic-005/phase-provenance-audit.json) records validation/confirmation invocation `1b835f98446b86aa30c8ba3e50a6826b12ef4068` and source hashes. The [documentation audit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/documentation-audit.md) gives exact chronology and provenance limits.

During 002, an inference-only loader override reduced an unused replay-buffer allocation from 308,000,000 to 1,540 bytes per loaded HalfCheetah model. The [memory audit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/d0cd2c07e3641531c39037223eb98e309f44c4dc/reports/hc-running-002/inference-memory-audit.json) records matching policy hashes and arrays in three checked episodes before cached runtime identities were migrated. This was not a training-resumption equivalence test. Raw scientific outcomes were unchanged. NPZ arrays are loaded with `allow_pickle=False`; full trajectories, source vectors, old analyses and immutable selections remain available for audit.

Historical simulation commands use `uv run locomotion-steering run`, `retarget`, `replay` and `report`, with the corresponding source revision, saved configuration and seed splits. The application command supports replicated speed or lateral candidates but has not been exercised as a successful research application. Regenerate the current Ant tables, figures, reports, PDFs and explorer with `uv run --locked --no-sync python scripts/build_ant_publication.py`; add `--check` to detect stale outputs. The separate `reports/build_paper.py` renderer converts an already-generated Markdown report to PDF. Publication reads saved evidence without selecting treatments or launching research runs. The [completion ledger](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-publication-completion.md) records visual inspection and verification with their actual scope.

<!-- pagebreak -->

## References and detailed experiment records

[R1] Panickssery et al. **Steering Llama 2 via Contrastive Activation Addition** (2024 revision). [Primary paper](https://arxiv.org/abs/2312.06681). Source of the additive contrast construction in language models; locomotion methods here are adaptations.

[R2] Bau. **Baukit Trace implementation**, pinned source. [nethook.py](https://github.com/davidbau/baukit/blob/9d51abd51ebf29769aecc38c4cbef459b731a36e/baukit/nethook.py). Reused arbitrary-PyTorch activation capture/edit and cleanup mechanics.

[R3] Farama-Minari. **HalfCheetah-v5 TQC medium checkpoint**. [Pinned model files](https://huggingface.co/farama-minari/HalfCheetah-v5-TQC-medium/tree/b4ce04da6f246f06ae4c4258b8ab39624e6600b4). Architecture and training metadata were additionally verified in the downloaded archive.

[R4] Farama-Minari. **Ant-v5 SAC medium checkpoint**. [Pinned model files](https://huggingface.co/farama-minari/Ant-v5-SAC-medium/tree/de5978d34b0118341df2b0a30232c5d2bfcb148e). The evaluated checkpoint records seed 0; no new policy training occurred in this study.

[R5] Farama Foundation. **HalfCheetah environment**, [official documentation](https://gymnasium.farama.org/environments/mujoco/half_cheetah/) and [Gymnasium 1.0.0 source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.0.0/gymnasium/envs/mujoco/half_cheetah_v5.py). Physical interfaces and episode semantics; not the source of our usefulness thresholds.

[R6] Farama Foundation. **Ant environment**, [official documentation](https://gymnasium.farama.org/environments/mujoco/ant/) and [Gymnasium 1.0.0 source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.0.0/gymnasium/envs/mujoco/ant_v5.py). Orientation, reward, health and termination context.

[R7] **RL locomotion steering vectors: implementation and experiment records**. [Source repository](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors). [Detailed methods](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/docs/methodology.md), [source/reuse audit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/docs/sources.md), and [cumulative experiment register](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/experiments.md). This is the project evidence, not independent validation.

[R8] Stable-Baselines3. [SAC inference documentation](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/sac.html), [TQC implementation documentation](https://sb3-contrib.readthedocs.io/en/v2.4.0/modules/tqc.html), and [checkpoint loading source](https://stable-baselines3.readthedocs.io/en/v2.4.1/_modules/stable_baselines3/common/base_class.html#BaseAlgorithm.load). Used for authentic frozen actor inference and the audited inference-buffer override.

[R9] Owen, A. B. **The pigeonhole bootstrap** (2007). Annals of Applied Statistics, 1(2), 386–411. [DOI 10.1214/07-AOAS122](https://doi.org/10.1214/07-AOAS122). Primary reference for independent two-way (seed x direction) resampling of shared-baseline matrices; conservative when interaction variance is nonzero.

[R10] Efron, B. **Better bootstrap confidence intervals** (1987). Journal of the American Statistical Association, 82(397), 171–185. [DOI 10.1080/01621459.1987.10478410](https://doi.org/10.1080/01621459.1987.10478410). Bias-corrected and accelerated (BCa) bootstrap intervals used in the audit headline.

[R11] Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. **Deep reinforcement learning that matters** (2018). AAAI 2018. [arXiv:1709.06560](https://arxiv.org/abs/1709.06560). Primary RL reproducibility motivation for separating reset-seed evidence from cross-training-seed generalization.

[R12] Lipton, Z. C., & Steinhardt, J. **Troubling trends in machine learning scholarship** (2018). [arXiv:1807.03341](https://arxiv.org/abs/1807.03341). Distinction between exploratory explanations, formal confirmation, and empirically bounded claims.

[E1] **hc-classic-001**. [Fitting rejection and sensitivity analysis](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-classic-001-diagnostics.md); [complete compact bundle](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-classic-001/README.md).

[E2] **hc-running-002**. [Results and measurement amendment](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-running-002-findings.md); [physical contact inspection](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-running-002-validation-inspection.md); [complete compact bundle](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-running-002/README.md), including the archived 74-condition analysis and comparison audit.

[E3] **hc-height-speed-003**. [Failed coarse-grid retargeting](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-height-speed-003-findings.md); [complete compact bundle](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-height-speed-003/README.md), including unchanged-vector audit.

[E4] **hc-height-speed-004**. [Locally dated protocol record](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-height-speed-004-preregistration.md); [failed speed confirmation](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-height-speed-004-findings.md); [complete compact bundle](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/hc-height-speed-004/README.md).

[E5] **ant-classic-005**. [Locally dated protocol record](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-preregistration.md); [fitting inspection](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-diagnostics.md); [lateral results and prefix-only criterion](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-findings.md); [complete compact bundle](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005/README.md). Paired preliminary movies exist for the first three fixed validation seeds (510000–510002); the Section 7 ground-plane trajectory figure plots validation seed 510000 alongside audit seed 540000, and the three public movies linked in [docs/ant-videos.md](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/docs/ant-videos.md) show seed 510000. The protocol records are project documents, not independent registrations; 005's first Git record follows the start of diagnostics.

[E6] **Scientific-rigor audit**. [Inference-level saved-data reanalysis](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/scientific-rigor-audit.md) with [numerical evidence](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/scientific-rigor-audit/rigor-audit.json); post hoc and descriptive, no new episodes.

[E7] **Ant world-Y specificity audit**. [Cross-family, time-course and design-power reanalysis](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-y-shift-audit.md) with [numerical evidence](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-y-shift-audit/specificity-audit.json); post hoc and descriptive, no new episodes.

[E8] **Ant path-mechanism audit**. [Matched-horizon, heading-versus-travel, shared-baseline and arm-correlation reanalysis](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-mechanism-audit.md) with [numerical evidence](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-mechanism-audit/mechanism-audit.json); post hoc and descriptive, no new episodes.

[E9] **Independent Ant audit with fresh seeds**. [Report](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-independent-audit.md), [pre-registered protocol](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-independent-audit-preregistration.md) and [numerical evidence](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-classic-005-independent-audit/audit.json). Integrity rebuild, 5,020 audit episodes, a rank test against 99 random directions, and perceived-heading ablation and observation-rotation interventions.

[E10] **Independent documentation fact-check (2026-10-22)**. [Report](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/fact-check-2026-10-22.md). Recomputes the documented numbers from raw episodes and corrects signs, wording, provenance notes and sources; no recorded number or status changes.

[E11] **Independent first-principles audit and NeurIPS-style adversarial review (2026-12-05)**. [Review](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/reviews/neurips-adversarial-review-2026-12-05.md) and [machine-readable evidence](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/reviews/audit-2026-12-05.json). Independently verifies raw episodes, live frozen checkpoint/Baukit hooks, 8 MuJoCo replays, unmodified 10,000-step `Ant-v5` reward, exact live `clip(R f)` vs. `clip(R clip(f))` discrepancy across 9,000 post-onset states, observation-block Jacobians, activation-manifold spectrum, `P2` bootstrap fragility, and shuffled-19 positive even drift without consuming fresh seeds.

[E12] **Independent CPU-only full-repository fact-check & citation audit (2026-12-06)**. [Report](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/reviews/independent-fact-check-2026-12-06.md) and [machine-readable evidence](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/reviews/audit-2026-12-06.json). Re-verifies all five experiments (332 conditions), all 5,020 fresh Ant audit episodes, live CPU physics/OLS checks, citations, CrossRef DOIs, active PDF links, figures, UI, and deterministic builds without GPU use.

Published evidence includes [002 commit 9fa4bb9](https://huggingface.co/BurnyCoder/rl-locomotion-steering-vectors/commit/9fa4bb97ef2ad7cc50d2888146c68407bc850d7c), the [003 completed-report release d4d4e76](https://huggingface.co/BurnyCoder/rl-locomotion-steering-vectors/tree/d4d4e76cc3e9f5408bc348c9c85ba714b818b55b/experiments/hc-height-speed-003), and [004 release dc0748d](https://huggingface.co/BurnyCoder/rl-locomotion-steering-vectors/tree/dc0748d926dd9e9b038d14741ccada3d2f123673/experiments/hc-height-speed-004). Later narrative/media publication is separate from scientific outcomes; bundle indexes and the documentation audit record contents and verification.

## Appendix: Ant publication and interpretation corrections

The [kinematics follow-up](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/fact-check-2026-10-29/kinematics-follow-up.md) fixes nondefault-window slope units, unavailable single-window trends, angular branch cuts and timestep validation. Published default-window mean summaries retain their recorded values within the documented tolerance. A finite observed heading offset does not establish bounded long-run behavior or cessation of turning.

The current Ant narrative, comparison tables and figures are generated from original JSON/NPZ artifacts by `uv run --locked --no-sync python scripts/build_ant_publication.py`. The input manifest pins Hub revision `b262002001df6af2fd87dce82cc385f6b132e184` and SHA256 hashes for all 6,595 Ant evidence files, while `evidence.json` additionally records SHA256 hashes under `provenance.auxiliary_repo_inputs` for six repo-local auxiliary JSONs (the 2026-12-05 audit JSON and five HalfCheetah result/diagnostic JSONs). The publication stage does not load policy weights or invoke a simulator. New derived summaries, including clipping prevalence and additional display intervals, are labelled descriptive; they do not change original hypotheses, selections, thresholds or decisions.

The original confirmation estimator averages available post-onset values within each episode, including the retained zero convention for a pre-onset ending. The later audit's headline uses a different bootstrap interval method on a separate cohort. Both must be named when comparing numbers. Evaluation-reward graphs show observed episode segments and their denominators, not fabricated training curves. Display-only trajectory downsampling retains onset and endpoints; statistics use full recorded arrays.

| Cohort | Seeds | Role |
| --- | --- | --- |
| diagnostic | 500000–500015 | observed |
| fit | 501000–501063 | observed |
| validation | 510000–510009 | observed |
| confirmation | 520000–520029 | observed |
| replication | 530000–530029 | unused reservation |
| independent audit | 540000–540019 | observed; includes former application reservation |

The [seed-cohort ledger](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/src/rl_locomotion_steering_vectors/seed_cohorts.json) records both reservations and consumption. It prevents a new application from reusing the later audit resets while allowing explicit historical audit verification. Historical cache identities are not migrated. The exact research dependencies remain pinned for reproduction; newer tooling is limited to publication. Source/license uncertainties for Baukit and upstream weights remain disclosed in the [source audit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/docs/sources.md).

The [completion ledger](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/ant-publication-completion.md) records checks, failures, retries, receipts, and requirements that remain historically unmet or inapplicable. The [interactive explorer](https://BurnyCoder.github.io/reinforcement-learning-locomotion-steering-vectors/) exposes positive, null and failed conditions from the same evidence.

## Independent saved-data verification, 2026-10-29

The [2026-10-29 claim ledger and correction report](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/fact-check-2026-10-29/report.md) independently recomputes saved extraction, paired effects, gates, selection and later audit statistics without model execution. It qualifies ensemble ranks, optimality arguments, historical runtime checks and kinematic timing. Original observations and selections remain unchanged. E1 fitted-regression claims, neural response-axis derivation and media replay correspondence are historical evidence, not independently revalidated model behavior. Use `scripts/build_publication.py` for the complete saved-data rebuild.

## Independent first-principles audit and adversarial review, 2026-12-05

The [NeurIPS-style adversarial review](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/reviews/neurips-adversarial-review-2026-12-05.md) and [machine-readable audit record](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/reviews/audit-2026-12-05.json) [E11] independently audit raw episodes, live frozen-checkpoint weights, Baukit hook execution, 8 deterministic MuJoCo replays, and all 10,000 live `Ant-v5` reward transitions across 10 full episodes without consuming unused evaluation seeds (`replication` 530000–530029 stays untouched). Zero implementation, leakage, or reward-hacking defects were found. The audit quantifies fixed-horizon confirmation ITT (+0.387 m/s [0.270, 0.475]; 97.50% X-distance retention), live `clip(R f)` vs. `clip(R clip(f))` error (14.93% h1 / 11.38% action across 1,400/9,000 post-onset states), activation-manifold concentration (participation ratio 12.63/256; top-50 PC energy 92.97% lateral vs. 19.31% isotropic randoms), `P2` bootstrap fragility (48.66% exceedance; ITT rank 0.06), positive on-manifold shuffled even drift (+0.092 m/s [0.022, 0.166]), observation-block opposition (`g_quat` vs. `g_vel` cosine -0.524; 3-axis `(g_quat, g_vel, g_omega)` OLS LOO-R² 0.599 on shuffles vs. +0.007 on randoms; 2-axis E1 -0.012), Jensen shrinkage (1.55×), and 46.84% post-ReLU negativity. A follow-up CPU-only independent fact-check on 2026-12-06 ([independent-fact-check-2026-12-06.md](https://github.com/BurnyCoder/reinforcement-learning-locomotion-steering-vectors/blob/main/reports/reviews/independent-fact-check-2026-12-06.md) [E12]) re-verified all five experiments, all 5,020 audit episodes, live CPU reward/wrench/OLS math, citations, DOIs, active PDF links, visuals, and deterministic builds across every surface.

## AI statement

Earlier codebase and paper drafts were written by Codex, and the 2026-12-05–2026-12-06 independent audits, adversarial review, diagnostic visualizations, and paper revisions were written by Antigravity, in both cases from the exact specification provided by a human. Human cleanup and rewriting are in progress. The named human author is Libor “Burny” Burian (Hypercurious Lab, burian.lib@gmail.com).
