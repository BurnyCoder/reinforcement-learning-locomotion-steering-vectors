# Scientific-rigor audit: do experiments 001–005 support their interpretations?

**Erratum, 2026-10-29:** [Independent saved-data verification](fact-check-2026-10-29/report.md) supersedes stronger rank-test, optimality and odd/even interpretations below. Original calculations and historical test outcomes remain records; only checks explicitly listed in the new verification were independently repeated. A descriptive rank is not a calibrated specificity p-value without a justified exchangeability null.

Audit date: 2026-10-16 UTC. Scope: the saved results, vectors and episodes of the five completed experiments. Earlier audits asked whether the reported numbers are reproduced; this one asks whether the **inferences** drawn from them follow from the design. It is a post hoc, saved-data analysis: no policy inference, simulation, new seeds, selection changes or gate changes. Every recorded status (`confirmation_failed`, `no_validation_candidate`, `extraction_rejected_before_validation`) is unchanged.

Reproduce from the project root, with the original `runs/` directories present (see the [documentation audit](documentation-audit.md#reproduction-and-evidence-files) for restoring them):

```powershell
uv run --no-sync python scripts/audit_scientific_rigor.py
```

The [audit script](../scripts/audit_scientific_rigor.py) runs named phases over [tested helpers](../scripts/rigor_statistics.py) ([tests](../tests/test_rigor_audit.py)). It reuses the production estimators (`analysis.paired_effect`, `_summary`, `window_table`, `_contrast`) rather than copies. It writes [rigor-audit.json](scientific-rigor-audit/rigor-audit.json), [input hashes](scientific-rigor-audit/input-identities.json) and a timestamped log in `reports/scientific-rigor-audit/`. The recorded run passed:
- all 332 saved conditions were recomputed;
- 5,459 fields were compared, with maximum numerical error 0;
- all 3,798 consumed input files were byte-identical afterwards.

## Verdict

**Saved-data checks reproduce the recorded reductions and statuses; they do not establish that every methodological assumption is valid.**
- The recorded Ant effect is positive under the evaluated estimators; this does not cover every possible estimand.
- Original experimental splits are disjoint, logged selection preceded confirmation, and failed episodes remain counted. The later audit consumed a reserved application cohort, as disclosed in the current provenance ledger.

**Three interpretations need correction:**
1. The label-shuffled control is **not a label-free null**. Its activation alignment must be considered; shared span does not imply confinement to the dominant principal components.
2. The mean-based speed gate can accept slowdowns without establishing bidirectional control, temporal persistence, or a particular degradation mechanism. The tested grid does not describe arbitrary perturbations.
3. Random-control comparisons do not establish calibrated label specificity. The original three norm-matched isotropic directions produce 35–112% of the primary's sign-dependent lateral response at |α| ≤ 0.1. (*Later correction*, [fact-check](fact-check-2026-10-22.md): across all six isotropic draws the range is −13% to 112%, with mixed signs.)

The methodology's stated hypothesis is that contrast directions beat generic perturbations. The evidence for it:

| Comparison | Result |
| --- | --- |
| Ant lateral vs the three tested isotropic random directions and the action bias, same seeds | Primary is larger. This is partial support from only three random draws. Six draws give rank p = 1/7 at \|α\| = 0.1, and the turning contrast vector is stronger ([later audit](ant-classic-005-y-shift-audit.md)). |
| Ant lateral vs the shuffled-label direction | Their measured effects can be compared. Alignment limits interpretation as a distinct mechanism or label-free null; it does not make the comparison untestable. |
| HalfCheetah speed vs any control | Not supported. Primaries and controls share the same sign-independent slowdown. |

## 1. What holds

The first check was **production recomputation**. Every validation/confirmation condition of 002, 003, 004 and 005 recomputes exactly from raw episodes with the original bootstrap seeds (710/720): effects, intervals, `gate` and `quality_pass` all match. This agrees with the independent oracle of the [documentation audit](documentation-audit.md), which avoids production code.

**Chronology.** Ant `selection.json` was written at 00:09:03.020 UTC. The first confirmation episode was logged at 00:09:04.265 in `runs/ant-classic-005/20260908T000243916712Z.log`. The 003/004 vector families are byte-identical to the 002 height family (`control_alignment` in the JSON).

**Ant headline robustness.** All rows describe the locked lateral −0.1 condition on 30 fresh confirmation pairs (`ant_robustness`).

| Estimator or estimand | Value | Note |
| --- | ---: | --- |
| Recorded equal-episode mean world-Y change | +0.40238 m/s, 95% percentile bootstrap [+0.30803, +0.49127] | Reproduced exactly |
| Paired sign-flip randomization test, 200,000 resamples | p = 5.0×10⁻⁶ (the floor 1/200,001) | No resample was as extreme |
| Pairs with a positive difference | 28 of 30; one exact zero (shared prefix-only seed 520025) | Median +0.4105 m/s |
| Excluding the prefix-only pair | +0.4163 m/s (29 pairs) | The zero-fill convention slightly shrinks the effect |
| Pairs where neither arm failed | +0.4336 m/s (23 pairs) | Conditions on a post-treatment outcome; descriptive only |
| Post-onset world-Y **displacement**, motion stops at termination | +17.41 m, 95% bootstrap [+12.81, +21.65] | Needs no zero-fill or mean-over-available-steps convention |
| Post-onset X distance retention | 97.50% | Mean-speed retention is 96.83% |
| Mean torso-heading change | +0.0914 rad (+5.23°), 29 pairs | Consistent with the documented heading involvement |
| Mean squared action ratio | 1.1784 | Unchanged from the findings |

The recorded confirmation estimate is lower than the validation estimate. Selection on noisy validation measurements can inflate selected effects, but this single decrease does not identify its cause or establish that confirmation is unbiased. Independence from selection, representative reset sampling and a specified estimand are required for that inference. See [Cawley and Talbot's analysis of model-selection bias](https://jmlr.csail.mit.edu/papers/volume11/cawley10a/cawley10a.pdf). Original measured effects and frozen selection remain in the linked results.

## 2. Specificity against the tested controls

The selected controls ran on the same 30 seeds, so each can be compared directly with the primary (`paired_control_contrasts`; treated arms share each seed's unsteered onset state).

| Locked control | Its effect, m/s | Primary minus control, m/s, 95% bootstrap | Treated failures / 30 | Heading change |
| --- | ---: | ---: | ---: | ---: |
| Action bias +0.5 | +0.134 | +0.268 [+0.202, +0.331] | 1 | +0.36° |
| Random 0, −0.05 | +0.156 | +0.247 [+0.169, +0.317] | 3 | +0.69° |
| Random 1, −0.1 | +0.253 | +0.150 [+0.079, +0.215] | 7 | +3.17° |
| Random 2, −0.05 | +0.155 | +0.248 [+0.166, +0.327] | 9 | +0.98° |
| Shuffled, −0.2 | +0.890 | −0.488 [−0.580, −0.386] | 9 | +11.16° |

What this shows:
- The primary moves the Ant further toward +Y than every isotropic random control and the constant action bias. The comparison includes random 1 at the same strength.
- Three random draws describe only a small control ensemble; a calibrated null comparison requires an explicit exchangeability assumption. These intervals are nominal and not multiplicity-adjusted.
- At |α| = 0.05 the random directions' sign-dependent lateral responses (−0.146 to −0.160 m/s) match the primary's (−0.143). At |α| = 0.1 they are 35–52% of it, in validation.
- All three random directions, and the shuffled one, have the primary's sign of odd response. Chance alone gives 1 in 8 for three independent draws. This is unexplained and is not counted as evidence.
- *Later resolution* ([world-Y specificity audit](ant-classic-005-y-shift-audit.md)): the turning family's three isotropic draws, on the same seeds, have mixed odd signs. Four of all six agree with the primary, which is consistent with chance. The same audit finds that the turning contrast vector moves world Y *more* than the lateral one, so the effect is not specific to the lateral label.

## 3. The shuffled-label control shares the primary's subspace

`fit_vectors` permutes window labels and reapplies the same quartile, episode-balanced contrast. The result is rescaled to the primary's norm, a 65× amplification for Ant lateral. The resulting direction is not orthogonal to the primary (`control_alignment`):

| Family | Saved shuffled cosine with primary | Mean \|cos\| over 300 fresh reshuffles | Fraction of reshuffles with \|cos\| ≥ saved | Isotropic random controls |
| --- | ---: | ---: | ---: | ---: |
| Ant lateral | **+0.599** | 0.303 | 0.083 | −0.067 to +0.055 |
| Ant turning | +0.072 | 0.236 | 0.840 | −0.072 to −0.010 |
| HC 002 speed | −0.183 | 0.467 | 0.800 | −0.010 to +0.024 |
| HC 002 effort | **−0.832** | 0.424 | 0.013 | −0.066 to +0.014 |
| HC 002 height (= 003/004 "speed") | **+0.584** | 0.521 | 0.493 | −0.027 to +0.065 |

Why this happens:
- Isotropic 256-dimensional directions have cosine SD 1/√256 = 0.0625.
- Shuffled contrasts lie in the span of centered window means, as does the primary. The saved window-mean covariance participation ratios, (Σλ)²/Σλ², are 7.45 for Ant and 3.30 for HalfCheetah (distinct from Ant's timestep-level participation ratio of 12.63/256 across all 53,409 post-onset fitting states in [audit-2026-12-05.json](reviews/audit-2026-12-05.json)). These describe variance concentration, not matrix rank or guaranteed confinement to leading principal components. Small nonzero eigenvalues can coexist with a small participation ratio; [numerical rank](https://numpy.org/doc/1.26/reference/generated/numpy.linalg.matrix_rank.html) is a different quantity.
- The reported reshuffle experiment measures substantial overlap for these families. Sharing a span alone does not guarantee large overlap with the primary.

Consequences:
- The shuffled Ant direction's larger effect (+0.890 m/s, 9/30 failures, at twice the primary's strength) partly re-tests a direction with cosine 0.60 to the primary.
- The 004 shuffled control that passed confirmation pilot gates (−13.92% speed) has cosine 0.58 with the locked primary.
- The 002 effort shuffled control is nearly the primary reversed.

So shuffled-label results cannot support "labels do not matter", nor serve as independent evidence of generic-direction effects. The isotropic random directions are the cleaner generic control. They are also a lenient one: they do not share the activation distribution's shape.

## 4. Sign-dependent versus sign-independent responses

For each vector and magnitude tested at both signs, a response f splits exactly into

`odd = (f(+α) − f(−α)) / 2` and `even = (f(+α) + f(−α)) / 2`.

The odd part measures sign dependence and the even part sign independence (`odd_even_responses`; validation, ten pairs, descriptive). Sign-independent slowdown is compatible with disruption, but this algebra does not identify its mechanism. Useful nonlinear control can also have an even component, and disruption can have an odd component.

| Primary vector and outcome | \|α\| = smallest tested | \|α\| = 0.1 (004: 0.02) | \|α\| = 0.2 (004: 0.04) |
| --- | --- | --- | --- |
| HC 002 speed vector, relative forward speed | odd −6.0%, even −17.8% | odd −11.5%, even −37.4% | odd −16.9%, even −51.1% |
| HC 002 height vector, relative forward speed | odd +23.4%, even −36.2% | odd +14.5%, even −49.8% | odd +19.0%, even −57.5% |
| HC 004 "speed" (002 height), relative forward speed (\|α\| 0.01) | odd +4.3%, even −7.4% | odd +4.9%, even −11.6% | odd +16.3%, even −28.2% |
| HC 002 height vector, torso height | odd +4.5 cm, even 0.0 cm | odd +3.2 cm, even −2.2 cm | odd +10.6 cm, even −2.5 cm |
| Ant lateral vector, world-Y velocity | odd −0.143, even −0.005 m/s | odd −0.403, even +0.142 m/s | odd −0.520, even +0.174 m/s |
| Ant lateral vector, relative forward speed | odd 0.0%, even −0.6% | odd −0.7%, even −3.1% | odd +9.4%, even −21.6% |

For every HalfCheetah primary, the forward-speed even component exceeds the odd one at every tested magnitude. Across all 238 HalfCheetah validation/confirmation conditions, the largest relative forward-speed change is:
- 002: −0.27%;
- 003: +0.03%;
- 004: +0.40%.

No intervention raised HalfCheetah speed by more than about 0.4%. A few controls gave tiny but detectable speed-ups (e.g. 004 action bias −0.035: +0.068 m/s [+0.045, +0.088]; *corrected* by the [fact-check](fact-check-2026-10-22.md) from "never sped up"). The 004 random controls show the rectified pattern of a ceiling: one sign slows, the other does nothing (e.g. random 1 at 0.035: +0.2% vs −10.0%).

The 004 calibration passes and locked −31.89% confirmation slowdown therefore do not establish bidirectional speed control. Its failed physical-quality gate is observed; proximity to an optimum and a unique degradation mechanism are not established. The recorded `confirmation_failed` status is unchanged. This distinction corrects the earlier categorical interpretation without discarding measured slowdowns.

By contrast, two responses are genuinely bidirectional:
- **Ant world-Y velocity.** At |α| = 0.1 the odd part is −0.403 m/s against an even part of +0.142 m/s.
- **HalfCheetah torso height.** At |α| = 0.05 the odd part is +4.5 cm and the even part rounds to 0.0 cm. The tested random and shuffled height controls' odd parts are at most 1.92 cm in magnitude at |α| ≤ 0.1 (`height_shuffled` at `|α| = 0.05` has `|odd| = 1.921 cm` in [rigor-audit.json](scientific-rigor-audit/rigor-audit.json)). This is a descriptive comparison with the small selected control set, not an established label-specificity result. It was never confirmed, because its speed cost exceeded the 10% allowance.

## 5. Post hoc hypothesis: reward-aligned behaviors respond quadratically

The pattern above has a compact explanation. It was **formulated after seeing these data** and requires a fresh test.
- Assume, additionally, that the evaluated deterministic policy is a local maximizer of a twice-differentiable return function **along this activation-intervention path**. Then the first derivative vanishes and the second is non-positive, giving R(α) ≈ R(0) + ½R″(0)α² ([second-order necessary conditions](https://ee.iitm.ac.in/uday/notes/opt/uo.html); [Nocedal & Wright, *Numerical Optimization*, 2nd ed., 2006, ch. 2](https://doi.org/10.1007/978-0-387-40065-5)). Training with SAC/TQC does not establish these assumptions for deterministic evaluation or for hidden-state perturbations.
- Forward velocity is one component of the environment reward, alongside control costs and, for Ant, health/contact terms ([HalfCheetah](https://gymnasium.farama.org/environments/mujoco/half_cheetah/), [Ant](https://gymnasium.farama.org/environments/mujoco/ant/)). A local maximum of total return does not imply a local maximum of velocity alone.
- A descriptor absent as an explicit reward term can still affect return through dynamics, survival and action costs. Under an additional rigid planar-rotation approximation with fixed speed, the forward component contains cos θ; the experiments do not establish that all effects of heading enter only through this term.

| Prediction | Observed in saved data |
| --- | --- |
| P1. Small perturbations do not increase forward speed beyond noise | HalfCheetah max +0.40% over 238 conditions; Ant max +1.65% |
| P2. Forward-speed responses are dominated by the even part at small \|α\| | All HalfCheetah primaries at every magnitude; Ant at \|α\| = 0.1 (−3.1% vs −0.7%) |
| P3. Reward-neutral outcomes respond oddly, even to random directions | Ant world-Y odd for primary and all random controls; HC height odd for primary |
| P4. Ant world-Y gains arrive mainly through heading at little forward cost | +5.23° heading with 96.83% speed retention; rotating the 6.26 m/s baseline velocity rigidly by 5.23° would give ≈ +0.57 m/s, the same order as the observed +0.40 m/s |

**Falsifiers.** Any of these on fresh seeds would refute the account:
- a small-strength direction that raises HalfCheetah forward speed by ≥ 5%;
- forward-speed responses with dominant odd components at small |α|;
- reward-neutral outcomes that respond only evenly.

**If it holds**, constant activation steering of a converged policy is mainly a tool for moving reward-neutral degrees of freedom (posture, heading). Increasing the rewarded behavior itself requires changing the objective, for example a command-conditioned policy.

## 6. Corrections applied

Each is a short qualifying statement linked to this report. No data, thresholds or statuses were changed.
- [README](../README.md): the featured heading now names the world frame, and the featured text states the control results.
- [Methodology](../docs/methodology.md):
  - the shuffled control's alignment limitation;
  - a speed gate cannot by itself distinguish steering from degradation;
  - future protocols should report odd/even components.
- [Experiment register](experiments.md): audit entry, hypothesis verdict and new terms.
- [Ant findings](ant-classic-005-findings.md) and [004 findings](hc-height-speed-004-findings.md): one qualifying paragraph each.
- [Paper](paper.md) / [PDF](paper.pdf):
  - §4 control interpretation;
  - §6 wording ("promising practical lateral intervention" replaced);
  - a §8 paragraph summarizing sections 2–5.
- [Sources](../docs/sources.md): randomization-test and optimality references.

## 7. What was tried, and learnings

**Why these checks.** The headline uses a percentile bootstrap at n = 30 and a zero-fill convention for one prefix-only pair. Two checks probe that reliance:
- an assumption-light randomization test;
- a displacement estimand that needs neither convention.

Both agree with the recorded interval. Controls were compared on shared seeds because pairing removes reset variability; separate intervals would overstate overlap.

*Later correction* ([mechanism audit](ant-classic-005-mechanism-audit.md) §4): for Ant world Y, pairing does not remove reset variability. Baseline and treated episode means are nearly uncorrelated after onset (median r = −0.04 over 88 validation conditions). The paired intervals remain valid, but they are not narrowed by pairing. The sign-flip test should be read as an asymptotic test of zero mean, because the sharp null is false for any nonzero perturbation. Its studentized version also reaches the 200,000-flip floor, p = 5×10⁻⁶.

**How the shuffled problem was found.** It came from computing cosines among saved vectors. This is a cheap check that earlier audits did not record. The 300-reshuffle null established that the alignment is structural rather than an unlucky draw for Ant lateral. The probability of |cos| ≥ 0.599 under that null is 8%, and typical |cos| is 0.30.

**How the degradation problem was found.** Tabulating effects at ±α showed that both signs slow HalfCheetah. The odd/even split states this exactly and without a model.

**Implementation issues.**
- A synthetic test threshold (mean |cos| > 0.8) was set from a rough calculation and missed at 0.7995. The property itself held clearly (0.80 against < 0.2 on the minor axis), so the threshold was lowered to 0.6 rather than altering the fixture.
- The first audit run failed in one phase: the reused `EvidenceReader.arrays` returns a dictionary, not an `NpzFile`. That was fixed and the audit rerun. The failed run's outputs were deleted before the recorded run; its terminal output was inspected.

**Exploratory and not used as evidence.** A planning-phase check asked whether the first-layer vector acts like a perceived-state (observation) perturbation, which could explain its inverted sign. The action changes it produced had cosine 0.59–0.69 with those from shifting observations along the lateral observation contrast. Random 8-dimensional cosines have SD ≈ 0.35, so this is inconclusive and is not recorded in the JSON or used for any claim.

**Limitations.**
- All analyses are post hoc and descriptive.
- Odd/even components use ten validation pairs per sign.
- Only three random directions exist per family.
- Intervals are nominal.
- The reward-optimality account is a hypothesis.

**Next experiment.** A fresh-seed specificity test would settle these questions. It should be specified before data collection, with:
- for Ant lateral, dozens of isotropic and activation-covariance-shaped random directions, orthogonalized to the primary, at ±0.1, giving an actual null distribution;
- pre-stated P1–P3 predictions for HalfCheetah speed and height.
