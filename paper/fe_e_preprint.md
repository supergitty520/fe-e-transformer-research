# FE-E: Finite-Element and Entropy Control of Adjoint Propagation in Deep Transformers

### Does the mass gradient outperform a matched random direction?

**XUEZHENG WANG** · Independent Researcher

Preprint v0.2 · 17 December 2026 · [Research archive and data](https://github.com/supergitty520/fe-e-transformer-research/tree/v0.2) · [PDF](../output/pdf/FE-E_preprint_v0.2.pdf)

## Abstract

FE-E measures the task gradient at each residual state of a Transformer as a vector field over depth. Its consistent mass integrates squared amplitude and depends on alignment between neighboring vectors. We ask whether the direction of a sparse mass correction improves training beyond the information carried by its length.

On synthetic sequence reversal, we ran 1,536 trajectories of a 128-layer, 1.10-million-parameter Transformer across 160 training seeds. In the primary comparison under transient residual amplification, 80 of 96 seeds reached the accuracy criterion with the mass gradient and 77 with a Gaussian correction matched in norm before AdamW. The paired difference was +3.13 percentage points (95% bootstrap interval −5.21 to +12.50, exact two-sided p = 0.648). Without amplification the difference was +1.04 points.

Matching the added gradient left a large difference in parameter motion. At the first intervention, the Gaussian direction produced a median 69.6 times the extra displacement of the mass direction. In a separate 64-seed experiment with matched displacements and task-only moment updates, 48 seeds reached criterion with the mass direction and 55 with Gaussian directions. In 24 single-step probes, the mass direction consistently changed predictions more, but reduced loss relative to the control in only ten cases. The experiments establish neither directional superiority nor equivalence.

## 1. The question behind the control

An intervention can help because of its direction, its size or the times at which it fires. Earlier FE-E experiments compared a controller with a baseline that omitted the correction [1]. A favorable result in that comparison leaves all three explanations open. Here every random control borrows a magnitude from FE-E. The question is what the direction adds once that information is available.

We distinguish three observables throughout the paper. The first is the norm of an extra gradient at the optimizer input. The second is the extra change in parameters relative to an otherwise identical update. The third is the change in predictions on fresh inputs. Each can be measured at a common state. A fourth quantity, the probability of reaching a learning criterion, requires following training after the paths diverge.

<!-- page -->

## 2. What the mass term measures

Let h<sub>0</sub>, …, h<sub>L</sub> be the residual states at block boundaries of a Transformer [2]. Let g<sub>i</sub> be the derivative of mean token cross-entropy with respect to h<sub>i</sub>. Flatten the batch, token and channel axes into n entries per node. Write (a,b) = aᵀb/n and e<sub>i</sub> = (g<sub>i</sub>,g<sub>i</sub>). On the unit-spaced depth grid, interpolate linearly between successive vectors. For a = g<sub>i</sub> and b = g<sub>i+1</sub>, integration over one element gives

> m<sub>i</sub> = [(a,a) + (a,b) + (b,b)] / 3,     s<sub>i</sub> = (b − a,b − a).     (1)

Sum over all L elements to obtain consistent mass M and stiffness S. For trapezoidal weights w equal to one in the interior and one half at the ends, define W = Σ<sub>i</sub> w<sub>i</sub> e<sub>i</sub>. Expanding the difference in (1) gives

> M = W − S/6,     W/3 ≤ M ≤ W,     0 ≤ S ≤ 12M.     (2)

Indeed, S ≤ 4W follows by bounding each squared difference by twice the sum of its endpoint energies. Alternating a vector and its negative attains the bound. A constant pair and an opposite pair have identical nodal energies, yet their element masses are (a,a) and (a,a)/3. Also m<sub>i</sub> = (a,a)/4 + (b + a/2,b + a/2)/3. Thus e<sub>i</sub> ≤ 4M at either boundary and e<sub>i</sub> ≤ 2M in the interior. These constants use unit spacing.

### Scale and roughness enter the same correction

With ε = 10<sup>−12</sup>, define R = S/(M + ε) and z = log[(M + ε)/(M<sub>0</sub> + ε)], where M<sub>0</sub> denotes the frozen reference mass of the initial training batch. A subscript 0 on W or R likewise denotes the reference field. The identity W + ε = (M + ε)(1 + R/6) gives

> z = log[(W + ε)/(W<sub>0</sub> + ε)] − log[(6 + R)/(6 + R<sub>0</sub>)].     (3)

Consequently the gradient of λz² is 2λz times the difference between the gradient of W divided by W + ε and the gradient of R divided by 6 + R. Even with the explicit stiffness coefficient set to zero, the correction depends on roughness. The two gradients need not be orthogonal. Neither the sign of the change in R nor a gain in accuracy follows from (3).

### What the full objective adds

For the mesh reference q<sub>i</sub> = w<sub>i</sub>/L, define p<sub>i</sub> = w<sub>i</sub>(e<sub>i</sub> + ε)/(W + Lε) and coverage C = exp[−KL(p ‖ q)]. Full FE-E combines R, z² and squared distance of C to a chosen interval. Smoothing mixes the raw distribution with q, with weight Lε/(W + Lε) on q. At a zero field the smoothed penalty is finite and its gradient through the field vanishes. The anchor penalizes collapse but cannot guarantee escape. The direction experiments use only the mass penalty.

<!-- page -->

## 3. Evidence that motivated the experiment

### Fixed steps and fixed time give different rankings

The August study [1] included a five-seed, 24-layer PyTorch comparison of always-on FE-E, AdamW [3] and Gradient Smoothing (GS) [4]. Full FE-E used coefficients 2, 0.02 and 2 for relative stiffness, log-mass and coverage, a coverage band of [0.90, 0.98] and ten warmup steps. Table 1 separates the budgets. The underlying [five-seed summary](../results/direct_compare_summary.md) remains available with the individual records.

**Table 1.** Mean evaluation cross-entropy in the earlier 24-layer experiment. Lower is better. The last column gives the average number of updates within the AdamW time budget.

| Method | 200 updates | Approx. backward budget | AdamW time budget | Updates |
|---|---:|---:|---:|---:|
| AdamW | 3.1121 | 3.1121 | 3.1121 | 200 |
| GS | 3.0911 | 3.0911 | 3.1364 | 160 |
| Full FE-E | 3.0103 | 3.1770 | 3.2273 | 80 |

At 200 updates the paired FE-E minus GS difference was −0.0808 (95% t interval −0.1233 to −0.0383). Counting two backward passes per FE-E update gave it 100 updates and favored GS. Under the observed AdamW time budget, AdamW had the lowest loss. This corrects the ranking in v0.1, Table 3. Shared CPU load limits the timing comparison. In the later single-seed MLX dose study, full FE-E reached criterion earlier than its matched observer in only three of twelve conditions. These conditions share a seed.

### A warning signal and a useful intervention are different claims

In a subsequent [48-seed observer study](../results/direction_v02/pilot/observer.csv), we paired a GS path with a path eligible for delayed full FE-E after 640 updates. Each seed supplied both outcomes. A mean coverage above 0.05 during the 500 stressed updates flagged eight seeds and captured four of the five GS failures. Validation loss above 3.40 at update 640 flagged eight and captured all five. Selecting the delayed path only for coverage alerts gave 43 successes, the same total as GS, with one rescue and one new failure. Always choosing the delayed path gave 39.

### Why isolate the mass gradient?

In a separate [32-seed pilot](../results/direction_v02/pilot/by_arm.csv), sparse mass corrections starting at update 37 led to 27 successes versus 20 under GS. Nine seeds succeeded only with the correction and two only with GS. The mean difference in capped updates was −299 (paired interval −680 to +63). Of 3,936 scheduled corrections, 3,931 reached the norm cap. This left little room for the penalty magnitude to control the intervention size. We therefore retained the schedule and cap and varied direction. Neither pilot contributes seeds to the tests below.

<!-- page -->

## 4. Paired training protocols

### Model, data and schedule

Each sequence consists of 12 independent uniform draws from 32 symbols. The target is its reversal. The unmasked pre-layer-normalized Transformer has 128 blocks, width 32, four attention heads, a two-layer GELU feedforward network of width 64 and 1,096,128 parameters. Each update uses eight sequences. Each seed fixes initialization and the data stream across arms. Distinct streams generate training, validation and final test sequences.

All arms use AdamW with learning rate 0.002, moment coefficients 0.9 and 0.999, denominator offset 10<sup>−8</sup> and decoupled decay 0.01. GS smooths the bias-corrected, preconditioned updates of projection weights and biases along depth. The center and its two neighbors receive weights 0.8 and 0.1 each, with 0.9 on a boundary center. No smoothing crosses seeds or trial arms.

In the stress condition, zero-based updates 128 through 627 multiply the block residual increment by 2.5 for blocks 56 through 71 and by 11/14 elsewhere. This preserves the mean multiplier. In the clean condition and in every evaluation, all multipliers equal one. A fixed schedule selects three events per complete 100-update window and 123 in total, beginning at update 37 (one-based). All runs continue for 4,096 updates.

### Protocol A. Match the correction before AdamW

Let g be the task gradient with respect to parameters, distinct from the state gradients in Section 2. We differentiate the mass loss through those state gradients, using double backpropagation. For b equal to the parameter gradient of 0.02z² the applied mass correction is

> r = b min{1, 0.05 ‖g‖ / max(‖b‖, 10<sup>−12</sup>)}.     (4)

**Table 2.** Additions to g at an event. A Gaussian unit vector u and independent coordinate signs s are redrawn per seed and event and reused across the two conditions.

| Arm | Added gradient | Information retained |
|---|---|---|
| GS | 0 | Task gradient only |
| Mass | r | Full clipped correction |
| Gaussian | ‖r‖ u | Global length |
| Sign | Coordinatewise s times r | Each coordinate magnitude |
| Reverse | −r | Opposite direction |
| Floor | r if z is negative, else 0 | Only below the reference |

All six paths share the first event state. Thereafter each computes its own counterfactual r. Gaussian preserves the local correction norm, which can differ across paths. The added term enters both moments. The 96 seeds (1101–1196), two conditions and six arms give 1,152 trajectories. Each seed contributes only one random sequence per random control.

<!-- page -->

### Protocol B. Match extra parameter displacement

Write U(g) for the next parameter vector produced by AdamW and GS at a given parameter and optimizer state. The extra parameter displacement is

> d = U(g + r) − U(g).     (5)

For 64 new seeds (1401–1464) under stress, we ran ordinary GS and mass again, plus four paths that wrote only their own task gradients into both moments. At each event the reference path computed d from its own state. Starting from their respective ordinary updates, the four paths added d, a Gaussian direction of length ‖d‖, a coordinate sign randomization of d, or −d. Each used the same seed-specific reference d at that event, even after divergence.

These synchronized controls isolate a directional choice under a different memory rule. They require an accompanying reference trajectory. They cannot estimate the effect of changing only the matching criterion in protocol A. The additional 384 trajectories bring the total to 6,291,456 parameter updates.

### Endpoint, analysis and study sequence

Every 32 updates, we evaluated 64 fixed sequences per seed. A success requires at least 761 of 768 tokens correct at three successive evaluations. T99 is the third evaluation in the first qualifying run. A confirmation at update 4,096 counts as success. For a secondary time summary, failures receive 4,096 updates. At the final update we also evaluated 1,024 independent sequences per seed. All evaluations used ordinary residual scales.

The [primary plan](../results/direction_v02/PLAN.md) specified the stressed mass versus Gaussian success contrast in protocol A, a two-sided exact McNemar test at 0.05 and hardware-dependent sample size. We fixed the [additional plan](../results/direction_v02/POST_PLAN.md) after seeing first-step displacements for the first 16 seeds and before observing training endpoints. The plans were recorded locally without external preregistration.

We resampled seed pairs 10,000 times to obtain pointwise 95% percentile intervals, keeping both conditions together. The primary p-value is unadjusted. Holm correction applies separately to 15 secondary success comparisons in A and all six comparisons in B. We report other outcomes descriptively. A seed is the sampling unit. Sharing a seed across arms, checkpoints and conditions does not increase the sample size.

### Execution and checks

We used Google Colab A100 40 GB GPUs, PyTorch 2.14.1 with CUDA 13.0, FP32 and disabled TF32. Six batches of 16 seeds in A and two of 32 in B each combined 192 paths. The first attempted layout exceeded memory before training. An interrupted B batch was rerun from its first seed. Only complete runs enter the analysis. We verified source hashes, event schedules, common initial states, validation counts and final test streams. Batched execution precludes a per-method speed comparison.

<!-- page -->

## 5. Training outcomes

**Table 3.** Success by update 4,096. The middle columns show discordant pairs. Intervals are pointwise paired bootstrap intervals in percentage points (pp). The last column reports the raw exact p-value.

| Protocol | Mass | Gaussian | M only | G only | Difference [95% interval] | p |
|---|---:|---:|---:|---:|---:|---:|
| A · stress | 80/96 | 77/96 | 11 | 8 | +3.13 [−5.21, +12.50] | 0.648 |
| A · clean | 83/96 | 82/96 | 8 | 7 | +1.04 [−7.29, +9.38] | 1.000 |
| B · stress | 48/64 | 55/64 | 5 | 12 | −10.94 [−23.44, +1.56] | 0.143 |

![Paired differences and pointwise intervals](../output/figures/fee_v02_pairs.svg)

**Figure 1.** Mass minus Gaussian success rates. Positive values favor mass. The first two rows share seeds. The third uses independent seeds, a shared displacement reference and task-only moment updates.

### What the discordant pairs show

In the primary comparison 69 seeds succeeded with both directions and eight with neither. Only 19 pairs distinguish the two arms. Removing stress changed the point estimate by 2.08 pp (stress minus clean, interval −5.21 to +9.38). In B, 43 pairs succeeded with both and four with neither. The Holm-adjusted p-value for mass versus Gaussian in B was 0.861. None of the 15 secondary success comparisons in A survived adjustment. These intervals allow practically meaningful differences.

Mean capped time favored mass by 109 updates in the primary comparison (difference −109, interval −290 to +67). Among the 69 pairs in which both succeeded, mass took 53 more updates on average. Conditioning on joint success selects a different population. The full-sample contrast reflects both the frequency and timing of success. Final test accuracy averaged 86.88% versus 82.37% (difference +4.51 pp, interval −2.83 to +12.08). In B these means were 78.41% versus 87.37% (difference −8.96 pp, interval −20.39 to +2.21).

### The earlier improvement over GS was smaller on new seeds

Under stress the ordinary mass arm beat GS in total successes by 4 of 96 in A and 1 of 64 in B, compared with 7 of 32 in the pilot. In clean training, GS reached 75 of 96, mass 83, Gaussian 82 and reverse 85. The clean mass arm averaged 234 fewer capped updates than GS (interval −389 to −94). Several directions improved on GS numerically. The directional contrast with Gaussian remained small.

<!-- page -->

## 6. Where matching breaks down

At the first intervention the model, both moments, input and reference mass were shared. Stress had yet to begin, so the two conditions yield just one observation per seed. In A, the largest relative norm error of any active added gradient was below 3.4 × 10<sup>−7</sup>. The median Gaussian-to-mass ratio of extra displacement was 69.64 across 96 seeds (interquartile range 49.66–91.59, range 30.52–531.43). Preserving coordinate magnitudes and randomizing signs gave a median of 0.994.

![Parameter displacement ratios and prediction changes](../output/figures/fee_v02_probe.svg)

**Figure 2.** Each point is one of 24 separate CPU seeds at update 37. The axes compare Gaussian to mass displacement and mass to Gaussian predictive KL on logarithmic scales. All seeds fall above one on both axes. These probes share no seeds with the GPU training results.

### A single-step test of the optimizer mechanism

We replayed the first 36 updates on CPU for seeds 1301–1324. At the fork, Gaussian corrections matched before AdamW produced a median 75.87 times the mass displacement. Query and key weights accounted for a median 95.45% of their squared extra displacement, compared with 10.90% for mass. Matching lengths separately within layer and parameter type reduced the median ratio to 1.97. Matching within deciles of the previous second moment gave 2.95.

For one algebraic control we removed the adaptive denominator only at this update. The common first moment and weight decay cancel in the difference. With P the linear GS operator and c the added gradient, the displacement becomes a common scalar times Pc. The median Gaussian-to-mass ratio then fell to 0.866. This implicates the interaction of coordinate allocation and adaptive scaling at this fork. It does not predict long-run behavior after changing the optimizer.

### How closely did protocol B match its target?

Across 7,872 events the median maximum relative error over the four written lengths was 0.000062%. The largest was 1.31% for a target of 2.24 × 10<sup>−5</sup>. Three seeds accounted for all 122 events above 0.1%. Of those events, 75 preceded Gaussian confirmation. Removing the three seeds post hoc gave 45 versus 53 successes in 61 pairs. The primary summaries retain all seeds.

<!-- page -->

## 7. Prediction change and learning

For each CPU seed we evaluated all branches on the same 64 fresh sequences. Let θ denote the ordinary GS endpoint and d the additional displacement. We averaged KL from the GS prediction to the perturbed prediction across 768 tokens. Forward passes used FP32. Log-softmax and KL used FP64. The absolute differences are small, especially for Gaussian directions, so ratios require the absolute scale alongside them.

**Table 4.** Single-step CPU probes. Each numeric column reports a median across seeds except the last, which counts seeds with lower cross-entropy than GS. D is the length of the additional displacement. The last row perturbs the GS endpoint directly.

| Correction | D / D of mass | KL (nats/token) | Lower loss |
|---|---:|---:|---:|
| Mass | 1.000 | 9.27 × 10<sup>−7</sup> | 10/24 |
| Gaussian before AdamW | 75.865 | 2.57 × 10<sup>−10</sup> | 7/24 |
| Random signs | 0.995 | 1.21 × 10<sup>−9</sup> | 11/24 |
| Reverse mass | 0.999 | 9.18 × 10<sup>−7</sup> | 11/24 |
| Gaussian matched by layer and type | 1.971 | 1.23 × 10<sup>−9</sup> | 6/24 |
| Isotropic displacement after GS | 1.000 | 7.74 × 10<sup>−10</sup> | 16/24 |

Mass produced a larger KL than the pre-AdamW Gaussian in 24 of 24 seeds. The median of the paired ratios was 2,530 (interquartile range 793–7,503). The ratio of the two marginal medians would answer a different question. Relative to a directly applied isotropic displacement of equal length, the paired median was 1,485. Still, the median signed loss change for mass was +9.66 × 10<sup>−6</sup> nats per token. Reversing mass gave a similar KL.

### Why a large KL need not help

Under local smoothness, for a fixed input distribution, the model Fisher matrix F at θ determines the second-order term [5]. Write v = d/‖d‖ for nonzero d. Then

> E<sub>x</sub> KL(p<sub>θ</sub> ‖ p<sub>θ+d</sub>) / ‖d‖² = vᵀF(θ)v / 2 + O(‖d‖).     (6)

The leading term is unchanged by reversing v. The first-order change in labeled loss, by contrast, is the inner product of its gradient with d and changes sign. We measured finite KL directly. Equation (6) supplies an interpretation, without assuming our probes estimate the exact curvature or predict future training.

### A one-sided penalty rarely changes the schedule

The mass correction hit its cap at 11,793 of 11,808 stressed events in A. Mass lay below its reference at 11,633. The floor and two-sided rules tied in total successes in both conditions, yet six seeds changed outcome under stress and four in clean training. No noninferiority margin was set. Tied counts cannot establish that the two rules are interchangeable.

<!-- page -->

## 8. Related work and implications

### Which quantity is being controlled?

Pascanu, Mikolov and Bengio [6] proposed preserving the norm of an error signal over a recurrent step. Johnston [7, Eq. 2.20] used the dispersion of adjoint norms along a recurrent trajectory as a penalty. Equation (1) retains cross-products, so that an equal-norm reversal affects both mass and stiffness. Huan and Yuan [8, Eq. 145] balanced normalized adjoint energy across input positions. In their controlled simulation the total could more than double as the profile flattened. We measure depth, with separate statistics for amount, variation and coverage.

Kimi Team [9, Fig. 5] observed changes in the distribution of gradient magnitudes across blocks after changing the forward residual mixture. Meng, Sugolov and Papyan [4] smooth blockwise optimizer updates. We keep that smoothing fixed in the main experiment and intervene on a derivative of the state-gradient field. Forward residual amplification defines a stress condition. It does not establish that adjoint energy concentrates in those blocks.

### Comparing directions at a common state

Shiromani [10] compared checkpoint differences against global Gaussian, tensor-matched Gaussian and sign-randomized controls using Fisher curvature. Our tests use related controls during training and follow the resulting paths. Han, Kleesiek and Kamp [11] investigated random replacements for inner perturbations in sharpness-aware minimization. The location and scale of the replacement mattered. Liu et al. [12] found that perturbing Adam states could change later predictions even with similar validation losses. These studies motivate separate measurements of parameter motion, prediction change and task performance. None provides a replication of the FE-E experiments.

### Limits and a discriminating next test

The main experiment covers one small bidirectional model and one synthetic task. Training seeds vary the examples as well as initialization. Each seed supplies a single draw of each perturbation sequence. The experiment cannot estimate variation across noise draws conditional on a fixed initialization. The stress window is artificial, and one-step CPU probes do not establish a persistent mechanism. We have no equal-compute speedup result or natural-language pretraining result.

A direct next test would compare M to trapezoidal energy W with its own frozen reference under the same clipping, timing and moment rules. A second control would match the actual displacement by layer and projection type. Repeating each random direction process within seed would separate uncertainty over perturbations from uncertainty over initial conditions.

## 9. Conclusion

A gradient can produce a small parameter displacement and still move predictions substantially. Neither observation establishes that it points toward a better solution. In paired sequence-reversal experiments, the FE-E mass direction showed no reliable advantage over the tested Gaussian controls. Since those controls still use mass-derived lengths, the results also leave open whether a simpler, independently scaled perturbation would suffice.

<!-- page -->

## Appendix. Checks on the interpretation of mass

### A measured disagreement between the two anchors

In the [archived MLX run](../results/mlx_d128_s47_fee_dose_noise_acc99_eval8/run_20260806_005130/logs/concentration_gsf_q03_seed47.jsonl) with seed 47, the 3% schedule and middle-layer amplification, zero-based step 1,731 gives a concrete example of (3). Reconstruct W using recorded mass and raw stiffness. The reference and current values are shown below.

| Field | M | W | R |
|---|---:|---:|---:|
| Initial | 1.34757 × 10<sup>−5</sup> | 1.47703 × 10<sup>−5</sup> | 0.57644 |
| Before intervention | 1.18637 × 10<sup>−5</sup> | 1.77436 × 10<sup>−5</sup> | 2.97372 |

Relative to their own initial values, M fell to 0.8804 and W rose to 1.2013. The change in relative roughness accounts for the difference in log ratios. Opposite deviations from the anchors do not imply that the two parameter gradients point in opposite directions.

### A separate 24-layer factorial comparison

We used the same 24-layer setup as Table 1 on seeds 201–220 and switched on every combination of mass (M), explicit stiffness (S) and entropy (H), without GS. Each cell gives mean validation cross-entropy at 200 updates. The [seed-level table](../results/direction_v02/pilot/factorial.csv) also records earlier checkpoints.

| Explicit terms besides mass | Without mass | With mass | Seeds with lower loss after adding mass |
|---|---:|---:|---:|
| None | 3.10194 | 3.04442 | 20/20 |
| S | 3.14235 | 3.02238 | 20/20 |
| H | 3.14408 | 3.03179 | 20/20 |
| S and H | 3.13595 | 3.02178 | 20/20 |

The four comparisons reuse the same seeds. They support an early loss benefit of adding the term under this protocol. They leave open the role of direction, and they do not isolate depth as a moderator. The 128-layer study also changes scheduling, clipping, optimization and the endpoint.

### Reproducibility and revision record

The [v0.2 evidence directory](../results/direction_v02/README.md) contains the training and analysis code, compressed logs of both new GPU protocols, CPU records and seed-level pilot summaries. The two local plans are preserved as written. The [earlier manuscript](fe_e_preprint_v0.1.md) remains available. For its Tables 1 and 2, validation at 40 and 200 updates was paired with adjoint diagnostics before zero-based updates 35 and 180, respectively. The ten-step warmup applies to the latter comparison. Section 3 corrects the timing ranking.

AI tools assisted with implementation, analysis, literature search and preparation of this revision. The code and run records document the measurements. This is an independent preprint without peer review.

<!-- page -->

## References

[1] Xuezheng Wang. [FE-E: Finite-Element and Entropy Control of Adjoint Propagation in Deep Transformers](https://github.com/supergitty520/fe-e-transformer-research/blob/5496b2be5de671ff0e879ada5de31dcb5c852534/paper/fe_e_preprint.md). Independent preprint v0.1, August 2026. Commit 5496b2b.

[2] Ashish Vaswani et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Advances in Neural Information Processing Systems 30, 2017.

[3] Ilya Loshchilov and Frank Hutter. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). International Conference on Learning Representations, 2019.

[4] Haoming Meng, Anton Sugolov and Vardan Papyan. [Gradient Smoothing: Coupling Layer-wise Updates for Improved Optimization](https://proceedings.mlr.press/v306/meng26j.html). Proceedings of ICML, PMLR 306, 88057–88076, 2026.

[5] James Martens. [New Insights and Perspectives on the Natural Gradient Method](https://www.jmlr.org/papers/v21/17-678.html). Journal of Machine Learning Research 21(146), 1–76, 2020.

[6] Razvan Pascanu, Tomas Mikolov and Yoshua Bengio. [On the Difficulty of Training Recurrent Neural Networks](https://proceedings.mlr.press/v28/pascanu13.html). Proceedings of ICML, PMLR 28(3), 1310–1318, 2013.

[7] Liam Johnston. [Learning Sequential Patterns with Recurrent Neural Networks](https://asset.library.wisc.edu/1711.dl/LR574HUXX6RJC9E/R/file-a21b9.pdf#page=46). PhD dissertation, University of Wisconsin–Madison, 2024. Section 2.6.

[8] Cheng Huan and Hongwei Yuan. [An Adjoint-Sensitivity Framework for Lost-in-the-Middle Phenomena in Causal Residual Transformers](https://arxiv.org/abs/2607.17696). Preprint, arXiv 2607.17696, 2026.

[9] Kimi Team. [Attention Residuals](https://arxiv.org/abs/2603.15031). Preprint, arXiv 2603.15031, 2026.

[10] Shikhar Shiromani. [What a Weight Update Buys: Leverage Across Training Stages](https://arxiv.org/abs/2610.37719). Preprint, arXiv 2610.37719, 2026.

[11] Ting Han, Jens Kleesiek and Michael Kamp. [Probing SAM Perturbations Through Statistical Replay](https://arxiv.org/abs/2611.19480). Preprint, arXiv 2611.19480, 2026.

[12] Bo Liu, Yuan Xie, Junan Chen and Fujun Han. [Hidden Sensitivity in LLM Pre-training: A Dynamic System View](https://arxiv.org/abs/2611.28830). Preprint, arXiv 2611.28830, 2026.

### Citation and materials

Xuezheng Wang. FE-E: Finite-Element and Entropy Control of Adjoint Propagation in Deep Transformers. Preprint v0.2, 17 December 2026. [Versioned release](https://github.com/supergitty520/fe-e-transformer-research/releases/tag/v0.2) · [Code and records](https://github.com/supergitty520/fe-e-transformer-research/tree/v0.2/results/direction_v02) · [Paper license](https://creativecommons.org/licenses/by/4.0/).
