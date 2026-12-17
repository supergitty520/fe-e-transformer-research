# FE-E: Finite-Element and Entropy Constraints on Deep Transformer Adjoint Propagation

**English** | [中文](README.md)

**Public preprint v0.2 · 17 December 2026 · XUEZHENG WANG**

[PDF](output/pdf/FE-E_preprint_v0.2.pdf) · [Manuscript](paper/fe_e_preprint.md) · [Evidence and replication](results/direction_v02/README.md) · [Release](https://github.com/supergitty520/fe-e-transformer-research/releases/tag/v0.2) · [Original v0.1](paper/fe_e_preprint_v0.1.md)

FE-E measures the task gradient at each residual state as a field over depth. The revision tests the direction of its mass correction. **On synthetic reversal, we found no reliable evidence that the mass direction improves success over a matched Gaussian direction.** The results also leave equivalence unresolved.

| Matching and condition | Mass | Gaussian | Difference in success, pp [pointwise 95% interval] |
|---|---:|---:|---:|
| Added gradient, stress, primary | 80/96 | 77/96 | +3.13 [−5.21, +12.50] |
| Added gradient, clean | 83/96 | 82/96 | +1.04 [−7.29, +9.38] |
| Extra displacement, stress, follow-up | 48/64 | 55/64 | −10.94 [−23.44, +1.56] |

The study follows 1,536 complete training paths across 160 seeds. Rows one and two reuse the same seeds. Row three uses new seeds and task-only moment updates in the four direction arms. Success requires three consecutive evaluations at or above 99% token accuracy by update 4,096.

At the first event, the Gaussian correction produced a median 69.6 times the extra parameter displacement of mass despite matching the added gradient norm. In 24 independent CPU probes mass changed predictions more in every seed, yet improved immediate loss over GS in only ten.

Run <code>python3 -B scripts/check_direction_release.py</code> from the repository root to check key results without a GPU. The [replication guide](results/direction_v02/README.md) also covers full reanalysis and training. This preprint has not undergone peer review. The August materials below remain as a historical record. The revision corrects the timing comparison and qualifies the theoretical claims.

## Repository guide

- [Bilingual publication map](docs/bilingual_publication_map.md): paired Chinese/English documents,
  shared evidence, and synchronization rules.
- [Research process](docs/en/research_process.md): how the project moved from an always-on regularizer
  to conditional observation and intervention.
- [Methodology](docs/en/methodology.md): hypotheses, controls, endpoints, logging, gating, and evidence
  levels.
- [Current research status](docs/en/research_status.md): supported, unsupported, and untested claims.
- [Experiment registry](docs/en/experiment_registry.md): formal, exploratory, stopped, and invalid runs.
- [Reproducibility](REPRODUCIBILITY_EN.md): PyTorch and MLX validation and result reconstruction.
- [Data and artifacts](DATA_AND_ARTIFACTS_EN.md): raw logs, analyses, figures, papers, and archives.
- [License scope](LICENSE_SCOPE.md): Apache-2.0 for code; CC BY 4.0 for research prose, figures, and data.
- [License policy](LICENSE_POLICY_EN.md): private visibility, reuse, patent, and third-party boundaries.
- [Private release checklist](docs/en/private_github_release_checklist.md): local and future GitHub steps.
- [Private publication report](PRIVATE_REPO_PREP_REPORT_EN.md): audited candidate set, exclusions, and publication status.
- [English preprint](paper/fe_e_preprint.md) and
  [Chinese research essay](output/markdown/刚度约束和信息熵对深度学习的反作用及引申.md).

The full mathematical audit is in the [Chinese technical report](docs/research_report.md). The early
five-seed comparison is summarized in [direct comparison results](results/direct_compare_summary.md),
and the August conditional experiment is documented in the
[dose-by-propagation-noise report](docs/mlx_d128_s47_fee_dose_noise_acc99_report.md). The English
experiment registry links every detailed report without duplicating raw evidence.

## What FE-E constrains

Given residual-stream nodes `states = [h_0, ..., h_L]` and task loss `L_task`, FE-E acts on the adjoint
field `g_l = ∂L_task/∂h_l`:

- the stiffness term penalizes abrupt depth-wise changes in the adjoint field;
- the mass term anchors its integrated energy;
- the entropy term constrains concentration relative to finite-element quadrature weights.

Because the penalty depends on task gradients, exact parameter optimization requires second-order
automatic differentiation. Detached gradients are valid diagnostics but cannot train this regularizer.

## Current evidence in brief

- Analytic tests and small-model ablations confirm that FE-E changes roughness, energy, and depth
  concentration in the intended directions.
- Better propagation diagnostics do **not** reliably imply faster task learning.
- FE-E has not shown a general advantage over Gradient Smoothing or AdamW from 24 to 192 layers.
- A single FE-E intervention step costs about `2.24×` an ordinary step in the August MLX experiment.
- In the 12 August paired conditions, 3 reached the endpoint earlier and 9 later with FE-E.
- The middle-layer energy-concentration condition produced a narrow positive signal at 3% and 5% dose,
  but only for one seed.
- A 192-layer isomorphic learning-rate-shock comparison had GSF confirm 99% accuracy 250 steps later
  than GS-SHAM.

These results support continued study of FE-E as an observer or narrowly activated depth-propagation
stabilizer. They do not support production deployment yet.

## Main directories

- `src/fe_entropy/`: PyTorch and MLX implementations, Gradient Smoothing, diagnostics, and models.
- `tests/`: analytic, differentiation, configuration, gating, sham-observer, and dose tests.
- `results/`: raw JSON/JSONL evidence, manifests, summaries, and structured analyses.
- `scripts/`: experiment analysis, plotting, preprint packaging, and readiness checks.
- `docs/`: methodology, status, experiment reports, stop notes, and bilingual navigation.
- `paper/`: editable preprint sources.
- `output/`: figures, PDFs, Markdown artifacts, and the policy for locally generated Release bundles.
- `website/`: source for the interactive research explainer; dependencies and builds are excluded.

## Quick validation

Python 3.10+ and PyTorch 2.2+ are required:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

A minimal PyTorch experiment:

```bash
PYTHONPATH=src python3 -m fe_entropy.experiment \
  --steps 40 --layers 24 --width 32 \
  --lambda-stiffness 2 --lambda-energy 0.02 --lambda-entropy 2 \
  --entropy-lower 0.90 --entropy-upper 0.98 \
  --variants baseline,stiffness,energy,entropy,fe_e \
  --output results/example.json
```

Use the default `--depth-domain layer_index` for an ordinary Transformer. Use `unit_interval` only when
the residual step is consistently scaled as `O(1/L)` and depth is genuinely interpreted as refinement
of a fixed continuous-time interval.

On Apple Silicon with `mlx>=0.31`:

```bash
PYTHONPATH=src python3 -m fe_entropy.mlx_experiment \
  --layers 24 --steps 200 --seeds 31,47,59 \
  --variants baseline,gradient_smoothing,fe_e_always,fe_e_gated,gs_fe_e_gated
```

See [Reproducibility](REPRODUCIBILITY_EN.md) before treating default values as a frozen protocol.

## Minimal integration

```python
from fe_entropy import FEERegularizer

regularizer = FEERegularizer(
    lambda_stiffness=2.0,
    lambda_energy=0.02,
    lambda_entropy=2.0,
    entropy_band=(0.90, 0.98),
)
terms = regularizer(task_loss, states, create_graph=True)
total_loss = task_loss + warmup_scale * terms.penalty
total_loss.backward()
```

The compatibility aliases `FEEntropyRegularizer` and `fe_entropy` remain available. New integrations
should use `FEERegularizer` and `fe_e`.

## Authorship and release status

The signed English preprint lists **XUEZHENG WANG** as author. An anonymous v0.1 Markdown version is retained
separately for blind review. Software, tests, experiment, and analysis code are Apache-2.0; papers,
research documentation, figures, and program-generated experiment data are CC BY 4.0. See
[License Scope](LICENSE_SCOPE.md).
