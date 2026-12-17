# FE-E v0.2 · Paired direction experiments

[Paper](../../paper/fe_e_preprint.md) · [PDF](../../output/pdf/FE-E_preprint_v0.2.pdf) · [中文说明](../../README.md) · [Independent numerical checks](../../scripts/check_direction_release.py)

This directory contains the 96-seed main experiment, the 64-seed displacement experiment and the 24-seed CPU probe. All inputs are synthetic. The earlier pilot tables are separate and add no observations to the primary tests.

## Check the release without training

From the repository root, use Python 3.10 or later. The first command checks key results directly from the per-seed tables. The other commands verify the shipped files, test the statistical routines, rebuild tables from compressed logs and audit the CPU probes. These checks require only the Python standard library and a SHA-256 utility. Run with assertions enabled.

~~~sh
python3 -B scripts/check_direction_release.py
cd results/direction_v02
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -q test_stats4 test_stats_post test_audit4
python3 -B check_direction.py
python3 -B run_colab.py
python3 -B secondary.py
python3 -B cpu_mechanism/audit.py
python3 -B ../../scripts/check_direction_release.py
~~~

Check the hashes before rebuilding. On Linux, sha256sum -c SHA256SUMS also works. Different Python versions can serialize equivalent floats or newlines differently. Training headers hash individual source files and the original Chinese plans byte for byte. Preserve their line endings.

## What is in the archive

| Item | Scope |
|---|---|
| [A plan](PLAN.md) · [B plan](POST_PLAN.md) | Local design records. B was written after the first displacement observation and before training endpoints. Neither plan was externally preregistered. |
| [A logs](logs/) · [B logs](logs_post/) | Eight gzip-compressed JSON Lines batches with hashes of their decompressed content in the status files. Headers record seeds, versions, schedules and source hashes. |
| [A pairs](tables/stats4/comparisons.csv) · [B pairs](tables/stats_post/comparisons.csv) | All 22 comparisons, including discordant counts, exact p-values, adjusted p-values where applicable, bootstrap intervals, capped time and test scores. |
| [A per seed](tables/by_arm.csv) · [B per seed](tables/post_by_arm.csv) | Blank T99 means unconfirmed. A capped value of 4096 alone cannot distinguish a failure from a final confirmation. The seed is the sampling unit. |
| [Interactions](tables/stats4/interactions.csv) · [Rounding](tables/rounding.json) | A uses the same seeds across stress and clean. B records discrepancies between the intended and written displacements. |
| [CPU plan](cpu_mechanism/PLAN.md) · [Records](cpu_mechanism/seeds.jsonl) · [Additional checks](cpu_mechanism/followup.jsonl) | Independent first-event probes. CPU post_iso applies an isotropic displacement. CPU post_noise shortens a displacement that already passed through AdamW. Only post_iso corresponds to the isotropic placement rule in GPU protocol B. |
| [Pilot data](pilot/) | Seed-level extracts only. factorial.csv contains the 24-layer eight-arm experiment on seeds 201–220. observer.csv contains 48 seeds with pre-intervention coverage and loss. by_arm.csv contains 32 seeds with six paths each. These historical summaries can be checked independently, but the new logs cover A and B only. |

All 1,536 GPU paths ran to 4,096 updates. Protocol A crossed six arms with two conditions (1,152 paths). The random arms used a local counterfactual correction norm at every event. Protocol B used a synchronized post_M reference displacement across four task-only moment paths and retained two ordinary paths (384 paths). The ordinary M and post_M columns have different optimizer rules. Keep the experiments separate.

## Repeating training

The recorded training environment used PyTorch 2.14.1+cu130, CUDA 13.0 and A100 40 GB GPUs. A used 16 seeds per batch and B used 32. The runners skip existing verified logs. From this directory, copy the scripts and plan files into a new empty directory on a CUDA machine before requesting a new run. The following commands start a full training run and consume GPU time.

~~~sh
work=$(mktemp -d)
cp ./*.py PLAN.md POST_PLAN.md "$work/"
cd "$work"
python3 -B run_colab.py --train --study both --main-size 16 --post-size 32
~~~

Lower batch sizes must divide the seed count. A different reduction layout or device can change the trajectories. The scripts scale.py and aligned.py supply shared components from earlier protocols. The entry points for this paper are train4.py and train_post.py, invoked by run_colab.py. Do not use timings of these batched jobs to compare methods.

For a separate CPU probe, from cpu_mechanism/ run the following with PyTorch installed. The recorded CPU environment used PyTorch 2.13.0 and one thread. Output filenames below are distinct from the published records.

~~~sh
python3 -B measure.py > replay.jsonl
python3 -B followup.py < replay.jsonl > replay_extra.jsonl
~~~

## Building the paper

From the repository root, run the following with ReportLab 4 and Times New Roman plus Arial on macOS, or Liberation Serif and Sans in the standard liberation2 directory on Linux.

~~~sh
python3 -B scripts/build_v02.py
~~~

The renderer reads the English Markdown, paired CSV tables and CPU JSON Lines records. It writes two SVGs and the PDF. The original v0.1 renderer remains separate. Python files follow the repository's Apache-2.0 software terms. Research documents and measurements follow CC BY 4.0. See [license scope](../../LICENSE_SCOPE.md).
