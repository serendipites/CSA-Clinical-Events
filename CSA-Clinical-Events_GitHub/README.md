# Compositional span alignment for Chinese clinical events

[中文说明](README.zh-CN.md)

Research companion to *Compositional Span Alignment for Structured Event Extraction From Chinese Clinical Narratives*. In a phrase such as 腹痛, a literal span can represent both the finding 疼痛 and the site 腹. CSA aligns training targets to text, restores the canonical core and adds an implied attribute only if missing. GPLinker is the reference implementation. MedEventGP tests sensitivity to a second linking mechanism.

## Recreate the tables offline

Use Python 3.13 from the repository root. This command uses the standard library only. It reads no clinical files and does not train or download models.

```shell
python -I -B reproduce.py
```

It verifies the release manifest, 114 synthetic cases, 50 training histories (7,941 epochs), 35 external evaluations and all 335 main-table data cells. It writes nine main and three supplementary CSV tables to `build/`. Run without `-O`. The archived inputs in `aggregates/` stay unchanged. `tables.json` serves as a regression target. The script recomputes seed means, sample standard deviations and subgroup recall from counts. Document bootstrap intervals are read from aggregate results. Re-estimating those intervals requires controlled inputs.

For all six figures and Fig. S1 in English and Chinese, install Microsoft YaHei, Noto Sans CJK SC or a supported equivalent, then run the following. The output is 14 PNGs and 14 PDFs in `build/figures`. Fonts affect layout.

```shell
python -m pip install -r requirements-figures.txt
python -I -B reproduce.py --figures
```

| Paper item | Inputs relative to `aggregates/` | Procedure |
| --- | --- | --- |
| I and IX | `alignment.csv`, `rule_review.csv`, `inventory.json` | Training-only coverage and mapping screen |
| II and Fig. 3 | `figures/per_seed.csv` | Two linkers, five policies, seeds 42–46 |
| III | `figures/paired.csv`, `review_internal.csv` | Paired contrasts on the same calibration documents |
| IV | `literal_audit.csv` | Strict recall for 109 absent and 790 literal events |
| V, VI and Fig. 6 | `review_external_seeds.csv`, `review_external_paired.csv`, `figures/paired.csv` | Seven frozen conditions, stratified analysis |
| VII and VIII | `replay_seeds.csv` | Frozen-output replay and absence subgroups (internal calibration only) |
| S1 and Fig. 4 | `sensitivity.csv` | Delete rules from fixed surface predictions |
| S2 | `timings.csv`, `environment.json` | Recorded hardware-specific timings |
| S3 | `robustness.csv` | Within-linker gains and GPLinker gain minus MedEventGP gain |
| Figs. 1, 2, 5, S1 | `engine/figures.py` in the repository, `epoch_metrics.csv` | Method diagrams, constructed example and training logs |

## Interpretation

The original primary comparison fixed the original rules and subtracted GPLinker from MedEventGP. The strict event F1 difference was −0.87 percentage points (paired 95% interval −1.90 to +0.13). CSA is a secondary analysis. In the exploratory internal calibration split, 71 of 158 documents had 109 absent-core events among 899 total events. Mean strict recall for these events went from 5.32% with aliases to 38.17% with GPLinker and 37.98% with MedEventGP. Across all events the corresponding F1 gains were 3.35 and 2.88 points. The difference in gains was +0.47 points [−0.69, +1.57]. This does not establish equivalence. The calibration set informed earlier error analysis. These are internal estimates.

## Authorized training and scoring

Use a separate environment and locally authorized files. The reported environment was Python 3.13.9 on Windows, CUDA 12.8, PyTorch 2.8.0+cu128, Transformers 4.57.3 and an RTX 5070 Ti. The training entry point requires a CUDA GPU supporting bfloat16. Allow about 35 GiB for a full new run. Use the [PyTorch installer](https://pytorch.org/get-started/previous-versions/) to select a compatible build.

1. Obtain the [CHIP-CDEE snapshot](https://huggingface.co/datasets/Aunderline/CHIP-CDEE/tree/92a3261f9e48952f61dcb2b8e8e2458d0f6e39ba) under the provider's terms. Place `CHIP-CDEE_train.json`, `CHIP-CDEE_dev.json` and `CHIP-CDEE_test.json` unchanged under `private/raw/`. See also [CBLUE](https://github.com/CBLUEbenchmark/CBLUE). Source development and test data are used for overlap exclusion. Only source training records enter the internal split.
2. Put `config.json`, `vocab.txt` and `pytorch_model.bin` from [MC-BERT](https://huggingface.co/junnyu/bert_chinese_mc_base/tree/ef8daad8e9da8105c084f4e57b4f935b0504edd5) in `private/mcbert/`. Files are verified before use. No external downloads are made by `experiment.py`.
3. Prepare the fixed split, verify the five alignment policies and run a separate one-epoch smoke test (four training and two development records). Smoke scores have no scientific interpretation.

```shell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B experiment.py prepare
python -B experiment.py audit
python -B experiment.py smoke
```

The split seed is 2027. Normalized duplicates stay together. The split contains 1,268 training, 158 selection and 158 calibration documents. Three overlapping training records were excluded. `configs/training.json` records the learning rates, window and stopping policy. `stride` means the 96-token overlap. The maximum is 1,000 epochs with patience 60. Checkpoints use the first peak development F1. The data and weights are checked separately from code checksums.

```shell
python -B experiment.py train --arch gplinker --modes dictionary expanded --seeds 42
python -B experiment.py train
python -B experiment.py summarize
```

The first command selects two cells. The second completes all 50, skipping matching completed cells. Repeating the same command resumes valid recovery checkpoints. The final command requires all 50 and writes new seed scores, strict recall, contrasts, sensitivity and robustness estimates under `private/`. `--work`, `--raw` and `--encoder` allow separate local paths. Use the same `--work` across stages. The reported analysis reused 15 earlier fits and added 35. This driver trains all 50 from scratch without requiring historical directories. The SHA values in `inventory.json` identify original files. `environment.json` records a historical shared-source mismatch. The packaged driver is a refactored implementation. Floating-point and training variation may affect new results. The released summaries remain a separate snapshot.

| Code value | Interpretation |
| --- | --- |
| `--arch gplinker` | GPLinker adapted from the [DuIE approach](https://github.com/bojone/GPLinker/blob/461fb1f5c9a828356daabd6d75d71a0cc1ff7f9a/duie_v1.py) |
| `--arch v5` | MedEventGP, implemented by `HybridGP` |
| `--modes raw dictionary composition v5 expanded` | No mapping, aliases, composition, original rules, full CSA |

Strict event matching preserves multiplicity and compares core, assertion and both sorted attribute lists within a document. Edge scores ignore assertion and offsets. The copy-only ceiling is 790/899. The bootstrap uses 2,000 paired document draws with seed 2027, common weights across seeds and policies. Its intervals condition on fixed models and references. `engine/robustness.py` recomputes S3 from the predictions and calibration labels. `engine/deletion.py` tests decoding at fixed predictions.

## External reference and privacy

The [C-EMRs release](https://github.com/YangzlTHU/C-EMRs/tree/41f95d456fd5cc05dbc49e1126e751e568de4736) contains diagnosis labels. [Yang et al.](https://doi.org/10.1038/s41598-018-24389-w) describe removing personal information. Neither public availability nor that description establishes permission to redistribute clinical text. Obtain the applicable authorization and institutional determination for your own use. No patient records, per-document outputs, review database, reference labels or model weights accompany this package.

For authorized users, `experiment.py cohort` reads `private/Data.rar` with a RAR-capable `tar` (tested with Windows bsdtar), verifies the archive, filters histories, masks dates and verifies the ordered 400-record cohort. Provide `--archive` for a different path. The command reports counts only. `engine/cohort.py` exposes `sample(archive, chip)` for local handling. The models see only the cleaned history. No external record was used to train, select checkpoints or fit mappings.

```shell
python -B experiment.py cohort
python -B experiment.py external --reference private/reference.json
```

The second step requires seven complete five-seed model groups plus an authorized reference in cohort order. Each JSON array item has `id`, `text` and `event` with CHIP-CDEE keys `core_name`, `anatomy_list`, `character`, `tendency`. The original 7,272 assisted events were proposed with local Qwen (`qwen3.6:35b-a3b`) and confirmed by one reviewer. The prompt in `configs/qwen.json` illustrates a pain decomposition shared with the extractor. Two annotators independently annotated the same histories offline, and a third reviewer adjudicated disagreements. The authors retain these records on paper. Tables V and VI and the external panel estimates in Fig. 6 use the assisted reference, not the offline adjudications. The offline agreement statistics are not reconstructed by this package. New labels define a new evaluation. The sampling and scoring code cannot recreate human decisions from the raw release. The post hoc transfer signal was concentrated in pain. Use only for research.

## Replaying the post hoc comparisons

Tables VII and VIII use 40 aggregate rows from two architectures, two training policies, two decoding policies and five seeds. Strict F1 is computed per seed before averaging. Pain means an exact reference core of 疼痛 among absent-core events only; the document sets may overlap. The final rule screen is Table IX. To generate fresh aggregate inputs from authorized local calibration records and frozen outputs, run the following in an environment configured for the experiment. Use an unused output filename. Do not replace archived inputs.

```shell
python -B engine/replay_tables.py private/runs private/splits/calibration.json private/replay_seeds.csv
```

## Attribution

See `CITATION.cff`. Data, pretrained weights, and external implementations remain subject to their own terms. This distribution grants no rights to clinical records. Use the release checksum manifest to identify the files underlying the manuscript.
