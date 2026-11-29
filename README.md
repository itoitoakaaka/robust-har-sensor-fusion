# Robust Human Activity Recognition under Missing and Noisy Sensor Modalities

腰に装着したスマートフォンの加速度・角速度から6種類の行動を分類し，一方のセンサが止まる，途切れる，雑音を含む場合に，どの情報統合方法が有効かを調べた．UCI HARの公式テスト参加者9人を用いた実測結果を掲載する．

**劣化10条件の平均Macro-F1は，拡張学習を行った特徴連結で78.80％，適応ゲートで80.26％だった．** 差は1.47ポイント（参加者対応bootstrapの95％区間 0.39–2.84）．同じ特徴連結に欠損・雑音の訓練例を加えた差は27.50ポイントであり，学習時にどの入力を経験するかが結果を大きく左右した．

[日本語研究報告（PDF）](docs/har_research_report.pdf) · [評価プロトコル](docs/protocol.md) · [添付実装のレビュー](docs/code_review.md) · [全条件の結果（CSV）](results/summary.csv)

## Task and data

Thirty volunteers wore a waist-mounted Samsung Galaxy S II while walking, ascending stairs, descending stairs, sitting, standing, or lying down. A sample consists of synchronized, filtered, three-axis total acceleration (including gravity) and three-axis angular velocity over 128 time points (50 Hz, 2.56 s, 50% window overlap). Input shape is `[window, sensor=2, axis=3, time=128]`. We read the six inertial-signal channels directly, without the published 561 engineered predictors. Data citation: Reyes-Ortiz et al. (2013), [UCI HAR, DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K). The UCI catalogue specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The download script retrieves the original archive; this repository contains experimental predictions and summaries.

The official train/test partition is preserved. Training uses 16 people (5,551 windows), validation 5 (1,801) and the final test 9 (2,947). All three fits share the participant split; each axis is scaled with training data alone. Full absence is disclosed via a mask. The 64-sample gap location and Gaussian noise severity are hidden from every model.

## Architecture

![Adaptive gated fusion, with separate 1D-CNN encoders for acceleration and angular velocity](figures/architecture.svg)

Both sensor encoders produce 32 features. Concat sends 64 features and two availability flags to an MLP. Mean sums embeddings with equal weights over available sensors. Gate computes window-specific weights from both masked embeddings and both flags, then classifies the weighted sum plus flags. The learned gate can use activity features as well as sensor quality.

## What worked and where it failed

Three fit seeds × seven models × eleven conditions. The table averages each stochastic condition over three shared test realizations per trained model. The ten-condition endpoint excludes clean and weights every degraded condition equally. pp = percentage points. Displayed values are rounded after aggregation.

| Model | Clean Macro-F1 (%) | Degraded Macro-F1 (%) | Degraded accuracy (%) | Mean Macro-F1 loss (pp) |
|---|---:|---:|---:|---:|
| ACC only, clean training | 80.3 | 57.3 | 60.8 | 23.0 |
| Gyro only, clean training | 59.9 | 41.6 | 46.7 | 18.3 |
| Concat, clean training | 87.3 | 51.3 | 58.0 | 36.0 |
| Concat, augmented | 86.1 | 78.8 | 79.4 | 7.3 |
| Gate, clean training | 83.6 | 57.8 | 62.0 | 25.8 |
| Gate, augmented | 86.5 | 80.3 | 80.8 | 6.3 |
| Mean, augmented | 84.6 | 77.0 | 77.7 | 7.5 |

- At ACC noise SD 2, augmented gate reached 81.4% Macro-F1 versus 76.0% for augmented concat. At gyro noise SD 1, gate scored 84.8% versus 85.0% for concat.
- Losing ACC cut augmented gate performance to 56.5%. A dedicated gyro-only classifier reached 59.9% with the same remaining stream. With gyro absent, the dedicated ACC classifier also scored higher than the multimodal gate.
- Augmented gate reduced mean ACC weight from 0.621 on clean input to 0.313 at ACC noise SD 2. Mean ACC weight actually rose to 0.631 under a half-window ACC gap. The clean-trained gate increased its weight on the noisy stream for both sensors. Full-absence weights are determined by the mask.
- In an exploratory frozen-checkpoint intervention, replacing each window's learned weights with that model's clean **training-set** mean reduced Macro-F1 by 28.68 pp at ACC noise SD 2. A separate mean-fusion model trained end-to-end reached 74.8% there. Test-time clamping measures dependence on the learned gate and also shifts the classifier's input distribution.

![Paired differences with subject-bootstrap intervals](figures/contrasts.png)

## Reproduce on CPU

Python 3.12 and PyTorch 2.8.0 CPU were used. Run commands from the repository root. For the recorded package versions use `requirements-tested.txt`. On a CPU-only Linux host the first pip command below selects the CPU build. Other PyTorch platforms can install the matching torch release for their environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements-tested.txt
python -m unittest -v
python run.py --data data/uci_har.zip --out reproduction --epochs 15 --seeds 42 43 44
python analyze.py --out reproduction --figs reproduction/figures
python gate_intervention.py --data data/uci_har.zip --out reproduction
```

An absent data file is downloaded from UCI; the official outer ZIP is checksum-verified. An extracted UCI HAR directory or the inner ZIP can also be supplied. Use a fresh output directory for a new experiment. The recorded run uses a single CPU thread. To regenerate tables and figures from the released predictions alone, run:

```bash
OPENBLAS_NUM_THREADS=1 python analyze.py --out results --figs figures
```

For a short end-to-end **synthetic** training check use `python run.py --smoke --epochs 1 --seeds 42 --out smoke_results`. See the exact graph source in [architecture.dot](docs/architecture.dot); render with `dot -Tsvg docs/architecture.dot -o figures/architecture.svg`.

## What is in the repository?

| Path | Contents |
|---|---|
| `data.py`, `corruptions.py`, `models.py`, `run.py` | Official data reader, participant checks, matched perturbations, training and frozen-checkpoint evaluation |
| `analyze.py`, `gate_intervention.py`, `test_run.py` | Metric and figure generation, post hoc intervention, eight unit tests |
| `results/protocol.json`, `results/fits.csv` | Participant IDs, counts, scaler and environment; parameter counts, selected epochs and validation scores |
| `results/checkpoints/`, `results/predictions/`, `results/test_index.npz` | 21 state dictionaries and validation histories; held-out predictions and learned weights in original test-window order; true label and subject ID |
| `results/metrics.csv`, `results/summary.csv` | Per-fit/draw and mean results, accuracy, 6-class Macro-F1, both clean-relative losses, gate weights and seed SD |
| `results/by_activity.csv`, `results/by_participant.csv` | Class recall and weights; participant-specific accuracy and Macro-F1 |
| `results/paired_contrasts.csv`, `results/gate_intervention.csv` | Paired percentile intervals for all conditions and the ten-condition mean; test-time gate intervention |
| `figures/` | Architecture, complete score and loss matrices, noise curves, gate weights and model contrasts |

## Research context

Miyoshi, Otani and Okafuji developed Dual-Query Fusion for multimodal emotion recognition under incomplete inputs. Their work motivates the question of how to integrate the information still available. Here the modalities, target, training regime and architecture differ. The connection to human sensory reweighting is a testable analogy. This dataset contains activity labels and phone sensors, with no human perceptual weights, neural measurements or behavioral adaptation trials. [WACV 2026 paper](https://openaccess.thecvf.com/content/WACV2026/papers/Miyoshi_Robust_Multimodal_Emotion_Recognition_from_Incomplete_Modalities_via_Query-Based_Unimodal_WACV_2026_paper.pdf)

Generalization to physical failures, different attachment sites, devices and populations requires new data. Full loss was disclosed explicitly; Gaussian noise and identical-length gaps cover a narrow family of perturbations. The nine test participants and one validation split limit interval precision. Code and findings originate in an independent computational portfolio project based on the supplied PyTorch prototype.

## Verification

Eight unit tests check full loss, contiguous gaps, repeated and scaled noise draws, augmentation validity, masked weights, equal-weight fusion, participant separation and six-class Macro-F1. In the recorded CPU environment, a fresh fit of the augmented gate at seed 42 exactly reproduced its saved parameters. Reloading that checkpoint also reproduced the held-out class predictions and ACC weights for all eleven conditions at draw 3001. Eight of 21 fits selected epoch 15, so a larger training budget is an open sensitivity check.
