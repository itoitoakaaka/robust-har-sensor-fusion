# Robust Human Activity Recognition under Missing and Noisy Sensor Modalities

**スマートフォンの加速度計が歩行中に乱れたとき，角速度をどこまで頼れば行動を識別できるか．** 腰部の2種類のセンサから6行動を推定するモデルを実装し，入力の一部が使えなくなったときの性能と，モデルが各センサに与える重みを調べた．

[実験結果を見る](RESULTS.md) ｜ [研究報告を読む（PDF・5ページ）](docs/har_research_report.pdf) ｜ [モデルの実装](models.py) ｜ [学習・評価コード](run.py)

## 何を実装したか

| 工程 | 内容 |
|---|---|
| データ | UCI HARの参加者30人が腰にスマートフォンを装着し，平地歩行，階段上り・下り，座位，立位，臥位を行った際の3軸総加速度と3軸角速度を使用．50 Hzの時系列を2.56秒（128点）ごとに入力した． |
| モデル | センサ別の1D-CNNで，各時系列を32次元の特徴に変換．加速度のみ，角速度のみ，特徴連結，等重み加算，窓ごとに重みを推定する適応ゲートを比較した． |
| 劣化の操作 | 同じ窓の片側センサだけに，全区間の欠損，連続1.28秒の欠損，または3段階の雑音を加えた．完全欠損のみモデルに通知し，部分欠損の位置と雑音強度は伏せた． |
| 評価 | 訓練16人・検証5人・公式テスト9人を参加者単位で分離．標準化は訓練群だけで行い，7モデル設定×3回の学習を同一の11条件で比較した． |

[データ出典・UCI HAR（CC BY 4.0）](https://doi.org/10.24432/C54S4K) ｜ [参加者分割・評価設計](docs/protocol.md)

## どの工夫が効いたか

特徴連結のまま欠損・雑音を学習に含めると，劣化10条件の平均Macro-F1は **51.30％ → 78.80％** に上昇した．同じ拡張学習で適応ゲートを使った場合は **80.26％** で，特徴連結との差は **＋1.47ポイント**（テスト参加者単位の対応付きbootstrapによる95％区間 0.39–2.84）だった．

![加速度・角速度それぞれの雑音強度に対するMacro-F1と完全入力からの低下量。青は適応ゲート](figures/noise_response.png)

上段は6行動のMacro-F1，下段は同じモデルの完全入力からの低下量．加速度に強い雑音を加えると，適応ゲートは81.4％，特徴連結は76.0％だった．一方，加速度が完全に欠損すると，適応ゲートは56.5％まで低下し，残る角速度だけで学習した専用モデル（59.9％）を下回った．

[全7設定の成績・ゲート重み・失敗条件](RESULTS.md) ｜ [全77組の数値（CSV）](results/summary.csv)

## 2つのセンサをどう統合したか

![各センサの時系列を1D-CNNで符号化し，適応ゲートの重みを使って6行動を分類する構成](figures/architecture.png)

ゲートは2本の特徴ベクトルとセンサの有無から，各窓の加速度・角速度の重み（合計1）を推定する．完全な入力で0.621だった加速度の平均重みは，加速度に強い雑音を加えると0.313に低下した．一方，半分の時間だけ加速度が途切れると0.631だった．劣化の種類で重みの応答が変わる．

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
