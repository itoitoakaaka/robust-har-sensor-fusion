# Robust Human Activity Recognition under Missing and Noisy Sensor Modalities

Can a phone still distinguish walking from climbing stairs when its accelerometer becomes noisy? We trained classifiers on waist-mounted smartphone signals and tested what happens when one sensor drops out, develops a gap, or becomes progressively noisier.

[Explore the results](RESULTS.md) · [Research report (PDF, 5 pages)](docs/har_research_report.pdf) · [Model implementation](models.py) · [Training and evaluation](run.py)

## What we built

| Stage | Implementation |
|---|---|
| Recordings | Thirty UCI HAR participants wore a smartphone at the waist while walking, ascending stairs, descending stairs, sitting, standing, or lying down. Each input window contains 2.56 seconds of three-axis total acceleration and three-axis angular velocity (128 samples per axis at 50 Hz). |
| Classification | Separate 1D convolutional encoders extract 32 features per sensor. We compared single-sensor classifiers, feature concatenation, equal-weight fusion, and a gate that predicts two fusion weights for each window. |
| Sensor perturbations | We removed an entire stream, removed a contiguous 1.28-second segment, or added Gaussian noise at three levels. Only full absence was flagged. All models saw the same test perturbations. |
| Evaluation | Training, validation, and official test sets contained 16, 5, and 9 distinct participants. Scaling used training participants alone. We evaluated seven model configurations across three training seeds and eleven input conditions. |

[UCI HAR dataset (CC BY 4.0)](https://doi.org/10.24432/C54S4K) · [Experimental protocol](docs/protocol.md)

## What improved recognition?

Training concatenation with sensor perturbations raised mean Macro-F1 across the ten degraded conditions from **51.30% to 78.80%**. With the same augmentation, adaptive gating reached **80.26%**, a gain of **1.47 percentage points** over concatenation (paired participant-bootstrap 95% interval, 0.39 to 2.84).

![Macro-F1 and loss from clean performance as noise increases on either sensor. Blue denotes adaptive gating.](figures/noise_response.png)

The largest gate advantage over augmented concatenation occurred under strong accelerometer noise: 81.4% versus 76.0% Macro-F1. Complete accelerometer loss produced a different outcome. The augmented gate fell to 56.5%, below the dedicated gyro-only classifier at 59.9%.

[All seven models and failure cases](RESULTS.md) · [All 77 model–condition combinations (CSV)](results/summary.csv)

## How the gate works

![Separate 1D CNNs encode acceleration and angular velocity. A masked gate weights the two representations before six-class prediction.](figures/architecture.png)

The gate receives both feature vectors and two availability flags. It predicts two weights that sum to one. Average accelerometer weight fell from 0.621 on clean windows to 0.313 under strong accelerometer noise, but rose slightly to 0.631 when half of the accelerometer window was missing. The response depended on the type of degradation.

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
