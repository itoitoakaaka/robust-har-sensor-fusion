# Experimental protocol

**Question.** Does choosing a fusion weight for each window improve six-class activity recognition when one of two waist-mounted inertial sensors degrades? We compare architecture, training augmentation, and the direction of gate changes. All 11 conditions and 7 models contribute to the results.

## Data and independence

Use the official UCI HAR v1.0 participant partition. Reserve five participants from the 21 development participants with GroupShuffleSplit (test_size=0.2, random_state=42). Retain the same validation participants for all fits. Check for disjoint sets before scaling. Fit one mean and SD per axis and sensor across the training windows and time steps. The model sees no participant ID. Standardize first, corrupt second. Zero thus denotes the training mean on an axis. The published windows have 50% overlap; windows from the same recording stay inside a single partition.

## Perturbations

| Evaluation condition | Manipulation per window | Information supplied to fusion |
|---|---|---|
| Complete | Both sensors observed | Mask [1,1] |
| Missing ACC or gyro | All 128 samples on three axes of that sensor set to zero | Missing sensor mask bit 0 |
| Partial ACC or gyro | 64 consecutive samples (1.28 s) zeroed together on all axes. Start uniform among indices 0–64 | Both bits 1, gap location undisclosed |
| Noisy ACC or gyro | Add independent zero-mean Gaussian noise of SD 0.5, 1, or 2 per standardized axis | Both bits 1, severity and sensor undisclosed |

At most one sensor is corrupted. Each noisy or partial condition uses three fixed draws (3001, 3002, 3003) on test windows. The same underlying standard-normal draw is scaled across severities. All models and fit seeds share realizations. Complete and missing conditions are deterministic and scored once per fit. Gaps and noise are injected after published windowing; overlapping windows are corrupted separately.

## Architectures and training

An encoder is Conv1d(3→16, k=7, pad=3), ReLU, max-pool(2), Conv1d(16→32, k=5, pad=2), ReLU, adaptive average pool(8), flatten and Linear(256→32), ReLU. Encoders have independent parameters. A full-missing mask zeros the corresponding embedding. Classifier hidden size is 32 with ReLU and 6 output logits.

- ACC and gyro baselines each train one encoder on complete inputs. The availability of the ignored sensor is hidden. Removing the only input gives a constant prediction from the classifier. Those cells are included for audit.
- Concat joins the two masked 32-vectors and two mask bits (66). Its MLP may respond nonlinearly to input and mask. It has no scalar fusion weights.
- Gate maps the same 66 inputs through Linear(66→32), ReLU, Linear(32→2) and a masked softmax. It joins the weighted sum (32) with the two mask bits (34). Under full absence the surviving weight is forced to 1.
- Mean uses the same sum representation and head, with equal weights across available streams. With both present each weight is 0.5. With one present its weight is 1. It omits the gate MLP.

Concat and gate each train under two regimes. Mean trains under augmentation. Augmented training independently assigns one of seven equally likely choices to each window per epoch (complete, either absent, either gapped, either noisy). For noisy windows, SD is uniform on [0,2]. The same split, shuffle and independent augmentation RNG seeds match augmented inputs across architectures. No test severities are passed to the gate. Robust-training and clean-training models have the same batch budget.

Adam (lr 0.001), cross-entropy, batch 128, up to 15 epochs, no scheduler, patience 5, minimum improvement 1e−6. Independent initializations/shuffles use seeds 42, 43, 44. Select the epoch by the unweighted mean of seven validation Macro-F1 scores (complete, both missing, both gap, both noise SD 1; fixed validation draw 2001). Unimodal baselines use complete validation only. Retain selected checkpoints. Test labels are used for evaluation. No official test score is used for fitting or checkpoint choice.

## Estimands

Each score pools the 2,947 test windows first. Macro-F1 averages the six class-specific F1 values, with zero for an undefined class. Average scores across the test corruption draws within each fit, then across three fits. For a model, loss is 100 × (own clean score − corrupted score), in percentage points (pp); a negative loss is possible. The robustness endpoint is the unweighted average over ten degraded conditions, excluding clean. This weights noise six times, full absence twice and partial loss twice. This distribution is an experimental choice, with no empirical deployment-frequency estimate.

Primary architectural contrast: augmented gate minus augmented concat. Representation control: augmented gate minus augmented mean. Training contrasts: augmented minus clean for concat and gate separately. Report all comparisons and all conditions independently of sign. Paired descriptive percentile intervals (4,000 resamples; RNG 9051) resample the nine test participants with replacement, keep all windows per sampled participant, recalculate each model's pooled six-class Macro-F1, then average draws, seeds and applicable conditions. Identical multiplicities on each side preserve pairing. Participants contributing more windows have more weight in the pooled score. Intervals condition on the training split and fitted models. We do not use them for multiplicity-adjusted significance tests. Seed SD is the sample SD of the three draw-averaged scores.

Weight analyses describe the mean model output across windows, draws and seeds. The complement of ACC weight is gyro weight. A shift should be compared with that model's own clean baseline. Availability-enforced endpoints do not measure learned reliability.
