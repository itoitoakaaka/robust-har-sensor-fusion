# Review of the original prototype

| Component | Original behavior | Published experiment |
|---|---|---|
| Input | Read total acceleration and angular velocity from the official archive or an extracted directory. | Retained the six signal channels, recorded the official outer archive’s SHA-256, and checked shapes, finite values, and class coverage. |
| Leakage prevention | Preserved the official test split, held out validation participants with GroupShuffleSplit, and fit the scaler on training data. | Preserved these safeguards and saved the participant IDs and window counts for each partition. |
| Random seeds | A single seed changed the participant split, initialization, and evaluation perturbations together. | Fixed the split at seed 42. Varied initialization and batch order over three fits. Shared three separate test perturbation draws across models. |
| Training augmentation | Robust architectures used the same corruption distribution. Model initialization and augmentation drew on shared random state. | Assigned a separate random generator to augmentation so matched augmented models received the same inputs at a given seed. |
| Single-sensor controls | Constructed both encoders and a gate, then masked out one encoder’s output. | Constructed only the encoder used. Retained the constant predictions obtained when its sole input was missing. Used clean training for these controls. |
| Architectural comparison | Concatenation and gated addition differed in both representation and weighting. | Added an equal-weight model with the same 32-dimensional sum and classifier as the gate. Recorded parameter counts. |
| Weights | Reported mask-derived values alongside learned weights. | Reported weights for learned gates. Documented that full-absence weights are fixed by the mask. |
| Estimates | Reported window-level means per seed and selected conditions in the overview figure. | Published all 77 model–condition combinations, activity and participant summaries, window predictions, clean-relative losses, and paired participant-bootstrap intervals. |
| Reproducibility | Recorded the stopping epoch; checkpoints and predictions were not saved. | Saved selected and final epoch numbers, validation histories, fitted parameters, and held-out predictions for CPU reanalysis. |
| Dataset evaluation | The original README documented a synthetic smoke test. | Retrieved the official dataset and evaluated the models on its held-out participants. Synthetic checks are excluded from the reported estimates. |

The experiment used a shared budget of 15 epochs (the prototype default was 25) and a common validation objective for fusion models. Eight of 21 fits selected the last available epoch. Performance after longer training remains an open question.
