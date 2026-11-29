# Results: activity recognition under sensor degradation

[Project overview and code](README.md) · [Research report (PDF)](docs/har_research_report.pdf) · [Summary data (CSV)](results/summary.csv)

## Comparing seven model configurations

The clean condition keeps both streams intact. The degraded average gives equal weight to two full-absence conditions, two half-window gaps, and six noise conditions. Macro-F1 gives each activity equal weight. Accuracy is the proportion of correctly classified test windows. Loss is measured relative to each model’s own clean score.

| Model | Clean Macro-F1 | Degraded Macro-F1 | Degraded accuracy | Macro-F1 loss (pp) |
|---|---:|---:|---:|---:|
| Accelerometer only | 80.33% | 57.29% | 60.82% | 23.05 |
| Gyroscope only | 59.87% | 41.55% | 46.66% | 18.32 |
| Concatenation, clean training | 87.25% | 51.30% | 58.02% | 35.96 |
| Concatenation, augmented training | 86.13% | 78.80% | 79.42% | 7.34 |
| Adaptive gate, clean training | 83.58% | 57.80% | 61.97% | 25.78 |
| Adaptive gate, augmented training | 86.53% | 80.26% | 80.77% | 6.27 |
| Equal weights, augmented training | 84.55% | 77.01% | 77.66% | 7.55 |

With matched augmentation, the gate gained 1.47 percentage points over concatenation and 3.25 over equal-weight fusion on the degraded average. Concatenation trained only on clean inputs achieved the highest clean Macro-F1.

![Paired differences in Macro-F1 with participant-bootstrap intervals](figures/contrasts.png)

Points show the mean difference across ten degraded conditions. Lines show descriptive 95% intervals obtained by resampling the nine held-out participants 4,000 times. All three training seeds were evaluated on the same participants.

## Which activities became harder to identify?

Removing acceleration reduced the augmented gate’s recall for sitting from 76.6% to 24.6% and for lying down from 98.3% to 44.2%. Removing angular velocity reduced upstairs-walking recall from 85.3% to 49.0%. [Results by activity](results/by_activity.csv)

| Augmented model, Macro-F1 | Clean | Accelerometer absent | Gyroscope absent | Accelerometer gap | Gyroscope gap |
|---|---:|---:|---:|---:|---:|
| Concatenation | 86.13% | 52.45% | 74.60% | 84.88% | 80.59% |
| Equal weights | 84.55% | 52.20% | 74.21% | 84.23% | 78.68% |
| Adaptive gate | 86.53% | 56.55% | 75.52% | 85.63% | 81.86% |

## Did the gate downweight the noisy sensor?

![Mean weight of the perturbed sensor versus noise intensity for gates trained with and without augmentation](figures/gate_weights.png)

Blue denotes augmented training; the dashed line denotes clean training. When accelerometer noise reached twice the training SD of each axis, mean accelerometer weight fell from 0.621 to 0.313 in the augmented gate. Perturbing the gyroscope at the same intensity reduced mean gyroscope weight from 0.379 to 0.220. The clean-trained gate increased its weight on the noisy stream for both sensors.

**What happened when we fixed the weights?** We froze each augmented gate model and replaced its window-specific weights with their clean training-set means. Under strong accelerometer noise, Macro-F1 fell from 81.43% to 52.75%. This intervention also changes the input distribution seen by the classifier. The independently trained equal-weight model provides a separate architectural comparison. [Gate intervention results](results/gate_intervention.csv)

## Scope of the findings

Full absence forces weights to zero and one through the availability mask. These endpoints reveal no learned reliability judgment. A half-window accelerometer gap produced a slight increase in its weight. These observations concern one phone model, one placement, synthetic perturbations, and nine held-out participants. Physical fault tolerance and human sensory reweighting require separate experiments.

[Macro-F1 for every condition](figures/macro_f1.png) · [Accuracy](figures/accuracy.png) · [Macro-F1 loss](figures/loss_macro_f1.png) · [Accuracy loss](figures/loss_accuracy.png) · [Participant-level results](results/by_participant.csv)
