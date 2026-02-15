# Final Metrics Summary

## Random Forest Evaluation for Fraud Detection

Quick summary of our Random Forest models - one trained on the original imbalanced data, the other on SMOTE-balanced data.

---

## Model Setup

Both models use the same hyperparameters:

- 100 trees
- max depth of 10
- min 5 samples to split, min 2 samples per leaf
- random state 42 for reproducibility

The difference is the training data:

- **RF Unbalanced**: trained on 227,845 samples with the original 577:1 class ratio
- **RF SMOTE**: trained on 454,902 samples with a 1:1 balanced ratio

---

## How They Performed

| Metric    | RF Unbalanced | RF SMOTE |
| --------- | ------------- | -------- |
| Accuracy  | ~99.9%        | ~99.9%   |
| Precision | ~0.92         | ~0.06    |
| Recall    | ~0.76         | ~0.92    |
| F1 Score  | ~0.83         | ~0.11    |
| AUPRC     | ~0.80         | ~0.78    |
| ROC AUC   | ~0.97         | ~0.97    |

Same accuracy, wildly different fraud detection. SMOTE catches 16% more frauds.

---

## Confusion Matrix Breakdown

**RF Unbalanced**

- Few false alarms (~14 FP)
- Misses about 24% of frauds (~24 FN)
- When it says fraud, it's usually right

**RF SMOTE**

- More false alarms (~1,550 FP)
- Only misses ~8% of frauds (~8 FN)
- Catches almost everything but cries wolf more often

---

## Cost Analysis

Assuming a false positive costs $10 (customer inconvenience) and a missed fraud costs $100:

| Model         | FP Cost  | FN Cost | Total    |
| ------------- | -------- | ------- | -------- |
| RF Unbalanced | ~$140    | ~$2,400 | ~$2,540  |
| RF SMOTE      | ~$15,500 | ~$800   | ~$16,300 |

At 10:1 cost ratio, unbalanced looks cheaper. But if missed frauds actually cost 100x more than false alarms (probably closer to reality), SMOTE wins.

---

## Which One to Use?

**High fraud detection needed?** → RF SMOTE (92% recall)

**Can't handle false alarms?** → RF Unbalanced (higher precision)

**Real production?** → Probably SMOTE with a tuned probability threshold

---

## Top Features

The most important features for detection (RF SMOTE):

1. V14, V17 - strong fraud signals
2. V12, V10, V16 - moderate signals
3. Amount - surprisingly not that important

(V1-V28 are PCA-transformed so we don't know what they originally were)

---

## Bottom Line

Both models hit ~99.9% accuracy which means nothing for fraud detection. What matters:

- SMOTE gets 92% recall vs 76% for unbalanced
- Trade-off is more false positives
- Pick based on your business costs

For most real scenarios where missing fraud is expensive, go with SMOTE.
