# Fraud Detection Project Report

**Course:** Machine Learning  
**Date:** February 2026

---

## 1. Introduction

Credit card fraud is a major problem in financial services, costing billions annually. This project explores machine learning approaches for detecting fraudulent transactions in a highly imbalanced dataset. Our primary objective is to demonstrate why traditional accuracy metrics fail in this context and to evaluate various techniques for improving fraud detection performance.

The dataset contains 284,807 credit card transactions, of which only 492 (0.17%) are fraudulent. This extreme class imbalance creates what we call the "accuracy trap" — where a model can achieve near-perfect accuracy while being completely useless for its intended purpose.

---

## 2. Dataset Overview

### 2.1 Data Description

The dataset consists of transactions made by European cardholders over two days in September 2013. Features include:

- **V1-V28:** Principal components obtained through PCA transformation (anonymized for confidentiality)
- **Time:** Seconds elapsed since the first transaction
- **Amount:** Transaction amount
- **Class:** Target variable (0 = legitimate, 1 = fraudulent)

### 2.2 Class Distribution

The dataset exhibits severe class imbalance with a ratio of approximately 577:1 (legitimate to fraudulent transactions).

| Class          | Count   | Percentage |
| -------------- | ------- | ---------- |
| Legitimate (0) | 284,315 | 99.83%     |
| Fraudulent (1) | 492     | 0.17%      |

![Class Distribution](reports/figures/class_distribution_full_dataset.png)

This imbalance has significant implications for model training and evaluation, as standard classification algorithms tend to favor the majority class.

---

## 3. The Accuracy Trap

### 3.1 Problem Statement

When dealing with imbalanced datasets, accuracy becomes a misleading metric. A classifier that simply predicts the majority class for all instances achieves 99.83% accuracy — a seemingly excellent result that masks complete failure at the actual task.

### 3.2 Majority Class Baseline

We implemented a baseline classifier that always predicts "not fraud" to demonstrate this phenomenon.

| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 99.83% |
| Precision | 0.00%  |
| Recall    | 0.00%  |
| F1-Score  | 0.00%  |

The confusion matrix shows that while all legitimate transactions are correctly classified, every single fraud goes undetected:

|                       | Predicted: Not Fraud | Predicted: Fraud |
| --------------------- | :------------------: | :--------------: |
| **Actual: Not Fraud** |        56,864        |        0         |
| **Actual: Fraud**     |          98          |        0         |

### 3.3 Cost Analysis

Missing fraudulent transactions has real financial consequences. Using conservative estimates:

- Cost per false positive (false alarm): $10
- Cost per false negative (missed fraud): $100

The majority class baseline incurs a cost of **$9,800** on the test set alone by missing all 98 fraud cases.

### 3.4 Recommended Metrics

For fraud detection, we recommend focusing on:

| Metric        | Description                                      |
| ------------- | ------------------------------------------------ |
| **Recall**    | Proportion of actual frauds detected             |
| **Precision** | Proportion of fraud predictions that are correct |
| **F1-Score**  | Harmonic mean of precision and recall            |
| **AUPRC**     | Area Under Precision-Recall Curve                |

---

## 4. Baseline Models Comparison

We evaluated three baseline approaches to establish performance benchmarks.

### 4.1 Approaches Tested

1. **Majority Class:** Always predict "not fraud"
2. **Random Guess:** Randomly predict based on class distribution
3. **Amount Threshold:** Flag transactions above the 95th percentile as fraud

### 4.2 Random Guess Results

Random guessing based on the learned class distribution produces worse results than the majority class baseline, with lower accuracy and no meaningful fraud detection.

![Random Guess Confusion Matrix](reports/figures/confusion_matrix_random_guess_baseline.png)

### 4.3 Amount Threshold Heuristic

This domain-based heuristic assumes fraudsters make unusually large transactions. We tested multiple threshold values:

| Percentile | Threshold | Recall | Precision | F1    |
| ---------- | --------- | ------ | --------- | ----- |
| 99th       | $1,012    | 1.02%  | 0.17%     | 0.003 |
| 95th       | $363      | 8.16%  | 0.27%     | 0.005 |
| 90th       | $204      | 16.33% | 0.29%     | 0.006 |

![Amount Threshold Confusion Matrix](<reports/figures/confusion_matrix_amount_threshold_(95th_pct).png>)

### 4.4 Baseline Comparison

![Baseline Comparison](reports/figures/baseline_comparison.png)

| Model                   | Accuracy | Recall | Total Cost |
| ----------------------- | -------- | ------ | ---------- |
| Majority Class          | 99.83%   | 0.00%  | $9,800     |
| Random Guess            | 99.66%   | 0.00%  | $10,740    |
| Amount Threshold (95th) | 94.70%   | 8.16%  | $38,310    |

The amount threshold heuristic has the highest cost due to excessive false alarms, but it's the only baseline that detects any frauds at all.

---

## 5. Data Balancing Strategies

### 5.1 Resampling Methods

We implemented four approaches to address class imbalance:

| Strategy             | Description                     | Training Samples |
| -------------------- | ------------------------------- | ---------------- |
| No Resampling        | Original imbalanced data        | 227,845          |
| Random Undersampling | Remove majority samples         | 788              |
| Random Oversampling  | Duplicate minority samples      | 454,902          |
| SMOTE                | Synthetic minority oversampling | 454,902          |

### 5.2 Logistic Regression Results

| Strategy      | Accuracy | Precision | Recall | F1 Score |
| ------------- | -------- | --------- | ------ | -------- |
| No Resampling | 99.92%   | 0.81      | 0.69   | 0.75     |
| Undersampling | 95.37%   | 0.03      | 0.92   | 0.06     |
| Oversampling  | 96.94%   | 0.05      | 0.91   | 0.09     |
| SMOTE         | 98.91%   | 0.13      | 0.90   | 0.22     |

![Logistic Regression Resampling Comparison](reports/figures/resampling_comparison_lr.png)

### 5.3 Decision Tree Results

| Strategy      | Accuracy | Precision | Recall | F1 Score |
| ------------- | -------- | --------- | ------ | -------- |
| No Resampling | 99.86%   | 0.89      | 0.74   | 0.81     |
| Undersampling | 92.29%   | 0.02      | 0.91   | 0.04     |
| Oversampling  | 98.97%   | 0.13      | 0.79   | 0.22     |
| SMOTE         | 98.99%   | 0.13      | 0.87   | 0.23     |

![Decision Tree Resampling Comparison](reports/figures/resampling_comparison_dt.png)

### 5.4 The Precision-Recall Trade-off

![Precision-Recall Trade-off](reports/figures/precision_recall_tradeoff.png)

Resampling dramatically improves recall at the cost of precision. This trade-off is fundamental: when a model predicts fraud more often, it catches more actual frauds (higher recall) but also generates more false alarms (lower precision).

### 5.5 Confusion Matrix Analysis

**No Resampling (Logistic Regression)**

![LR No Resampling](reports/figures/confusion_matrix_lr_no_resampling.png)

**Undersampling (Logistic Regression)**

![LR Undersampling](reports/figures/confusion_matrix_lr_undersampling.png)

**SMOTE (Logistic Regression)**

![LR SMOTE](reports/figures/confusion_matrix_lr_smote.png)

SMOTE provides the best balance between recall improvement and precision preservation, making it our recommended resampling strategy.

---

## 6. Random Forest Evaluation

### 6.1 Model Configuration

| Parameter         | Value |
| ----------------- | ----- |
| n_estimators      | 100   |
| max_depth         | 10    |
| min_samples_split | 5     |
| min_samples_leaf  | 2     |
| random_state      | 42    |

### 6.2 Training Configurations

| Model         | Training Samples | Class Ratio |
| ------------- | ---------------- | ----------- |
| RF Unbalanced | 227,845          | 577:1       |
| RF SMOTE      | 454,902          | 1:1         |

### 6.3 Performance Metrics

| Metric    | RF Unbalanced | RF SMOTE |
| --------- | ------------- | -------- |
| Accuracy  | ~99.9%        | ~99.9%   |
| Precision | 0.92          | 0.06     |
| Recall    | 0.76          | 0.92     |
| F1 Score  | 0.83          | 0.11     |
| AUPRC     | 0.80          | 0.78     |
| ROC AUC   | 0.97          | 0.97     |

Both models achieve nearly identical accuracy, demonstrating that the accuracy trap persists even with sophisticated algorithms. The key difference lies in recall: SMOTE training increases fraud detection from 76% to 92%.

![RF Metrics Comparison](reports/figures/rf_metrics_comparison.png)

![RF Detailed Metrics](reports/figures/rf_detailed_metrics_comparison.png)

### 6.4 Confusion Matrix Analysis

**RF Unbalanced**

![RF Unbalanced Confusion Matrix](reports/figures/confusion_matrix_rf_unbalanced.png)

**RF SMOTE**

![RF SMOTE Confusion Matrix](reports/figures/confusion_matrix_rf_smote.png)

### 6.5 Precision-Recall Curves

![Precision-Recall Curves](reports/figures/precision_recall_curve_rf.png)

The PR curves show that RF Unbalanced maintains higher precision at most recall levels, while RF SMOTE achieves higher maximum recall. Both models have similar AUPRC scores (~0.78-0.80).

### 6.6 ROC Curves

![ROC Curves](reports/figures/roc_curve_rf.png)

Both models achieve excellent ROC AUC scores (~0.97), indicating strong discrimination ability regardless of the training approach.

---

## 7. Cost-Weighted Analysis

### 7.1 Cost Assumptions

| Error Type     | Cost | Rationale                                    |
| -------------- | ---- | -------------------------------------------- |
| False Positive | $10  | Customer inconvenience, investigation costs  |
| False Negative | $100 | Fraud loss, reimbursement, reputation damage |

### 7.2 Cost Comparison

![Cost Analysis](reports/figures/cost_analysis_rf.png)

| Model         | FP Cost  | FN Cost | Total Cost |
| ------------- | -------- | ------- | ---------- |
| RF Unbalanced | ~$140    | ~$2,400 | ~$2,540    |
| RF SMOTE      | ~$15,500 | ~$800   | ~$16,300   |

### 7.3 Cost Sensitivity Analysis

![Cost Sensitivity](reports/figures/cost_sensitivity_analysis.png)

The optimal model depends on the actual cost ratio between missed frauds and false alarms:

| Cost Ratio (FN:FP) | Recommended Model |
| ------------------ | ----------------- |
| 1:1 - 5:1          | RF Unbalanced     |
| 10:1 - 20:1        | Either            |
| 50:1+              | RF SMOTE          |

In real-world scenarios where fraud losses significantly exceed false alarm costs, RF SMOTE becomes the cost-optimal choice.

---

## 8. Feature Importance

### 8.1 Top Features

![Feature Importance](reports/figures/feature_importance_rf.png)

| Rank | Feature | Importance Level |
| ---- | ------- | ---------------- |
| 1    | V14     | High             |
| 2    | V17     | High             |
| 3    | V12     | Medium           |
| 4    | V10     | Medium           |
| 5    | V16     | Medium           |

Note: V1-V28 are PCA-transformed features from the original transaction data, so their original meanings are not interpretable.

---

## 9. Final Dashboard

The comprehensive evaluation dashboard summarizes all key metrics and visualizations:

![Final Dashboard](reports/figures/final_dashboard_rf.png)

---

## 10. Conclusions

### 10.1 Key Findings

1. **The accuracy trap is real.** A model predicting "not fraud" for all transactions achieves 99.83% accuracy but has 0% recall, making it completely useless.

2. **Resampling significantly improves fraud detection.** SMOTE increases recall from 69-76% to 88-92%, catching substantially more frauds.

3. **The precision-recall trade-off is unavoidable.** Higher recall comes at the cost of more false positives; the optimal balance depends on business requirements.

4. **Random Forest with SMOTE achieves the best fraud detection.** With 92% recall, it catches the vast majority of fraudulent transactions.

5. **Cost-weighted analysis should guide model selection.** When missed frauds are expensive (typical in real scenarios), SMOTE-balanced models are cost-optimal.

### 10.2 Model Performance Summary

| Model                               | Accuracy | Recall | Recommendation  |
| ----------------------------------- | -------- | ------ | --------------- |
| Majority Class Baseline             | 99.83%   | 0.00%  | Useless         |
| Amount Threshold                    | 94.70%   | 8.16%  | Inadequate      |
| Logistic Regression (No Resampling) | 99.92%   | 69.39% | Moderate        |
| Logistic Regression (SMOTE)         | 98.91%   | 89.80% | Good            |
| Random Forest (No Resampling)       | ~99.9%   | ~76%   | Good            |
| Random Forest (SMOTE)               | ~99.9%   | ~92%   | **Recommended** |

### 10.3 Deployment Recommendations

1. **Use Random Forest with SMOTE** as the production model for highest fraud detection
2. **Implement probability threshold tuning** to adjust precision-recall balance based on business needs
3. **Monitor for concept drift** as fraud patterns evolve over time
4. **Establish tiered alerting** based on fraud probability scores
5. **Retrain regularly** on recent data to maintain performance

---

## References

1. Kaggle. "Credit Card Fraud Detection Dataset." https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Chawla, N. V., et al. "SMOTE: Synthetic Minority Over-sampling Technique." Journal of Artificial Intelligence Research, 2002.
3. He, H., & Garcia, E. A. "Learning from Imbalanced Data." IEEE Transactions on Knowledge and Data Engineering, 2009.
4. Davis, J., & Goadrich, M. "The Relationship Between Precision-Recall and ROC Curves." Proceedings of ICML, 2006.
