# Statistical Learning Theory Project A.Y. 2026/2027

This repository contains the project developed for the **Statistical Learning Theory** course (A.Y. 2026/2027) – University of Pavia.

The goal of the project is **binary gender classification** on a student dataset using anthropometric measurements (`Height_cm`, `Weight_kg`) and four exam marks (`Analysis_1A`, `Analysis_2B`, `Geometry_Algebra`, `Physics_1A`), comparing **Logistic Regression**, **Linear SVC**, and **Random Forest** across progressively richer feature sets under a shared 5-Fold Stratified Cross-Validation scheme.

## Repository Structure

### `data analysis`
Contains scripts for exploratory data analysis:
- `data_exploration.m`: class distribution, single-feature scatter plots, sex-colored pairwise scatter matrix, correlation heatmap, marginal histograms and boxplots by sex

### `classifiers`
Contains the classification experiments and evaluation pipelines (ROC curves, AUC metrics, decision boundaries, confusion matrices, and hyperparameter tuning):
- `single_feature_classification.m`: single-feature baselines, ROC comparisons, and 1D decision boundaries.
- `height_weight_classification.m`: 2D anthropometric baseline (`Height_cm` + `Weight_kg`), decision boundaries, confusion matrices, and 1D (`Weight_kg`) vs. 2D ROC comparison.
- `marks_classification.m`: classification using only the four exam marks and overfitting gap analysis.
- `all_classification.m`: full 6-feature models with 5-Fold CV hyperparameter tuning (`1 - AUC`), untuned vs. tuned 2x2 ROC grids, comparison against the 2D baseline, and summary table generation.

---

## Final Classifier and Methodology Notes

- **Selected final model:** Tuned **Random Forest** on all 6 features (`MinLeafSize = 15`, CV AUC = `0.970`), closely followed by tuned **Ridge Logistic Regression** (λ = 0.06, CV AUC = `0.966`) and tuned **Linear SVC** (C = 0.056, CV AUC = `0.966`).
- **Leakage control:** Feature standardization is fitted inside each training fold when evaluating CV scores; hyperparameter selection is performed on the shared 5-Fold Stratified CV partition without nested CV (noting potential mild selection optimism).

---

## Test / CV Performance Summary (AUC)

| Feature Set | Logistic Regression (Train / CV) | Linear SVC (Train / CV) | Random Forest (Train / CV) |
| :--- | :---: | :---: | :---: |
| Weight (kg) | 0.946 / 0.936 | 0.946 / 0.938 | 0.974 / 0.905 |
| Height (cm) | 0.938 / 0.924 | 0.938 / 0.928 | 0.961 / 0.897 |
| Analysis 1A | 0.567 / 0.544 | 0.402 / 0.527 | 0.748 / 0.622 |
| Analysis 2B | 0.531 / 0.504 | 0.644 / 0.493 | 0.765 / 0.625 |
| Geometry Algebra | 0.676 / 0.665 | 0.562 / 0.505 | 0.742 / 0.585 |
| Physics 1A | 0.570 / 0.531 | 0.527 / 0.497 | 0.669 / 0.422 |
| Height + Weight | 0.973 / 0.953 | 0.971 / 0.962 | 0.987 / 0.963 |
| 4 Exam Marks | 0.711 / 0.658 | 0.715 / 0.609 | 0.950 / 0.622 |
| All 6 Features (no tune) | 0.978 / 0.931 | 0.973 / 0.940 | 0.993 / 0.959 |
| **All 6 Features (tuned)** | 0.977 / **0.966** | 0.975 / **0.966** | 0.985 / **0.970** |

## Requirements

- MATLAB with:
  - Statistics and Machine Learning Toolbox

---

## Author

**Mirko Bocciarelli** (604983)  
University of Pavia  
Department of Electrical, Computer and Biomedical Engineering

---

## License

This project is distributed under the license specified in the `LICENSE` file.
```[cite: 1, 2, 10, 11, 12, 19, 20, 24, 25, 30, 32, 34, 38, 75]
