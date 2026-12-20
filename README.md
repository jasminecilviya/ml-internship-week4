# Week 4 — Baseline Model and Improvements

**YUVA Machine Learning Winter Internship · Week 4 submission**

Train a model on the data prepared in Week 2, improve it with two different methods, and compare the results on a test set the models never saw.

| | |
|---|---|
| **Dataset** | Titanic — 891 passengers, 5 selected features ([CSV](data/titanic.csv)) |
| **Target** | `Survived` — 0 / 1 (38.4% survived) |
| **Split** | 712 training rows / 179 test rows, stratified, `random_state=42` |
| **Notebook** | [`notebooks/ML_Internship_Week4.ipynb`](notebooks/ML_Internship_Week4.ipynb) — executed, outputs included |
| **Report** | [`report/Week4_Model_Improvement_Report.pdf`](report/Week4_Model_Improvement_Report.pdf) · [`.docx`](report/Week4_Model_Improvement_Report.docx) |
| **Colab** | [Open in Google Colab](https://colab.research.google.com/drive/1GZjzjsJTes5EbHu0FuhGInBs38ZaEJl5?usp=sharing) |

---

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.7933 | 0.7581 | 0.6812 | 0.7176 |
| Random Forest (baseline, 100 trees) | 0.7933 | 0.7581 | 0.6812 | 0.7176 |
| **Random Forest (tuned, GridSearchCV)** | **0.8156** | **0.8103** | 0.6812 | **0.7402** |
| Random Forest (tuned + `FamilySize`) | 0.8101 | 0.7869 | **0.6957** | 0.7385 |

Both baseline models land on the same score sheet — same confusion matrix (95 / 15 / 22 / 47) — while disagreeing on **28 of the 179** test rows. Identical aggregate metrics, completely different mistakes.

Two improvement methods, each measured against that baseline:

1. **Hyperparameter tuning** — `GridSearchCV`, 5-fold, scored on F1, 16 candidate configurations × 5 folds = 80 fits on the training data only.
   Best: `max_depth=10`, `min_samples_leaf=2`, `min_samples_split=2`, `n_estimators=100` → CV F1 **0.736**.
   Test: **+2.2 pp accuracy, +2.3 pp F1** — the entire gain came from precision (false alarms 15 → 11), while recall stayed flat.
2. **Feature engineering** — `FamilySize = SibSp + Parch + 1`, with its own preprocessing pipeline and the tuned hyperparameters held fixed so only the feature changes.
   Test: **+1.7 pp accuracy, +2.1 pp F1**, and the best recall of any model (0.6957 — one extra survivor found).

On 179 test rows one passenger is worth 0.56 pp, so the two improved models are effectively tied. The honest read is that both methods help by a similar modest amount, and neither fixes the real weakness: **22 of 69 survivors are still missed**.

## What the model relies on

![Feature importance from the tuned Random Forest](figures/05_feature_importance.png)

| Feature | Importance |
|---|---|
| `Age` | 0.290 |
| `Sex_female` | 0.232 |
| `Sex_male` | 0.220 |
| `Pclass` | 0.157 |
| `SibSp` | 0.058 |
| `Parch` | 0.044 |

The one-hot encoder split sex into two columns, so its real importance is **0.451** — clearly the top signal, ahead of Age. Note the contrast with the Week 2 averages, where Age looked weak: on its own it is, but in combination with sex and class the trees use it heavily.

## Notebook outputs

![Tuning results and final comparison](figures/06_output_tuning_and_comparison.png)

| Survival rate by class | Survival rate by gender |
|---|---|
| ![](figures/01_survival_by_passenger_class.png) | ![](figures/02_survival_by_gender.png) |

| Age distribution by survival | Siblings/spouses by survival |
|---|---|
| ![](figures/03_age_distribution_by_survival.png) | ![](figures/04_siblings_spouses_by_survival.png) |

## Repository layout

```
ml-internship-week4/
├── notebooks/
│   ├── ML_Internship_Week4.ipynb      # baseline → tuning → feature engineering → comparison
│   └── code_listing.txt               # the modelling code, as used in the report appendix
├── report/
│   ├── Week4_Model_Improvement_Report.docx
│   └── Week4_Model_Improvement_Report.pdf
├── figures/                           # plots and outputs, extracted from the notebook
├── data/
│   └── titanic.csv                    # committed so the notebook runs offline
├── requirements.txt
└── README.md
```

## Run it

```bash
git clone https://github.com/jasminecilviya/ml-internship-week4.git
cd ml-internship-week4
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/ML_Internship_Week4.ipynb
```

The notebook was written in Colab and uses `display()`, which needs IPython — fine in Jupyter; outside IPython, replace those calls with `print()`. Everything is seeded with `random_state=42`, so the split, the grid search winner and every score reproduce exactly.

## Limitations and next steps

- **Recall is stuck at 0.68.** Every forest misses 22 of 69 survivors. `class_weight="balanced"`, threshold tuning or resampling is the next real improvement — accuracy is not the right target for this problem.
- **179 test rows is a small sample.** Differences of one or two passengers decide the ranking; repeated stratified cross-validation would give a steadier comparison than one hold-out.
- **The models are not persisted.** The notebook keeps them in memory; `joblib.dump` on the tuned pipeline would let later weeks reuse it instead of refitting.
- **Still unused:** `Fare`, `Embarked`, a `Title` extracted from `Name`, and group-wise Age imputation (by `Sex` × `Pclass`) instead of one global median.

---

**Author:** Jasmine Cilviya J · YUVA Machine Learning Winter Internship, Week 4
