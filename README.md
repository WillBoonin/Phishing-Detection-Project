# Phishing Website Detection: PyTorch Neural Network (Student 3)

DS 4021 Machine Learning, Final Project, Individual Component

**Student:** Will Boonin (Student 3)
**Group:** Griff Berry (Student 1), Huda Mohmand (Student 2), Will Boonin (Student 3)
**Assigned model:** one feed-forward neural network (multilayer perceptron) implemented, trained and used for prediction in **PyTorch**
**Group repository:** https://github.com/GriffBerry/phishing-detection-ds4021 (the same notebook is in its `NOTEBOOKS/` folder)

## Research question (group)

Using all 87 features, with a feature selection step built into each model's pipeline, which classifier (penalized logistic regression, support vector machine, random forest, gradient boosting or neural network) most accurately detects phishing websites, and what features do they select?

This repository holds my part: the neural network.

## How to run

```bash
git clone https://github.com/WillBoonin/MachineLearningFinal.git
cd MachineLearningFinal
pip install -r requirements.txt
jupyter notebook NOTEBOOKS/Student3_NeuralNet_Boonin.ipynb   # then Run All
```

The notebook finds `Data/phishing_train.csv` automatically (if it is opened on its own, e.g. in Google Colab, it downloads the same file from the group repository). A full run takes about 15–30 minutes on a laptop CPU, most of it in the hyperparameter search (96 settings × 5 folds). All random seeds are fixed (`42`), so results are reproducible.

## Folder map

```
MachineLearningFinal/
├── README.md
├── requirements.txt
├── make_split.py                          # recreates the group's 80/20 split from the original data
├── Data/
│   ├── phishing_train.csv                 # 80% training set: the only data used in the notebook
│   └── phishing_reporting.csv             # 20% reporting set: NOT used (kept for the group's final evaluation)
├── NOTEBOOKS/
│   └── Student3_NeuralNet_Boonin.ipynb    # my notebook (submitted to Canvas)
└── OUTPUT/
    ├── student3_*.png / *.csv             # figures and tables saved by my notebook
    ├── student1_cv_summary.csv            # teammates' CV results, copied from the group repo,
    └── student2_best_models.csv           #   used only for the comparison table in Section 8
```

## Methods in brief

- **Data:** `Data/phishing_train.csv` (9,144 websites, 87 features, balanced classes); `url` dropped; `status` → phishing = 1.
- **Cross-validation:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)`, the same folds as the rest of the group.
- **Preprocessing inside every fold (no leakage):** `VarianceThreshold` → `SelectKBest(f_classif, k)` → `StandardScaler`, fitted on the training part of each fold only.
- **Network (PyTorch):** `[Linear → ReLU → Dropout] × layers → Linear` (one logit), `BCEWithLogitsLoss`, `AdamW`, mini-batches of 128, early stopping (patience 15) on an inner 10% split of each training fold, best weights restored.
- **Tuned by grid search (96 combinations):** k ∈ {20, 40, 60, all}, hidden layers ∈ {(64), (128, 64), (256, 128, 64)}, dropout ∈ {0, 0.3}, learning rate ∈ {0.001, 0.003}, weight decay ∈ {0, 0.001}. Selected by highest mean CV accuracy.
- **Metrics:** accuracy (main), ROC AUC, F1, precision, recall, recall at 5% false-positive rate, confusion matrix, ROC curve; permutation importance for feature use.

## Results

Selected network: hidden layers (128, 64), dropout 0.3, learning rate 0.003, weight decay 0.001, all 81 usable features.

| Model (same 5 CV folds) | Student | CV accuracy | ROC AUC | F1 |
|---|---|---|---|---|
| Gradient boosting | 2 | 0.9677 ± 0.0052 | 0.9939 | 0.9677 |
| Random forest | 2 | 0.9649 ± 0.0061 | 0.9931 | 0.9648 |
| SVM | 1 | 0.9604 ± 0.0074 | 0.9912 | 0.9603 |
| **Neural network (PyTorch)** | **3** | **0.9603 ± 0.0056** | **0.9900** | **0.9604** |
| Logistic regression | 1 | 0.9478 ± 0.0079 | 0.9861 | 0.9477 |

The network catches about 96.6% of phishing sites at a 5% false-positive rate. Its most important features (permutation importance) are `page_rank`, `google_index`, `nb_www`, `phish_hints` and `nb_hyphens`. Keeping all features worked better than selecting fewer.

## Data source

A. Hannousse and S. Yahiouche, *Web page phishing detection*, Mendeley Data, v3 (2021), doi: [10.17632/c2gw7fy2j4.3](https://doi.org/10.17632/c2gw7fy2j4.3), file `dataset_B_05_2020.csv` (collected May 2020). The split was created by the group with `make_split.py` (stratified 80/20, `random_state=42`).
