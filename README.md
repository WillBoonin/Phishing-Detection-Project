# Phishing Website Detection with a PyTorch Neural Network

A feed-forward neural network, built in **PyTorch**, that classifies websites as phishing or legitimate from **87 URL, page-content and domain features**, trained on **11,430 real websites**. It was tuned over 96 hyperparameter settings with 5-fold cross-validation.

**Results (5-fold CV):** **96.0% accuracy**, **0.99 ROC AUC**, **0.96 F1**. At a 5% false-positive rate it catches **96.6% of phishing sites**.

**Tech:** Python, PyTorch, scikit-learn, pandas, NumPy, matplotlib

![Confusion matrix and ROC curve](OUTPUT/student3_confusion_matrix_roc.png)

## Approach

**Pipeline, refit inside every cross-validation fold so no information leaks from the validation data:**
`VarianceThreshold` → `SelectKBest(f_classif, k)` → `StandardScaler` → neural network

**Network:** `[Linear → ReLU → Dropout] × n_layers → Linear` producing one logit, trained with `BCEWithLogitsLoss` and the `AdamW` optimizer in mini-batches of 128. Training uses **early stopping** (patience 15) on an inner 10% validation split, and the best weights are restored.

**Hyperparameter search (96 combinations × 5 folds):**

| Hyperparameter | Values tried |
|---|---|
| Features kept (k) | 20, 40, 60, all |
| Hidden layers | (64), (128, 64), (256, 128, 64) |
| Dropout | 0, 0.3 |
| Learning rate | 0.001, 0.003 |
| Weight decay | 0, 0.001 |

**Selected model:** hidden layers (128, 64), dropout 0.3, learning rate 0.003, weight decay 0.001, all 81 usable features. Keeping every feature worked better than selecting fewer.

![Effect of each hyperparameter](OUTPUT/student3_hyperparameter_effects.png)

## Results

| Metric (mean ± SD over 5 folds) | Value |
|---|---|
| Accuracy | 0.960 ± 0.006 |
| ROC AUC | 0.990 ± 0.002 |
| F1 (phishing) | 0.960 ± 0.006 |
| Recall at 5% false-positive rate | 0.966 |

**Most important features** (permutation importance): `page_rank`, `google_index`, `nb_www`, `phish_hints` and `nb_hyphens`. Signals from external services (search-engine indexing and page rank) matter most, followed by the structure of the URL.

![Permutation importance](OUTPUT/student3_permutation_importance.png)

### Benchmark against other models

This project was part of a three-person team study comparing five classifiers on the same cross-validation folds. I built the neural network. Teammates built the other models.

| Model | CV accuracy | ROC AUC |
|---|---|---|
| Gradient boosting | 0.968 | 0.994 |
| Random forest | 0.965 | 0.993 |
| SVM | 0.960 | 0.991 |
| **Neural network (this repo)** | **0.960** | **0.990** |
| Logistic regression | 0.948 | 0.986 |

On this tabular data, tree ensembles came out slightly ahead, and the neural network matched the SVM. That's a common result for structured features, and the notebook discusses it.

## Data

A. Hannousse and S. Yahiouche, *Web page phishing detection*, Mendeley Data, v3 (2021), doi: [10.17632/c2gw7fy2j4.3](https://doi.org/10.17632/c2gw7fy2j4.3). The data has 11,430 websites, split evenly between phishing and legitimate, collected in May 2020.

- **URL features (56):** length, counts of special characters, suspicious words, and so on
- **Page-content features (24):** hyperlinks, forms, external resources, and so on
- **External-service features (7):** WHOIS registration, domain age, web traffic, DNS record, Google index, page rank

The data is split 80/20 with stratification (`random_state=42`). All tuning and cross-validation use only the 80% training set, and the 20% reporting set is held out. To recreate the split, run `python make_split.py`.

## Run it

```bash
git clone https://github.com/WillBoonin/phishing-website-detection.git
cd phishing-website-detection
pip install -r requirements.txt
jupyter notebook NOTEBOOKS/phishing_neural_network.ipynb   # then Run All
```

A full run takes about 15–30 minutes on a laptop CPU, mostly for the hyperparameter search. All random seeds are fixed at 42, so the results are reproducible.

## Project structure

```
phishing-website-detection/
├── README.md
├── requirements.txt
├── make_split.py                      # recreates the stratified 80/20 split
├── Data/
│   ├── phishing_train.csv             # 80% training set (used for all modeling)
│   └── phishing_reporting.csv         # 20% held-out set
├── NOTEBOOKS/
│   └── phishing_neural_network.ipynb  # full analysis: pipeline, network, tuning, results
└── OUTPUT/                            # figures and tables saved by the notebook
```

*Built for DS 4021 (Machine Learning) at the University of Virginia. Team repository: [GriffBerry/phishing-detection-ds4021](https://github.com/GriffBerry/phishing-detection-ds4021).*
