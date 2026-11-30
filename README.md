# Network Anomaly Detection

> **Note:** This is an independent implementation on a public dataset. It is not the code or data from the N+One internship.

Machine-learning pipeline that flags malicious network connections, comparing a supervised Random Forest with an unsupervised Isolation Forest on the NSL-KDD benchmark.

## Problem statement
Intrusions must be detected from connection records. Labelled attacks are not always available, so both supervised and unsupervised approaches are compared.

## Objectives
- Load and encode NSL-KDD records.
- Train a supervised attack classifier.
- Train an anomaly detector on normal traffic only.
- Report precision, recall, F1, ROC-AUC and the confusion matrix on the official test split.

## Technologies used
Python, pandas, scikit-learn, joblib, matplotlib, pytest

## System architecture
```
NSL-KDD CSV ─► loader (binary target) ─► ColumnTransformer (StandardScaler + OneHot)
                                         ├─► RandomForest (supervised)
                                         └─► IsolationForest (fit on normal only)
                                                     └─► metrics.json + saved models
```

## Implementation methodology
The pre-processing is part of each scikit-learn `Pipeline`, so it is fitted on training data only (no leakage). Official `KDDTrain+` / `KDDTest+` splits are used. A synthetic generator exists only for smoke tests and its numbers are not a result.

## Algorithms explained
- **Random Forest** (200 trees, balanced class weights).
- **Isolation Forest** trained on normal traffic; the anomaly score is the negated `decision_function`.
- Metrics: precision, recall, F1, ROC-AUC, confusion matrix.

## Installation guide
```bash
git clone https://github.com/Bouafi-hamza1/network-anomaly-detection.git
cd network-anomaly-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `KDDTrain+.txt` and `KDDTest+.txt` (NSL-KDD, University of New Brunswick CIC) into `data/` — see `data/README.md`.

## How to run
```bash
python train.py --train data/KDDTrain+.txt --test data/KDDTest+.txt   # writes reports/metrics.json
python train.py --synthetic                                            # smoke test only
python predict.py flows.csv
```

Run the tests with `python -m pytest -q`.

## Results and evaluation
4 tests pass (schema, both pipelines on synthetic data, loader validation). **No NSL-KDD benchmark results are published here yet**: run `train.py` and paste the numbers from `reports/metrics.json`.

## Future improvements
Multi-class attack families, feature selection, gradient boosting, drift monitoring, streaming inference.
