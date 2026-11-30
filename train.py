"""Train + evaluate. Example:
  python train.py --train data/KDDTrain+.txt --test data/KDDTest+.txt
  python train.py --synthetic          # smoke test only, results are NOT meaningful
"""
import argparse
import json
from pathlib import Path

import joblib

from anomaly.data import load_nsl_kdd, synthetic_traffic
from anomaly.model import eval_supervised, eval_unsupervised, supervised, unsupervised


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train"); ap.add_argument("--test")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    if a.synthetic:
        tr, te = synthetic_traffic(4000, seed=1), synthetic_traffic(1500, seed=2)
    elif a.train and a.test:
        tr, te = load_nsl_kdd(a.train), load_nsl_kdd(a.test)
    else:
        ap.error("provide --train and --test (NSL-KDD) or --synthetic")
    Xtr, ytr = tr.drop(columns="is_attack"), tr["is_attack"]
    Xte, yte = te.drop(columns="is_attack"), te["is_attack"]

    sup = supervised().fit(Xtr, ytr)
    iso = unsupervised(contamination=max(0.01, float(ytr.mean()))).fit(Xtr[ytr == 0], None)
    report = {"dataset": "synthetic (smoke test)" if a.synthetic else "NSL-KDD",
              "random_forest": eval_supervised(sup, Xte, yte),
              "isolation_forest": eval_unsupervised(iso, Xte, yte)}
    out = Path(a.out); out.mkdir(exist_ok=True); Path("models").mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    joblib.dump(sup, "models/random_forest.joblib")
    joblib.dump(iso, "models/isolation_forest.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
