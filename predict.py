"""Score a CSV of flows (same columns as NSL-KDD features) with the saved supervised model."""
import sys

import joblib
import pandas as pd

model = joblib.load("models/random_forest.joblib")
df = pd.read_csv(sys.argv[1])
df["attack_probability"] = model.predict_proba(df)[:, 1]
print(df[["attack_probability"]].describe())
