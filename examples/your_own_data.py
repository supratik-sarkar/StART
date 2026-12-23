"""Check your own model: replace the first three steps with your data and predictions.

Run:  python examples/your_own_data.py
"""

from sklearn.linear_model import LogisticRegression

from start.demo import make_customers
from start.orchestration.pipeline import review_dataframes

data = make_customers()  # any DataFrame with a target column
train, test = data[:2800].copy(), data[2800:].copy()
features = [c for c in data if c != "target"]
model = LogisticRegression(max_iter=2000).fit(train[features], train["target"])
for part in (train, test):
    part["score"] = model.predict_proba(part[features])[:, 1]

result = review_dataframes(train, test, target_column="target", model=model)
for record in result.evidence:
    if record.status == "warn":
        print(record.test_id, "|", record.interpretation)
print(f"Full record: start_output/ledger.jsonl ({len(result.evidence)} checks)")
