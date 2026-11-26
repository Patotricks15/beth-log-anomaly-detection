# BETH Log Anomaly Detection

**Question:** Can an Isolation Forest trained only on benign Linux honeypot events flag malicious system events, without using labels for training? How does that compare with a supervised classifier?

## Data

[BETH](https://www.kaggle.com/datasets/katehighnam/beth-dataset) (`katehighnam/beth-dataset`): Linux honeypot kernel events with `sus` and `evil` labels. Train has 763k rows (evil = 0), validation 189k (evil = 0), and test 189k (84% evil, one host). See [data/README.md](data/README.md) for provenance. Raw CSVs are not committed.

Features (9, no labels, no raw timestamp, no host or args):
- Numeric kernel fields: `process_id`, `thread_id`, `parent_process_id`, `user_id`, `mount_namespace`, `event_id`, `args_num`, `return_value`.
- `event_name_freq`: frequency of the event name in benign training data (unseen names map to 0).

## Method

- **Unsupervised (primary):** Isolation Forest (200 trees) fit on benign training events. Threshold is the 99th percentile of validation scores, so it uses no labels and gives a 1% benign alert rate.
- **Supervised (baseline):** HistGradientBoosting on the same features, trained on `sus`, since `sus` is the only positive label in train. Its threshold is tuned on validation `sus`.
- Metrics are computed on the test set against `evil`.

## Results (test set, label = `evil`)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Benign alert rate |
|---|---|---|---|---|---|---|
| Isolation Forest (unsupervised, validation threshold) | 0.958 | 0.989 | 0.863 | 0.015 | 0.030 | 1.2% |
| Gradient boosting (supervised on `sus`) | 0.570 | 0.874 | 0.078 | 0.005 | 0.010 | 31.7% |

Ablation, behavioural features only (no PID, TID, or user IDs): ROC-AUC 0.902, PR-AUC 0.974.

The unsupervised model ranks events well (ROC-AUC 0.96) but its validation-chosen threshold catches only 1.5% of test attacks. The supervised model learned the rule-based `sus` flag, which does not transfer to `evil` on this host. Both findings are reported as-is.

Charts:

![Score distribution by label](reports/figures/02_score_distribution.png)

![ROC and precision-recall curves](reports/figures/03_roc_pr_curves.png)

![Unsupervised vs supervised](reports/figures/05_unsupervised_vs_supervised.png)

Other figures: [class balance](reports/figures/01_class_balance.png), [confusion matrix](reports/figures/04_confusion_matrix.png). The executed notebook is [notebooks/log_anomaly.ipynb](notebooks/log_anomaly.ipynb).

## Layout

- `src/beth_anomaly/`: `data.py` (loading, benign mask), `features.py` (features, frequency encoder), `train.py` (training, thresholds, metrics), `api.py` (FastAPI).
- `notebooks/log_anomaly.py`: jupytext source. Run `jupytext --to ipynb` then `jupyter nbconvert --to notebook --execute --inplace`.
- `models/isolation_forest.joblib`: trained bundle (model, encoder, threshold).
- `tests/`: feature leakage and encoding checks, and API contract checks.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
kaggle datasets download -d katehighnam/beth-dataset -p data/raw --unzip
.venv/bin/python -m beth_anomaly.train      # writes models/isolation_forest.joblib
.venv/bin/python -m pytest
.venv/bin/uvicorn beth_anomaly.api:app
```

The notebook sets `OMP_NUM_THREADS=1` before importing scikit-learn. On this 14-CPU container, the default thread count made HistGradientBoosting roughly 200x slower because of OpenMP oversubscription.

## API

```bash
curl -s localhost:8000/health
# {"status":"ok"}

curl -s -X POST localhost:8000/score -H 'Content-Type: application/json' \
  -d '{"process_id":381,"thread_id":7337,"parent_process_id":1,"user_id":100,"mount_namespace":4026532231,"event_id":157,"args_num":5,"return_value":0,"event_name":"prctl"}'
# {"anomaly_score":0.699,"is_anomaly":true,"threshold":0.683}
```

A missing field returns HTTP 422. The model is loaded at startup, and the service fails if `models/isolation_forest.joblib` is missing.

## Limitations

- Honeypot traffic is not representative of a production host, so the results do not transfer directly to production.
- The labels are rule-derived (`sus`) or noisy. Validation has no `evil` positives, so the threshold is chosen on the 1% benign alert rate rather than on attack labels. That choice gives low test recall (1.5%) because the test host's attacks score below the validation cutoff.
- The test split is one host, and `tsm` processes make up 79% of it, all malicious. Because 84% of test events are malicious, PR-AUC is high even for weak rankings, so read it alongside ROC-AUC.
- The Kaggle CLI reported CC0-1.0 when the dataset was downloaded. Verify the license on the Kaggle page before reuse.
