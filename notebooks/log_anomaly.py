# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # BETH Linux honeypot events: unsupervised anomaly detection
#
# **Question.** Can an Isolation Forest trained only on benign events flag malicious Linux events, and how far is that from a supervised classifier?
#
# **Data.** BETH labelled splits (`katehighnam/beth-dataset`). Labels: `evil` (malicious) and `sus` (suspicious, rule-based). Provenance is in `data/README.md`.
#
# **Label audit.** `evil` is 0 everywhere in train and validation, so only the test split has malicious events. The unsupervised threshold therefore cannot be tuned on `evil` in validation.

# %% [markdown]
# ## 1. Setup

# %%
import os

# HistGradientBoosting becomes extremely slow under OpenMP oversubscription in this container.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_curve

from beth_anomaly.data import PROJECT_ROOT, benign_mask, load_split
from beth_anomaly.features import FEATURE_COLUMNS, build_features
from beth_anomaly.train import (
    anomaly_scores,
    evaluate,
    f1_optimal_threshold,
    fit_isolation_forest,
    fit_supervised,
    train_unsupervised,
)

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

# %% [markdown]
# ## 2. Load splits

# %%
train = load_split("train")
validation = load_split("validation")
test = load_split("test")

# %% [markdown]
# ## 3. Class balance across splits

# %%
def label_group(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        np.select(
            [df["evil"] == 1, df["sus"] == 1],
            ["malicious (evil=1)", "suspicious only (sus=1, evil=0)"],
            default="benign (sus=0, evil=0)",
        ),
        index=df.index,
    )


balance = pd.concat(
    {name: label_group(df).value_counts() for name, df in [("train", train), ("validation", validation), ("test", test)]},
    axis=1,
).fillna(0).astype(int)
balance.loc["total"] = balance.sum()
balance

# %%
ax = balance.drop(index="total").T.plot(kind="bar", stacked=True, figsize=(8, 4.5), rot=0)
ax.set_ylabel("events")
ax.set_title("Label groups per split")
ax.legend(title="", fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "01_class_balance.png")
plt.show()

# %% [markdown]
# ## 4. Leakage audit
#
# Fields that could encode the label, and the reason for excluding them:
# - `sus`, `evil`: labels, never features.
# - `process_name`: one process (`tsm`) dominates the test split and is malicious in every case. Shown below.
# - `host_name`: identifies the machine; test comes from a single host.
# - `args`, `stackAddresses`: free-form and pointer-valued; not loaded.
# - `timestamp`: each split covers a different time window, so raw time encodes split membership. A single-event API also has no sequence context.

# %%
test.groupby("process_name")["evil"].agg(events="size", malicious_rate="mean").sort_values("events", ascending=False).head(5)

# %%
pd.DataFrame(
    {
        "hosts": {name: df["host_name"].nunique() for name, df in [("train", train), ("validation", validation), ("test", test)]},
        "share of events from processName 'tsm'": {
            name: (df["process_name"] == "tsm").mean().round(3) for name, df in [("train", train), ("validation", validation), ("test", test)]
        },
    }
)

# %% [markdown]
# ## 5. Feature engineering
#
# Nine features, all computed per event:
# - `process_id`, `thread_id`, `parent_process_id`, `user_id`, `mount_namespace`, `event_id`: kernel identifiers as given in the record.
# - `args_num`: number of syscall arguments.
# - `return_value`: syscall return code (negative values are errors).
# - `event_name_freq`: relative frequency of the event name, estimated on benign training events only. Unseen names get 0.
#
# The benign training set is `sus == 0 and evil == 0`.

# %%
bundle = train_unsupervised(train, validation)
model = bundle["model"]
encoder = bundle["encoder"]
threshold = bundle["threshold"]

benign_train = train[benign_mask(train)]
X_benign = build_features(benign_train, encoder)
print(f"benign training events: {len(benign_train):,} of {len(train):,}")
print(f"features: {FEATURE_COLUMNS}")
X_benign.head()

# %%
pd.Series(encoder.frequencies).sort_values(ascending=False).head(10).rename("benign train frequency")

# %% [markdown]
# ## 6. Unsupervised model: Isolation Forest
#
# Fit on benign training events only. The threshold is the 99th percentile of validation anomaly scores (1% of benign validation events flagged). This uses no labels.

# %%
X_val = build_features(validation, encoder)
X_test = build_features(test, encoder)
val_scores = anomaly_scores(model, X_val)
test_scores = anomaly_scores(model, X_test)
print(f"threshold (validation 99th percentile): {threshold:.4f}")
print(f"validation alert rate: {(val_scores >= threshold).mean():.4f}")

# %% [markdown]
# ## 7. Score distribution by label (test) and validation reference

# %%
dist = pd.concat(
    [
        pd.DataFrame({"score": val_scores, "group": "validation (benign only)"}),
        pd.DataFrame({"score": test_scores[test["evil"].to_numpy() == 0], "group": "test benign"}),
        pd.DataFrame({"score": test_scores[test["evil"].to_numpy() == 1], "group": "test malicious"}),
    ]
)
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.histplot(data=dist, x="score", hue="group", stat="density", common_norm=False, bins=80, element="step", ax=ax)
ax.axvline(threshold, color="black", linestyle="--", label="threshold")
ax.set_xlabel("anomaly score (higher = more anomalous)")
ax.set_title("Isolation Forest scores by group")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_score_distribution.png")
plt.show()

# %% [markdown]
# ## 8. ROC and precision-recall curves (test)

# %%
unsup_metrics = evaluate(test["evil"], test_scores, threshold)
fpr, tpr, _ = roc_curve(test["evil"], test_scores)
prec, rec, _ = precision_recall_curve(test["evil"], test_scores)
prevalence = test["evil"].mean()

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
axes[0].plot(fpr, tpr, label=f"Isolation Forest (AUC={unsup_metrics['roc_auc']:.3f})")
axes[0].plot([0, 1], [0, 1], linestyle=":", color="grey")
axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curve (test)")
axes[0].legend()
axes[1].plot(rec, prec, label=f"Isolation Forest (AP={unsup_metrics['pr_auc']:.3f})")
axes[1].axhline(prevalence, linestyle=":", color="grey", label=f"prevalence={prevalence:.2f}")
axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall curve (test)")
axes[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "03_roc_pr_curves.png")
plt.show()

# %% [markdown]
# ## 9. Confusion matrix at the validation-chosen threshold (test)

# %%
y_pred_unsup = (test_scores >= threshold).astype(int)
ConfusionMatrixDisplay(confusion_matrix(test["evil"], y_pred_unsup), display_labels=["benign", "malicious"]).plot(cmap="Blues", values_format=",")
plt.title(f"Isolation Forest, threshold={threshold:.3f}")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_confusion_matrix.png")
plt.show()

# %% [markdown]
# ## 10. Supervised baseline: gradient boosting
#
# Same nine features. The only positive label in train and validation is `sus` (`evil` is always 0 there), so the classifier learns `sus` and is evaluated against `evil` on test. The threshold is the F1-optimal one on validation, using `sus`.

# %%
supervised = fit_supervised(build_features(train, encoder), train["sus"])
val_proba = supervised.predict_proba(X_val)[:, 1]
sup_threshold = f1_optimal_threshold(validation["sus"], val_proba)
test_proba = supervised.predict_proba(X_test)[:, 1]
print(f"supervised threshold (validation F1-optimal on sus): {sup_threshold:.4f}")

# %% [markdown]
# ## 11. Unsupervised vs supervised comparison (test)
#
# Two reference rows are added for analysis only. They are not used for model selection. The first is an Isolation Forest without identifier-like fields, to see how much rests on IDs. The second is the F1-optimal test threshold for the unsupervised score, which uses `evil` and is shown only to quantify the threshold gap.

# %%
behavioural = ["event_name_freq", "event_id", "args_num", "return_value"]
ablation_model = fit_isolation_forest(X_benign[behavioural])
ablation_val = anomaly_scores(ablation_model, X_val[behavioural])
ablation_test = anomaly_scores(ablation_model, X_test[behavioural])
ablation_threshold = float(np.quantile(ablation_val, 0.99))

y_test = test["evil"]
benign_test = y_test.to_numpy() == 0
sup_metrics = evaluate(y_test, test_proba, sup_threshold)
ablation_metrics = evaluate(y_test, ablation_test, ablation_threshold)
oracle_metrics = evaluate(y_test, test_scores, f1_optimal_threshold(y_test, test_scores))

comparison = pd.DataFrame(
    {
        "Isolation Forest (unsupervised, validation 99th pct)": unsup_metrics,
        "Gradient boosting (supervised, sus labels)": sup_metrics,
        "Isolation Forest, behavioural features only": ablation_metrics,
        "Isolation Forest, test-F1 threshold (reference)": oracle_metrics,
    }
).T
comparison[["roc_auc", "pr_auc", "precision", "recall", "f1", "alert_rate", "threshold"]].round(4)

# %%
fpr_unsup = float((test_scores[benign_test] >= threshold).mean())
fpr_sup = float((test_proba[benign_test] >= sup_threshold).mean())
print(f"benign alert rate on test: unsupervised={fpr_unsup:.4f}, supervised={fpr_sup:.4f}")

# %%
metric_names = ["roc_auc", "pr_auc", "precision", "recall", "f1"]
plot_df = pd.DataFrame(
    {
        "Unsupervised (Isolation Forest)": [unsup_metrics[m] for m in metric_names],
        "Supervised (gradient boosting)": [sup_metrics[m] for m in metric_names],
    },
    index=["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"],
)
ax = plot_df.plot(kind="bar", figsize=(9, 4.5), rot=0)
ax.set_ylim(0, 1.05)
ax.set_title("Test set: unsupervised vs supervised")
ax.legend(fontsize=9)
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=7)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_unsupervised_vs_supervised.png")
plt.show()

# %% [markdown]
# ## 12. Save metrics

# %%
summary = {
    "test_positive_rate": float(test["evil"].mean()),
    "threshold_unsupervised": threshold,
    "threshold_supervised": sup_threshold,
    "unsupervised": unsup_metrics,
    "supervised": sup_metrics,
    "ablation_behavioural_only": ablation_metrics,
    "reference_test_f1_threshold": oracle_metrics,
    "benign_alert_rate_test": {"unsupervised": fpr_unsup, "supervised": fpr_sup},
}
(PROJECT_ROOT / "reports" / "metrics.json").write_text(json.dumps(summary, indent=2))
summary["unsupervised"]
