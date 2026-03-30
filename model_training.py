"""
Module 4 & 5: Model Training + Evaluation
Trains three classifiers and selects the best one.
Models: Logistic Regression, Random Forest, XGBoost
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
)

PLOT_DIR  = "outputs/plots"
MODEL_DIR = "outputs"
sns.set_theme(style="whitegrid")


# ── Model Definitions ─────────────────────────────────────────────────────────

def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42,
            class_weight="balanced", n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42,
        ),
    }


# ── Training + Evaluation ─────────────────────────────────────────────────────

def train_and_evaluate(
    X_train: pd.DataFrame, X_test: pd.DataFrame,
    y_train: pd.Series,  y_test: pd.Series,
    save_plots: bool = True,
) -> tuple[dict, dict, str]:
    """
    Train all models, evaluate them, and return results.

    Returns
    -------
    trained_models : dict  {name: fitted model}
    results        : dict  {name: metrics dict}
    best_model_name: str
    """
    os.makedirs(PLOT_DIR,  exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    models  = get_models()
    results = {}
    trained = {}

    print("\n" + "="*60)
    print("  MODEL TRAINING & EVALUATION")
    print("="*60)

    for name, model in models.items():
        print(f"\n[Training] {name} …")
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "Accuracy":  accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall":    recall_score(y_test, y_pred, zero_division=0),
            "F1-Score":  f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC":   roc_auc_score(y_test, y_proba),
        }
        results[name] = metrics
        trained[name] = model

        print(f"  Accuracy : {metrics['Accuracy']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall   : {metrics['Recall']:.4f}")
        print(f"  F1-Score : {metrics['F1-Score']:.4f}")
        print(f"  ROC-AUC  : {metrics['ROC-AUC']:.4f}")
        print(classification_report(y_test, y_pred, target_names=["No Churn","Churn"]))

    # ── Pick best model by F1-Score ───────────────────────────────────────────
    best_name = max(results, key=lambda n: results[n]["F1-Score"])
    print(f"\n[Selection] Best model → {best_name} "
          f"(F1 = {results[best_name]['F1-Score']:.4f})")

    # ── Plots ─────────────────────────────────────────────────────────────────
    _plot_metrics_comparison(results, save_plots)
    _plot_roc_curves(trained, X_test, y_test, save_plots)
    _plot_confusion_matrix(trained[best_name], X_test, y_test, best_name, save_plots)
    _plot_feature_importance(trained[best_name], X_train, best_name, save_plots)

    # ── Save best model ───────────────────────────────────────────────────────
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"model": trained[best_name], "name": best_name}, f)
    print(f"[Saved] Best model → {model_path}")

    return trained, results, best_name


# ── Helper Plot Functions ─────────────────────────────────────────────────────

def _plot_metrics_comparison(results: dict, save: bool) -> None:
    df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    df_melt = df.melt(id_vars="Model", value_vars=metrics,
                      var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=df_melt, x="Metric", y="Score", hue="Model",
                palette="Set2", ax=ax)
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    for bar in ax.patches:
        h = bar.get_height()
        if h > 0.01:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    _save(fig, "07_model_comparison.png", save)


def _plot_roc_curves(trained: dict, X_test, y_test, save: bool) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#42a5f5", "#66bb6a", "#ef5350"]

    for (name, model), color in zip(trained.items(), colors):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontsize=13, fontweight="bold")
    ax.legend()
    _save(fig, "08_roc_curves.png", save)


def _plot_confusion_matrix(model, X_test, y_test, name: str, save: bool) -> None:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"], ax=ax)
    ax.set_title(f"Confusion Matrix – {name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    _save(fig, "09_confusion_matrix.png", save)


def _plot_feature_importance(model, X_train, name: str, save: bool) -> None:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return

    feat_df = (
        pd.DataFrame({"Feature": X_train.columns, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=feat_df, y="Feature", x="Importance",
                palette="Blues_r", ax=ax)
    ax.set_title(f"Top 15 Feature Importances – {name}", fontsize=12, fontweight="bold")
    _save(fig, "10_feature_importance.png", save)


def _save(fig: plt.Figure, filename: str, save: bool) -> None:
    if save:
        path = os.path.join(PLOT_DIR, filename)
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
