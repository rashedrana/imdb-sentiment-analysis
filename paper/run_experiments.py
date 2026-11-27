"""Comparative-study experiments for the IMDb sentiment paper.

Reuses the project's own data loading (src.data_loading) and text cleaning
(src.preprocessing.clean_text) exactly. The baseline pipeline is imported
from src.train so the reproduction is bit-for-bit the project's model.

Compares, on the identical train/test split and TF-IDF preprocessing:
  - Logistic Regression (the project baseline)
  - Multinomial Naive Bayes
  - Complement Naive Bayes
  - Linear SVM (LinearSVC; ROC AUC from the decision function)

Plus: a 2x2 TF-IDF configuration grid (ngram range x max_features) for
Logistic Regression and LinearSVC, 5-fold cross-validation on the training
set for the two best models, and an error analysis for the best model.

All numbers are computed here and written to paper/results.json and
paper/results_table.csv. Figures (300 dpi) go to outputs/figures/.

Usage:  .venv/bin/python paper/run_experiments.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_loading import load_data
from src.preprocessing import clean_text
from src.train import build_pipeline as build_baseline_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
RANDOM_STATE = 42

BASE_TFIDF = dict(max_features=20_000, ngram_range=(1, 2), min_df=2,
                  sublinear_tf=True)


def make_vectorizer(**overrides) -> TfidfVectorizer:
    params = {**BASE_TFIDF, **overrides}
    return TfidfVectorizer(preprocessor=clean_text, **params)


def make_models() -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Complement Naive Bayes": ComplementNB(),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
    }


def score_of(model, X) -> np.ndarray:
    """Positive-class score: probability if available, else decision value."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate(model, X_tr, y_tr, X_te, y_te) -> dict:
    t0 = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - t0
    pred = model.predict(X_te)
    scores = score_of(model, X_te)
    fpr, tpr, _ = roc_curve(y_te, scores)
    # Downsample the ROC curve for storage/plotting.
    idx = np.linspace(0, len(fpr) - 1, 200).astype(int)
    return {
        "accuracy": accuracy_score(y_te, pred),
        "precision_macro": precision_score(y_te, pred, average="macro"),
        "recall_macro": recall_score(y_te, pred, average="macro"),
        "f1_macro": f1_score(y_te, pred, average="macro"),
        "roc_auc": roc_auc_score(y_te, scores),
        "train_time_s": train_time,
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
        "roc_fpr": fpr[idx].tolist(),
        "roc_tpr": tpr[idx].tolist(),
        "_pred": pred,
        "_scores": scores,
    }


def save(results: dict) -> None:
    (PAPER_DIR / "results.json").write_text(json.dumps(results, indent=2))


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_data()
    X_tr, y_tr = train["text"], train["label"].to_numpy()
    X_te, y_te = test["text"], test["label"].to_numpy()
    print(f"Train {len(train):,} | Test {len(test):,}", flush=True)

    results: dict = {"n_train": len(train), "n_test": len(test), "models": {}}

    # ---- 1. Baseline reproduction (project pipeline, imported verbatim) --
    print("\n== Baseline reproduction (src.train pipeline) ==", flush=True)
    baseline = build_baseline_pipeline()
    b = evaluate(baseline, X_tr, y_tr, X_te, y_te)
    results["baseline_reproduction"] = {
        k: b[k] for k in ("accuracy", "precision_macro", "recall_macro",
                          "f1_macro", "roc_auc", "train_time_s",
                          "confusion_matrix")}
    print(f"baseline acc={b['accuracy']:.4f} auc={b['roc_auc']:.4f}",
          flush=True)

    # ---- 2. Model comparison on identical TF-IDF config ------------------
    # The Logistic Regression row IS the baseline pipeline above (identical
    # configuration), so its fitted result is reused rather than refit.
    print("\n== Model comparison (baseline TF-IDF config) ==", flush=True)
    fitted: dict[str, Pipeline] = {"Logistic Regression": baseline}
    results["models"]["Logistic Regression"] = {
        k: b[k] for k in ("accuracy", "precision_macro", "recall_macro",
                          "f1_macro", "roc_auc", "train_time_s",
                          "confusion_matrix", "roc_fpr", "roc_tpr")}
    for name, clf in make_models().items():
        if name == "Logistic Regression":
            continue
        pipe = Pipeline([("tfidf", make_vectorizer()), ("clf", clf)])
        r = evaluate(pipe, X_tr, y_tr, X_te, y_te)
        fitted[name] = pipe
        results["models"][name] = {
            k: r[k] for k in ("accuracy", "precision_macro", "recall_macro",
                              "f1_macro", "roc_auc", "train_time_s",
                              "confusion_matrix", "roc_fpr", "roc_tpr")}
        print(f"{name:26s} acc={r['accuracy']:.4f} f1={r['f1_macro']:.4f} "
              f"auc={r['roc_auc']:.4f} time={r['train_time_s']:.1f}s",
              flush=True)
    save(results)

    ranked = sorted(results["models"].items(),
                    key=lambda kv: kv[1]["accuracy"], reverse=True)
    best_name = ranked[0][0]
    results["best_model"] = best_name
    print("Best model:", best_name)

    # ---- 3. TF-IDF configuration grid (LR + Linear SVM) ------------------
    print("\n== TF-IDF configuration grid ==")
    grid: dict[str, dict[str, dict]] = {}
    for fam_name in ("Logistic Regression", "Linear SVM"):
        grid[fam_name] = {}
        for ngram in ((1, 1), (1, 2)):
            for mf in (20_000, 50_000):
                key = f"ngram={ngram}, max_features={mf}"
                clf = make_models()[fam_name]
                pipe = Pipeline([("tfidf", make_vectorizer(
                    ngram_range=ngram, max_features=mf)), ("clf", clf)])
                r = evaluate(pipe, X_tr, y_tr, X_te, y_te)
                grid[fam_name][key] = {
                    k: r[k] for k in ("accuracy", "f1_macro", "roc_auc",
                                      "train_time_s")}
                print(f"{fam_name:20s} {key:38s} acc={r['accuracy']:.4f}",
                      flush=True)
    results["tfidf_grid"] = grid
    save(results)

    # ---- 4. 5-fold CV on the training set for the two best models --------
    print("\n== 5-fold cross-validation (training set) ==")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results: dict[str, dict] = {}
    for name, _ in ranked[:2]:
        pipe = Pipeline([("tfidf", make_vectorizer()),
                         ("clf", make_models()[name])])
        out = cross_validate(pipe, X_tr, y_tr, cv=cv,
                             scoring=["accuracy", "f1_macro"])
        accs, f1s = out["test_accuracy"], out["test_f1_macro"]
        cv_results[name] = {
            "cv_accuracy_mean": float(accs.mean()),
            "cv_accuracy_std": float(accs.std()),
            "cv_f1_macro_mean": float(f1s.mean()),
            "cv_f1_macro_std": float(f1s.std()),
        }
        print(f"{name:26s} CV acc={accs.mean():.4f}±{accs.std():.4f} "
              f"F1={f1s.mean():.4f}±{f1s.std():.4f}", flush=True)
    results["cross_validation"] = cv_results
    save(results)

    # ---- 5. Error analysis for the best model ----------------------------
    print("\n== Error analysis (best model) ==")
    best_pipe = fitted[best_name]
    pred = best_pipe.predict(X_te)
    lengths = test["text"].str.split().str.len().to_numpy()
    bands = [(0, 100), (100, 200), (200, 300), (300, np.inf)]
    band_rows = []
    for lo, hi in bands:
        mask = (lengths >= lo) & (lengths < hi)
        label = f"{int(lo)}-{int(hi) - 1}" if np.isfinite(hi) else f"{int(lo)}+"
        band_rows.append({
            "band_words": label,
            "n": int(mask.sum()),
            "accuracy": float(accuracy_score(y_te[mask], pred[mask])),
            "errors": int((pred[mask] != y_te[mask]).sum()),
        })
    cm = np.array(results["models"][best_name]["confusion_matrix"])
    tn, fp, fn, tp = cm.ravel()
    err: dict = {
        "length_bands": band_rows,
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "total_errors": int(fp + fn),
    }
    if hasattr(best_pipe, "predict_proba"):
        proba = best_pipe.predict_proba(X_te)[:, 1]
        wrong = pred != y_te
        conf_wrong = np.where(y_te[wrong] == 1, 1 - proba[wrong],
                              proba[wrong])
        err["share_errors_conf_ge_0.9"] = float((conf_wrong >= 0.9).mean())
        err["share_errors_conf_ge_0.75"] = float((conf_wrong >= 0.75).mean())
        err["share_errors_conf_lt_0.6"] = float((conf_wrong < 0.6).mean())
    results["error_analysis"] = err
    print(json.dumps(err, indent=2), flush=True)

    # ---- Save results -----------------------------------------------------
    save(results)
    rows = []
    for name, r in results["models"].items():
        rows.append({"model": name, "accuracy": r["accuracy"],
                     "precision_macro": r["precision_macro"],
                     "recall_macro": r["recall_macro"],
                     "f1_macro": r["f1_macro"], "roc_auc": r["roc_auc"],
                     "train_time_s": r["train_time_s"]})
    pd.DataFrame(rows).to_csv(PAPER_DIR / "results_table.csv", index=False)
    print("\nWrote paper/results.json and paper/results_table.csv")

    # ---- Figures ----------------------------------------------------------
    names = list(results["models"].keys())
    short = ["Logistic\nRegression", "Multinomial\nNB", "Complement\nNB",
             "Linear\nSVM"]
    accs = [results["models"][n]["accuracy"] for n in names]
    f1s = [results["models"][n]["f1_macro"] for n in names]

    # Fig 1: model comparison bars
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - w / 2, accs, w, label="Accuracy", color="#2c5f8a")
    ax.bar(x + w / 2, f1s, w, label="F1 (macro)", color="#c05621")
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylim(0.75, 1.0); ax.set_ylabel("Score")
    ax.set_title("Test-set accuracy and macro F1 by model (TF-IDF, 20k features)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for xi, v in zip(x - w / 2, accs):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, f1s):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_model_comparison.png", dpi=300)
    plt.close(fig)

    # Fig 2: ROC curves
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for n in names:
        r = results["models"][n]
        ax.plot(r["roc_fpr"], r["roc_tpr"],
                label=f"{n} (AUC = {r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the held-out test set")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_roc_curves.png", dpi=300)
    plt.close(fig)

    # Fig 3: confusion matrix of the best model
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=12)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted\nnegative", "Predicted\npositive"])
    ax.set_yticklabels(["True\nnegative", "True\npositive"])
    ax.set_title(f"Confusion matrix — {best_name}")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_confusion_matrix.png", dpi=300)
    plt.close(fig)

    # Fig 4: TF-IDF configuration grid for the best model family
    fam = best_name if best_name in grid else "Logistic Regression"
    keys = list(grid[fam].keys())
    gacc = [grid[fam][k]["accuracy"] for k in keys]
    labels = ["Unigrams\n20k", "Unigrams\n50k", "Uni+bigrams\n20k",
              "Uni+bigrams\n50k"]
    order = [0, 2, 1, 3]  # keys are (1,1)20k,(1,1)50k,(1,2)20k,(1,2)50k
    # keys order from loops: ngram outer, mf inner -> [(1,1)20k,(1,1)50k,(1,2)20k,(1,2)50k]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    vals = [gacc[i] for i in order]
    ax.bar(range(4), vals, color="#2c5f8a")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels)
    ax.set_ylim(min(vals) - 0.03, max(vals) + 0.012)
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"TF-IDF configuration comparison — {fam}")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_tfidf_config.png", dpi=300)
    plt.close(fig)

    # Fig 5: accuracy by review-length band
    bl = [r["band_words"] for r in band_rows]
    ba = [r["accuracy"] for r in band_rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(range(len(bl)), ba, color="#2c5f8a")
    ax.set_xticks(range(len(bl)))
    ax.set_xticklabels([f"{b}\nwords" for b in bl])
    ax.set_ylim(min(ba) - 0.04, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy by review length — {best_name}")
    ax.grid(axis="y", alpha=0.3)
    for i, (v, r) in enumerate(zip(ba, band_rows)):
        ax.text(i, v + 0.003, f"{v:.3f}\n(n={r['n']:,})", ha="center",
                fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_length_accuracy.png", dpi=300)
    plt.close(fig)

    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
