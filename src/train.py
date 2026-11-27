"""Train, tune and compare models; save the best one.

Usage:  python -m src.train [--data PATH] [--no-tune] [--test-size 0.2] [--seed 42]
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.evaluate import compute_metrics, confusion, report_dict
from src.preprocessing import prepare_training_dataframe, read_csv_safe

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = ROOT / "data" / "sample_feedback.csv"
REAL_PATH = ROOT / "data" / "training_data.csv"
LABELS = ["Negative", "Neutral", "Positive"]


def tfidf(ngram):
    return TfidfVectorizer(ngram_range=ngram, sublinear_tf=True)


def improved_models(seed):
    """name -> (pipeline, param grid). TF-IDF 1-2 grams + chi2 feature selection + imbalance handling."""
    def pipe(clf):
        return Pipeline([("tfidf", tfidf((1, 2))), ("select", SelectPercentile(chi2)), ("clf", clf)])
    sel = {"select__percentile": [50, 100]}
    return {
        "Multinomial Naive Bayes": (pipe(MultinomialNB()),
                                    {**sel, "clf__alpha": [0.1, 0.5, 1.0], "clf__fit_prior": [True, False]}),
        "Logistic Regression": (pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
                                {**sel, "clf__C": [0.5, 1, 5, 10]}),
        "Linear SVM": (pipe(LinearSVC(class_weight="balanced", random_state=seed)),
                       {**sel, "clf__C": [0.1, 0.5, 1, 5]}),
        "Random Forest": (pipe(RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=1)),
                          {**sel, "clf__n_estimators": [100, 200], "clf__max_depth": [None, 30]}),
    }


def load_training_data(path=None):
    """Return (dataframe, source_path, is_sample)."""
    if path is None:
        path = REAL_PATH if REAL_PATH.exists() else SAMPLE_PATH
    path = Path(path)
    df = prepare_training_dataframe(read_csv_safe(path))
    return df, path, path.name == SAMPLE_PATH.name


def run_training(data_path=None, model_path=None, results_dir=None, test_size=0.2, seed=42, tune=True, verbose=True):
    model_path = Path(model_path or ROOT / "models" / "sentiment_model.pkl")
    results_dir = Path(results_dir or ROOT / "results")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df, src, is_sample = load_training_data(data_path)
    counts = df["sentiment"].value_counts()
    if counts.min() < 2:
        raise ValueError(f"Each class needs at least 2 reviews; got {counts.to_dict()}")
    if verbose and is_sample:
        print("WARNING: training on the tiny SAMPLE dataset. Metrics are for demonstration only.")

    # One split, shared by every model. Vectorizer/selector are fitted inside pipelines on train only.
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["sentiment"], test_size=test_size, random_state=seed, stratify=df["sentiment"])
    labels = [l for l in LABELS if l in set(df["sentiment"])]
    cv = min(3, int(y_train.value_counts().min()))

    rows, fitted, cms, reports = [], {}, {}, {}

    def evaluate(name, variant, estimator, params):
        t0 = time.time()
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        row = {"Model": name, "Variant": variant, **compute_metrics(y_test, y_pred),
               "Best_params": json.dumps(params, default=str), "Train_seconds": round(time.time() - t0, 2)}
        key = f"{name} ({variant})"
        rows.append(row); fitted[key] = estimator
        cms[key] = confusion(y_test, y_pred, labels); reports[key] = report_dict(y_test, y_pred, labels)
        if verbose:
            print(f"{key:45s} acc={row['Accuracy']:.3f} macroF1={row['F1_macro']:.3f}")

    # Baseline: plain unigram TF-IDF + Multinomial NB, no tuning, no selection.
    baseline = Pipeline([("tfidf", tfidf((1, 1))), ("clf", MultinomialNB())])
    evaluate("Multinomial Naive Bayes", "Baseline", baseline, {})

    for name, (pipe, grid) in improved_models(seed).items():
        params = {}
        if tune and cv >= 2:
            gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=1)
            gs.fit(X_train, y_train)  # tuning uses training data only
            pipe, params = gs.best_estimator_, gs.best_params_
        evaluate(name, "Improved", pipe, params)

    comp = pd.DataFrame(rows).sort_values(["F1_macro", "Accuracy"], ascending=False).reset_index(drop=True)
    comp.to_csv(results_dir / "model_comparison.csv", index=False)

    best_key = f"{comp.loc[0, 'Model']} ({comp.loc[0, 'Variant']})"
    base = comp[comp["Variant"] == "Baseline"].iloc[0]
    best_improved = comp[comp["Variant"] == "Improved"].iloc[0]
    summary = {
        "selected_model": best_key, "selection_metric": "F1_macro (tie-break: Accuracy)",
        "data_source": str(src.name), "is_sample_data": bool(is_sample),
        "n_reviews_after_cleaning": int(len(df)), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "class_counts": {k: int(v) for k, v in counts.items()}, "labels": labels,
        "baseline": {"Accuracy": base["Accuracy"], "F1_macro": base["F1_macro"]},
        "best_improved": {"Model": best_improved["Model"], "Accuracy": best_improved["Accuracy"],
                          "F1_macro": best_improved["F1_macro"]},
        "improvement_F1_macro_points": round(float(best_improved["F1_macro"] - base["F1_macro"]) * 100, 2),
        "improvement_accuracy_points": round(float(best_improved["Accuracy"] - base["Accuracy"]) * 100, 2),
        "random_seed": seed, "test_size": test_size, "tuned": bool(tune and cv >= 2),
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (results_dir / "confusion_matrices.json").write_text(json.dumps({"labels": labels, "matrices": cms}))
    (results_dir / "classification_reports.json").write_text(json.dumps(reports, default=float))

    bundle = {"pipeline": fitted[best_key], "model_name": best_key, "labels": labels,
              "metrics": comp.iloc[0].to_dict(), "trained_on": str(src.name), "is_sample_data": bool(is_sample)}
    joblib.dump(bundle, model_path)
    if verbose:
        print(f"\nSelected: {best_key}\nSaved model -> {model_path}\nSaved results -> {results_dir}")
    return comp, summary


def main():
    p = argparse.ArgumentParser(description="Train and compare sentiment models.")
    p.add_argument("--data", default=None, help="CSV with text + sentiment/rating columns")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-tune", action="store_true", help="skip hyperparameter search (faster)")
    a = p.parse_args()
    run_training(a.data, test_size=a.test_size, seed=a.seed, tune=not a.no_tune)


if __name__ == "__main__":
    main()
