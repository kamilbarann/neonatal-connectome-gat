"""Compare simple classifiers on the same held-out infants."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_baselines(edge_features, scan_age, labels):
    """Return the mean and sample SD of each score across five shared folds."""
    edge_features = np.asarray(edge_features)
    scan_age = np.asarray(scan_age).reshape(-1, 1)
    labels = np.asarray(labels).ravel()
    classes, class_counts = np.unique(labels, return_counts=True)
    if not np.array_equal(classes, [0, 1]) or np.any(class_counts < 5):
        raise ValueError("Five-fold evaluation needs at least five infants per birth group.")
    if len(scan_age) != len(labels):
        raise ValueError("Provide one scan age for each label.")

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(splitter.split(edge_features, labels))

    scoring = {
        "Balanced accuracy": "balanced_accuracy",
        "ROC-AUC": "roc_auc",
        "Sensitivity": make_scorer(recall_score, pos_label=1),
        "Specificity": make_scorer(recall_score, pos_label=0),
        "F1": "f1",
    }
    logistic_regression = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    models = [
        ("Dummy (class prior)", DummyClassifier(strategy="prior"), scan_age),
        ("Logistic regression (scan age)", logistic_regression, scan_age),
        ("Logistic regression (connectome edges)", logistic_regression, edge_features),
        (
            "Logistic regression (connectome edges and scan age)",
            logistic_regression,
            np.column_stack((edge_features, scan_age)),
        ),
    ]

    results = []
    for model_name, model, features in models:
        scores = cross_validate(
            model, features, labels, cv=splits, scoring=scoring, error_score="raise"
        )
        summary = {}
        for metric in scoring:
            fold_scores = scores[f"test_{metric}"]
            summary[metric] = (float(fold_scores.mean()), float(fold_scores.std(ddof=1)))
        results.append((model_name, summary))

    return results
