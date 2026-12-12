"""Candidate fraud models and the final scoring model."""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as imb_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES

MODEL_FEATURES = FEATURES + ["hour"]


def gradient_boosting(random_state: int = 0, **kwargs) -> HistGradientBoostingClassifier:
    """The final model: shallow-leaf histogram gradient boosting with L2 regularisation."""
    params = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
                  random_state=random_state)
    params.update(kwargs)
    return HistGradientBoostingClassifier(**params)


def make_models(random_state: int = 0) -> dict:
    """Every model compared in the analysis, including three ways of handling class imbalance."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Logistic, class weights": make_pipeline(StandardScaler(),
                                                 LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Logistic, SMOTE": imb_pipeline(StandardScaler(), SMOTE(random_state=random_state),
                                        LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(150, min_samples_leaf=2, max_samples=0.5, n_jobs=-1,
                                                random_state=random_state),
        "Gradient boosting": gradient_boosting(random_state),
        "Gradient boosting, class weights": gradient_boosting(random_state, class_weight="balanced"),
        "Gradient boosting, SMOTE": imb_pipeline(SMOTE(random_state=random_state), gradient_boosting(random_state)),
    }
