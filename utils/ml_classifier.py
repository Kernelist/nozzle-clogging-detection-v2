"""
ML Classifier for Nozzle Clogging Detection v2.

3-model ensemble (Random Forest, Gradient Boosting, SVM) with StandardScaler.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report

from utils.audio_generator import generate_normal_signal, generate_clogged_signal
from utils.feature_extractor import extract_features


def generate_training_data(n_normal: int = 100, n_clogged: int = 100):
    """Generate labeled training data from synthetic signals."""
    X, y = [], []
    for i in range(n_normal):
        sig = generate_normal_signal(seed=i)
        X.append(extract_features(sig))
        y.append(0)
    for i in range(n_clogged):
        sig = generate_clogged_signal(seed=i + 10000)
        X.append(extract_features(sig))
        y.append(1)
    return np.array(X), np.array(y)


MODELS = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
}


def train_and_evaluate(X, y, model_name: str):
    """Train model with 5-fold CV and return metrics."""
    model = MODELS[model_name]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="accuracy")

    model.fit(X_scaled, y)
    y_pred = model.predict(X_scaled)

    cm = confusion_matrix(y, y_pred)
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)

    importance = None
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_

    return {
        "model": model,
        "scaler": scaler,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "confusion_matrix": cm,
        "report": report,
        "feature_importance": importance,
    }


def compare_models(X, y) -> dict:
    """Train all 3 models and return comparison."""
    results = {}
    for name in MODELS:
        results[name] = train_and_evaluate(X, y, name)
    return results


class NozzleClassifier:
    """Wrapper for trained nozzle clogging classifier."""

    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler

    def predict(self, signal: np.ndarray, sr: int = 44100) -> dict:
        features = extract_features(signal, sr).reshape(1, -1)
        X_scaled = self.scaler.transform(features)
        pred = self.model.predict(X_scaled)[0]
        proba = self.model.predict_proba(X_scaled)[0]

        return {
            "prediction": "normal" if pred == 0 else "clogged",
            "label": "Normal" if pred == 0 else "Clogged",
            "confidence": float(max(proba)),
            "prob_normal": float(proba[0]),
            "prob_clogged": float(proba[1]),
        }
