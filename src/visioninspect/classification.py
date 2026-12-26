"""Train and evaluate lightweight defect classifiers, then use a trusted local model."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import joblib
import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from visioninspect.data import CATEGORIES
from visioninspect.detection import detect_mask, manifest_rows
from visioninspect.features import extract_features
from visioninspect.preprocessing import PreparedImage, prepare_image
from visioninspect.segmentation import Localization, localize

MODEL_SCHEMA = 1
DEFAULT_MODEL = Path("models/champion.joblib")


@dataclass(frozen=True)
class CategoryPrediction:
    category: str
    margin: float


@dataclass(frozen=True)
class DefectModel:
    estimator: ClassifierMixin
    version: str

    def predict(self, image: PreparedImage, localization: Localization) -> CategoryPrediction:
        values = extract_features(image, localization).reshape(1, -1)
        category = str(self.estimator.predict(values)[0])
        if hasattr(self.estimator, "predict_proba"):
            scores = self.estimator.predict_proba(values)[0]
        else:
            scores = self.estimator.decision_function(values)[0]
        index = list(self.estimator.classes_).index(category)
        margin = float(scores[index] - np.max(np.delete(scores, index)))
        return CategoryPrediction(category, margin)


def load_model(path: Path = DEFAULT_MODEL) -> DefectModel:
    """Load a model from a trusted local path. Joblib files can execute code."""
    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("schema") != MODEL_SCHEMA:
        raise ValueError("Unsupported VisionInspect model artifact.")
    model = payload.get("model")
    if not isinstance(model, DefectModel):
        raise ValueError("Missing classifier in the artifact.")
    return model


def save_model(path: Path, model: DefectModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as staging:
        temp = Path(staging.name)
    try:
        joblib.dump({"schema": MODEL_SCHEMA, "model": model}, temp, compress=3)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def feature_matrix(dataset: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    values, labels = [], []
    for row in manifest_rows(dataset, split):
        if row["quality"] != "normal":
            continue
        prepared = prepare_image((dataset / row["image_path"]).read_bytes())
        localization = localize(prepared, detect_mask(prepared))
        values.append(extract_features(prepared, localization))
        labels.append(row["category"])
    if set(labels) != set(CATEGORIES):
        raise ValueError(f"Normal captures of all six categories are required in {split}.")
    return np.asarray(values), np.asarray(labels)


def evaluate(estimator: ClassifierMixin, values: np.ndarray, truth: np.ndarray) -> dict:
    start = perf_counter()
    predicted = estimator.predict(values)
    elapsed_ms = (perf_counter() - start) * 1000 / len(truth)
    precision, recall, _, support = precision_recall_fscore_support(
        truth, predicted, labels=CATEGORIES, zero_division=0
    )
    return {
        "images": len(truth),
        "accuracy": accuracy_score(truth, predicted),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, labels=CATEGORIES, average="macro"),
        "precision_by_class": dict(zip(CATEGORIES, precision.tolist(), strict=True)),
        "recall_by_class": dict(zip(CATEGORIES, recall.tolist(), strict=True)),
        "support_by_class": dict(zip(CATEGORIES, support.tolist(), strict=True)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=CATEGORIES).tolist(),
        "mean_batch_prediction_ms_per_image": elapsed_ms,
    }


def train_models(dataset: Path, model_path: Path) -> dict:
    estimators = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=12, n_jobs=1, random_state=42
        ),
        "support_vector_machine": make_pipeline(StandardScaler(), SVC(C=3, random_state=42)),
    }
    train_values, train_labels = feature_matrix(dataset, "train")
    validation_values, validation_labels = feature_matrix(dataset, "validation")
    validation = {}
    with threadpool_limits(limits=1):
        for name, estimator in estimators.items():
            start = perf_counter()
            estimator.fit(train_values, train_labels)
            duration = perf_counter() - start
            validation[name] = {
                "training_seconds": duration,
                **evaluate(estimator, validation_values, validation_labels),
            }
        champion = max(validation, key=lambda name: validation[name]["macro_f1"])
        test_values, test_labels = feature_matrix(dataset, "test")
        test = evaluate(estimators[champion], test_values, test_labels)
    digest = hashlib.sha256()
    # The artifact version identifies the actual fitted model bytes.
    with NamedTemporaryFile() as artifact:
        joblib.dump(estimators[champion], artifact.name, compress=3)
        digest.update(Path(artifact.name).read_bytes())
    version = f"{champion}-{digest.hexdigest()[:12]}"
    # Use an importable class name when training through python -m.
    save_model(model_path, DefectModel(estimators[champion], version))
    return {
        "cohort": "normal synthetic captures",
        "class_order": CATEGORIES,
        "training_images": len(train_labels),
        "validation": validation,
        "champion": champion,
        "model_version": version,
        "test": test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = json.dumps(train_models(args.dataset, args.model), indent=2) + "\n"
    if args.metrics is not None:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    from visioninspect.classification import main as run

    run()
