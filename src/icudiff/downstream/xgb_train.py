"""Fit and score the frozen XGBoost downstream model."""

from sklearn.metrics import average_precision_score
from xgboost import Booster, DMatrix, XGBClassifier


def classifier(rows, features, params, runtime, device, seed):
    return XGBClassifier(
        **params, device=device.type, n_jobs=runtime["threads"], random_state=seed,
    ).fit(rows[list(features)], rows["label"])


def validation_score(model, validation, features):
    probability = model.get_booster().predict(DMatrix(validation[list(features)]))
    return float(average_precision_score(validation["label"], probability))


def load_model(path, threads):
    model = Booster()
    model.load_model(path)
    model.set_param({"device": "cpu", "nthread": threads})
    return model
