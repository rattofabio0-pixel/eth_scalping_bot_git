"""XGBoost signal classifier for ETH scalping entries."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from features.engineer import get_feature_columns
from utils.logger import get_logger

try:
    import joblib
    import optuna
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    joblib = None  # type: ignore[assignment]
    optuna = None  # type: ignore[assignment]
    TimeSeriesSplit = None  # type: ignore[assignment]
    XGBClassifier = None  # type: ignore[assignment]
    compute_sample_weight = None  # type: ignore[assignment]
    f1_score = precision_score = recall_score = roc_auc_score = None  # type: ignore[assignment]


log = get_logger()


class MLSignalClassifier:
    """Train, save, load, and run an XGBoost binary signal classifier."""

    def __init__(self) -> None:
        """Initialize empty classifier state."""
        self.model: Any | None = None
        self.feature_columns: list[str] = []
        self.metrics: dict[str, float] = {}
        self._load_attempted = False

    def _require_dependencies(self) -> None:
        """Raise a clear error when ML dependencies are missing."""
        if any(dep is None for dep in (joblib, optuna, TimeSeriesSplit, XGBClassifier, compute_sample_weight)):
            raise RuntimeError("ML dependencies are missing. Run `pip install -r requirements.txt` first.")

    def _prepare_xy(self, features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Prepare feature matrix and target vector from an engineered DataFrame."""
        if "target" not in features_df.columns:
            raise ValueError("features_df must include a target column.")
        self.feature_columns = get_feature_columns(features_df)
        if not self.feature_columns:
            raise ValueError("No model feature columns found.")
        df = features_df.dropna(subset=[*self.feature_columns, "target"]).copy()
        x = df[self.feature_columns].astype(float)
        y = df["target"].astype(int)
        if y.nunique() < 2:
            raise ValueError("Training target must contain both positive and negative classes.")
        return x, y

    def _build_model(self, params: dict[str, Any]) -> Any:
        """Create an XGBClassifier with fixed production defaults and tuned params."""
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
            **params,
        )

    def train(self, features_df: pd.DataFrame) -> dict[str, float]:
        """Train the XGBoost classifier with time-series CV and Optuna tuning.

        Args:
            features_df: Engineered feature data containing target labels.

        Returns:
            Dictionary containing f1, precision, recall, and auc metrics.
        """
        self._require_dependencies()
        x, y = self._prepare_xy(features_df)
        if len(x) < config.ML_MIN_ROWS:
            log.warning("Training with only {} rows; configured minimum is {}", len(x), config.ML_MIN_ROWS)

        n_splits = min(5, max(2, len(x) // 500))
        splitter = TimeSeriesSplit(n_splits=n_splits)

        def objective(trial: Any) -> float:
            """Optuna objective that maximizes mean time-series F1 score."""
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 800),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                "scale_pos_weight": max(1.0, float((y == 0).sum() / max((y == 1).sum(), 1))),
            }
            scores: list[float] = []
            for train_idx, valid_idx in splitter.split(x):
                model = self._build_model(params)
                sample_weight = compute_sample_weight(class_weight="balanced", y=y.iloc[train_idx])
                model.fit(x.iloc[train_idx], y.iloc[train_idx], sample_weight=sample_weight, verbose=False)
                probabilities = model.predict_proba(x.iloc[valid_idx])[:, 1]
                predictions = (probabilities >= config.MIN_SIGNAL_CONFIDENCE).astype(int)
                scores.append(float(f1_score(y.iloc[valid_idx], predictions, zero_division=0)))
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize", study_name="eth_scalping_xgb")
        study.optimize(objective, n_trials=config.OPTUNA_TRIALS, show_progress_bar=False)
        best_params = study.best_params
        best_params["scale_pos_weight"] = max(1.0, float((y == 0).sum() / max((y == 1).sum(), 1)))
        self.model = self._build_model(best_params)
        sample_weight = compute_sample_weight(class_weight="balanced", y=y)
        self.model.fit(x, y, sample_weight=sample_weight, verbose=False)

        train_size = int(len(x) * 0.8)
        holdout_x = x.iloc[train_size:]
        holdout_y = y.iloc[train_size:]
        probabilities = self.model.predict_proba(holdout_x)[:, 1]
        predictions = (probabilities >= config.MIN_SIGNAL_CONFIDENCE).astype(int)
        self.metrics = {
            "f1": float(f1_score(holdout_y, predictions, zero_division=0)),
            "precision": float(precision_score(holdout_y, predictions, zero_division=0)),
            "recall": float(recall_score(holdout_y, predictions, zero_division=0)),
            "auc": float(roc_auc_score(holdout_y, probabilities)) if holdout_y.nunique() > 1 else 0.0,
        }
        self.save()
        log.info("ML classifier trained with metrics {}", self.metrics)
        return self.metrics

    def predict(self, feature_row: pd.Series) -> tuple[int, float]:
        """Predict a long-entry signal for a single feature row.

        Args:
            feature_row: One engineered and scaled feature row.

        Returns:
            Tuple of signal and confidence.
        """
        if self.model is None:
            self.load()
        if self.model is None:
            log.warning("ML model unavailable; returning no-signal.")
            return 0, 0.0
        row = pd.DataFrame([feature_row]).reindex(columns=self.feature_columns, fill_value=0.0).astype(float)
        confidence = float(self.model.predict_proba(row)[:, 1][0])
        signal = 1 if confidence >= config.MIN_SIGNAL_CONFIDENCE else 0
        return signal, confidence

    def get_feature_importance(self) -> pd.DataFrame:
        """Return the top 20 features by XGBoost importance."""
        if self.model is None:
            self.load()
        if self.model is None or not self.feature_columns:
            return pd.DataFrame(columns=["feature", "importance"])
        importances = getattr(self.model, "feature_importances_", np.zeros(len(self.feature_columns)))
        df = pd.DataFrame({"feature": self.feature_columns, "importance": importances})
        return df.sort_values("importance", ascending=False).head(20).reset_index(drop=True)

    def load(self) -> None:
        """Load the latest saved classifier from disk."""
        if joblib is None:
            raise RuntimeError("joblib is required to load ML models.")
        if not config.ML_MODEL_PATH.exists():
            if not self._load_attempted:
                log.warning("No saved ML classifier found at {}", config.ML_MODEL_PATH)
            self._load_attempted = True
            return
        payload = joblib.load(config.ML_MODEL_PATH)
        self.model = payload["model"]
        self.feature_columns = payload["feature_columns"]
        self.metrics = payload.get("metrics", {})
        self._load_attempted = True

    def save(self) -> None:
        """Save the current classifier with both stable and timestamped paths."""
        if joblib is None:
            raise RuntimeError("joblib is required to save ML models.")
        if self.model is None:
            raise RuntimeError("Cannot save ML classifier before training.")
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "metrics": self.metrics,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        joblib.dump(payload, config.ML_MODEL_PATH)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        version_path = Path(config.MODEL_DIR) / f"ml_classifier_{timestamp}.pkl"
        joblib.dump(payload, version_path)
        log.info("ML classifier saved to {} and {}", config.ML_MODEL_PATH, version_path)
