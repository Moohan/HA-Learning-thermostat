"""Train and predict using a consistent, versioned feature schema."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import StringIO
import logging
import math
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from homeassistant.const import UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .storage import read_training_snapshot

_LOGGER = logging.getLogger(__name__)
MODEL_VERSION = 6
MIN_SAMPLES = 30
MIN_DAYS = 7
TRAINING_WINDOW = timedelta(days=180)
MAX_MODEL_AGE = timedelta(days=90)
PREFERENCE_HALF_LIFE_DAYS = 45
MAX_SAMPLES = 2000
SUSTAINED_WEIGHT = 0.25
MAX_CATEGORY_COUNT = 16
MAX_CONTEXT_FEATURES = 8
MIN_RELEVANCE = 0.05
TIME_FEATURES = ("time_sin", "time_cos", "day_of_week")
MISSING_VALUES = {"", "unknown", "unavailable", "nan", "none"}


@dataclass(frozen=True)
class TrainedModel:
    """Immutable reference to a fitted pipeline and its preprocessing schema."""

    version: int
    features: tuple[str, ...]
    timezone: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    pipeline: Pipeline
    temperature_unit: str
    strategy: str
    sample_count: int
    validation_count: int
    validation_mae: float
    baseline_mae: float
    approved: bool
    last_observation: datetime
    fallback_pipeline: Pipeline | None
    fallback_strategy: str | None
    known_categories: dict[str, frozenset[str]]
    sustained_sample_count: int
    include_sustained: bool


def _clean_sensor(value: object) -> str | None:
    """Normalise missing HA state values before inferring feature types."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in MISSING_VALUES else text


def _feature_frame(
    data: pd.DataFrame,
    timestamps: pd.Series,
    numeric: Sequence[str],
    categorical: Sequence[str],
    timezone: str,
) -> pd.DataFrame:
    """Apply exactly the same feature transformations at train and predict time."""
    frame = pd.DataFrame(index=data.index)
    for name in numeric:
        values = data.get(name, pd.Series(None, index=data.index, dtype=object))
        frame[name] = pd.to_numeric(values.map(_clean_sensor), errors="coerce")
        frame[name] = frame[name].replace([np.inf, -np.inf], np.nan)
    for name in categorical:
        values = data.get(name, pd.Series(None, index=data.index, dtype=object))
        frame[name] = values.map(_clean_sensor).fillna("__missing__").astype(str)
    local = timestamps.dt.tz_convert(timezone)
    seconds = local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second
    frame["time_sin"] = np.sin(2 * np.pi * seconds / 86400)
    frame["time_cos"] = np.cos(2 * np.pi * seconds / 86400)
    frame["day_of_week"] = local.dt.dayofweek
    return frame


def recency_weights(timestamps: pd.Series, reference: pd.Timestamp) -> pd.Series:
    """Give observations half the weight for every 45 days of age."""
    ages = (reference - timestamps).dt.total_seconds().clip(lower=0) / 86400
    return np.exp2(-ages / PREFERENCE_HALF_LIFE_DAYS)


def _adjusted_category_score(values: pd.Series, target: pd.Series) -> float:
    """Estimate association after removing singleton groups and penalising complexity."""
    counts = values.value_counts()
    valid = values.isin(counts[counts >= 2].index)
    observed = target.loc[valid]
    n = len(observed)
    if n < 5:
        return 0.0
    grouped = observed.groupby(values.loc[valid], observed=True)
    sizes = grouped.size()
    k = len(sizes)
    if k < 2 or n <= k:
        return 0.0
    total = float(((observed - observed.mean()) ** 2).sum())
    if total <= 0:
        return 0.0
    between = float((sizes * (grouped.mean() - observed.mean()) ** 2).sum())
    # Adjust explained variance for the number of fitted category means.
    adjusted = 1 - (1 - between / total) * (n - 1) / (n - k)
    return math.sqrt(max(0.0, min(1.0, adjusted))) * math.sqrt(n / len(target))


def select_context_features(
    data: pd.DataFrame,
    target: pd.Series,
    numeric: Sequence[str],
    categorical: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Screen for monotonic and nonlinear associations on training data only."""
    scores: list[tuple[float, str, bool]] = []
    for name in numeric:
        values = pd.to_numeric(data[name].map(_clean_sensor), errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)
        valid = values.notna()
        if valid.sum() < 5 or values.loc[valid].nunique() < 2:
            continue
        if target.loc[valid].nunique() < 2:
            continue
        rank_score = abs(float(values.loc[valid].rank().corr(target.loc[valid].rank())))
        # Quantile bins can detect useful U-shaped or threshold relationships.
        if values.nunique() <= 5:
            bins = values
        else:
            bins = pd.qcut(values, q=min(5, max(2, int(valid.sum()) // 5)), duplicates="drop")
        nonlinear_score = _adjusted_category_score(bins, target)
        score = max(rank_score * math.sqrt(valid.sum() / len(target)), nonlinear_score)
        if math.isfinite(score) and score >= MIN_RELEVANCE:
            scores.append((score, name, True))
    for name in categorical:
        # Sensor outages are not evidence of household preferences. Exclude
        # missing states from screening rather than rewarding unreliable sensors.
        values = data[name].map(_clean_sensor)
        score = _adjusted_category_score(values, target)
        if score >= MIN_RELEVANCE:
            scores.append((score, name, False))
    selected = sorted(scores, key=lambda item: (-item[0], item[1]))[:MAX_CONTEXT_FEATURES]
    return (
        sorted(name for _, name, is_numeric in selected if is_numeric),
        sorted(name for _, name, is_numeric in selected if not is_numeric),
    )


class MLCore:
    """Own a model snapshot; run CPU and file work outside the event loop."""

    def __init__(
        self,
        hass: HomeAssistant,
        data_path: str,
        model_path: str,
        *,
        feature_names: Sequence[str],
        include_sustained: bool = False,
    ) -> None:
        self.hass = hass
        self._data_path = data_path
        self._model_path = Path(model_path)
        self._features = tuple(sorted(set(feature_names)))
        self._include_sustained = include_sustained
        self._timezone = str(hass.config.time_zone)
        self._temperature_unit = str(hass.config.units.temperature_unit)
        self._error_limit = 1.8 if self._temperature_unit == UnitOfTemperature.FAHRENHEIT else 1.0
        self._improvement_margin = self._error_limit / 10
        self._model: TrainedModel | None = None
        self._train_lock = asyncio.Lock()

    @property
    def is_trained(self) -> bool:
        """Whether a compatible fitted model is available."""
        return bool(
            self._model is not None
            and self._model.approved
            and dt_util.utcnow() - self._model.last_observation <= MAX_MODEL_AGE
        )

    @property
    def quality(self) -> dict[str, str | int | float | bool | None]:
        """Summarise model evaluation without exposing household data."""
        model = self._model
        if model is None:
            return {"status": "collecting_data", "selected_context_feature_count": 0, "screened_context_feature_count": 0}
        return {
            "status": "ready" if self.is_trained else "not_ready",
            "strategy": model.strategy,
            "sample_count": model.sample_count,
            "sustained_sample_count": model.sustained_sample_count,
            "validation_count": model.validation_count,
            "validation_mae": round(model.validation_mae, 3),
            "baseline_mae": round(model.baseline_mae, 3),
            "temperature_unit": model.temperature_unit,
            "approved": model.approved,
            "fallback_strategy": model.fallback_strategy,
            "selected_context_feature_count": len(model.numeric) + len(model.categorical) if model.strategy == "context" else 0,
            "screened_context_feature_count": len(model.numeric) + len(model.categorical),
        }

    async def async_initialize(self) -> None:
        """Load a model only if its version and active features match."""
        self._model = await self.hass.async_add_executor_job(self._load_model)

    def _load_model(self) -> TrainedModel | None:
        if not self._model_path.exists():
            return None
        try:
            model = joblib.load(self._model_path)
            if (
                isinstance(model, TrainedModel)
                and model.version == MODEL_VERSION
                and model.features == self._features
                and model.timezone == self._timezone
                and model.temperature_unit == self._temperature_unit
                and model.include_sustained == self._include_sustained
            ):
                return model
            _LOGGER.info("Saved model schema has changed; retraining is required")
        except Exception:
            _LOGGER.warning("Could not load saved thermostat model; retraining is required", exc_info=True)
        return None

    async def async_train_model(self) -> bool:
        """Serialize retraining and publish only successfully persisted models."""
        async with self._train_lock:
            model = await self.hass.async_add_executor_job(self._train_model_sync)
            if model is None:
                return False
            try:
                await self.hass.async_add_executor_job(self._save_model, model)
            except Exception:
                _LOGGER.exception("Could not save trained thermostat model")
                return False
            self._model = model
            return self.is_trained

    def _train_model_sync(self) -> TrainedModel | None:
        try:
            raw = read_training_snapshot(self._data_path)
            data = pd.read_csv(StringIO(raw), dtype=str, keep_default_na=False)
            target = pd.to_numeric(data["target_temperature"], errors="coerce")
            timestamps = pd.to_datetime(data["timestamp"], utc=True, errors="coerce", format="mixed")
            now = pd.Timestamp(dt_util.utcnow())
            valid = (
                target.notna() & np.isfinite(target) & timestamps.notna()
                & (timestamps >= now - TRAINING_WINDOW) & (timestamps <= now)
            )
            sources = data.get("observation_source", pd.Series("", index=data.index))
            # Blank sources are historical direct observations from earlier versions.
            direct_indices = timestamps.loc[valid & sources.isin(["", "direct"])].sort_values(kind="stable").index[-MAX_SAMPLES:]
            sustained_indices = timestamps.loc[valid & sources.eq("sustained")].sort_values(kind="stable").index
            remaining = MAX_SAMPLES - len(direct_indices)
            if not self._include_sustained or remaining <= 0:
                sustained_indices = sustained_indices[:0]
            else:
                # Weak observations cannot crowd out explicit examples, even if
                # an imported file contains more inferred than direct rows.
                sustained_indices = sustained_indices[-min(remaining, len(direct_indices)):] if len(direct_indices) else sustained_indices[:0]
            indices = timestamps.loc[direct_indices.union(sustained_indices)].sort_values(kind="stable").index
            data, target, timestamps = data.loc[indices], target.loc[indices], timestamps.loc[indices]
            direct = pd.Series(data.index.isin(direct_indices), index=data.index)
            days = timestamps.dt.tz_convert(self._timezone).dt.date
            distinct_days = sorted(days.loc[direct].unique())
            if direct.sum() < MIN_SAMPLES or len(distinct_days) < MIN_DAYS:
                _LOGGER.debug("Need %d direct observations over %d days; have %d over %d days",
                              MIN_SAMPLES, MIN_DAYS, direct.sum(), len(distinct_days))
                return None

            # Validate only explicit preferences on whole held-out days. Do not
            # train on any inferred observation on or after the holdout begins.
            validation_days = max(2, math.ceil(len(distinct_days) * 0.25))
            holdout = direct & (days >= distinct_days[-validation_days])
            training = days < distinct_days[-validation_days]
            direct_training = training & direct
            if direct_training.sum() < 20 or holdout.sum() < 5:
                return None

            # Infer usable sensor types only from explicit training observations.
            numeric: list[str] = []
            categorical: list[str] = []
            for name in self._features:
                if name not in data:
                    continue
                values = data.loc[direct_training, name].map(_clean_sensor).dropna()
                if values.empty or len(values) < direct_training.sum() / 2 or values.nunique() < 2:
                    continue
                if pd.to_numeric(values, errors="coerce").notna().all():
                    numeric.append(name)
                elif values.nunique() <= MAX_CATEGORY_COUNT:
                    categorical.append(name)

            numeric, categorical = select_context_features(
                data.loc[direct_training], target.loc[direct_training], numeric, categorical,
            )
            frame = _feature_frame(data, timestamps, numeric, categorical, self._timezone)
            # Recency relative to the fitting period, not to the holdout.
            source_weights = direct.map({True: 1.0, False: SUSTAINED_WEIGHT})
            train_weights = recency_weights(timestamps.loc[training], timestamps.loc[training].max()) * source_weights.loc[training]
            final_weights = recency_weights(timestamps, timestamps.max()) * source_weights
            candidates = [
                ("median", self._pipeline("median", [], [])),
                ("schedule", self._pipeline("schedule", [], [])),
            ]
            if numeric or categorical:
                candidates.append(("context", self._pipeline("context", numeric, categorical)))

            selected = None
            selected_mae = math.inf
            simple = None
            simple_mae = math.inf
            baseline_mae = math.inf
            for strategy, pipeline in candidates:
                pipeline.fit(frame.loc[training], target.loc[training], regressor__sample_weight=train_weights)
                error = float(mean_absolute_error(target.loc[holdout], pipeline.predict(frame.loc[holdout])))
                if strategy == "median":
                    baseline_mae = error
                # Prefer the simpler model unless the more complex one gives a
                # meaningful improvement on data from previously unseen days.
                if selected is None or error < selected_mae - self._improvement_margin:
                    selected = (strategy, pipeline)
                    selected_mae = error
                if strategy != "context" and (
                    simple is None or error < simple_mae - self._improvement_margin
                ):
                    simple = (strategy, pipeline)
                    simple_mae = error

            assert selected is not None
            strategy, pipeline = selected
            pipeline.fit(frame, target, regressor__sample_weight=final_weights)
            fallback_strategy = None
            fallback_pipeline = None
            if strategy == "context" and simple is not None and simple_mae <= self._error_limit:
                fallback_strategy, fallback_pipeline = simple
                fallback_pipeline.fit(frame, target, regressor__sample_weight=final_weights)
            known_categories = {
                name: frozenset(data.loc[direct, name].map(_clean_sensor).dropna())
                for name in categorical
            } if strategy == "context" else {}
            return TrainedModel(
                MODEL_VERSION, self._features, self._timezone,
                tuple(numeric), tuple(categorical), pipeline,
                self._temperature_unit, strategy, int(direct.sum()), int(holdout.sum()),
                selected_mae, baseline_mae, selected_mae <= self._error_limit,
                timestamps.loc[direct].iloc[-1].to_pydatetime(),
                fallback_pipeline, fallback_strategy, known_categories,
                int((~direct).sum()), self._include_sustained,
            )
        except FileNotFoundError:
            _LOGGER.debug("No thermostat training data yet")
        except Exception:
            _LOGGER.exception("Could not train thermostat model")
        return None

    @staticmethod
    def _pipeline(strategy: str, numeric: Sequence[str], categorical: Sequence[str]) -> Pipeline:
        """Construct a conservative candidate predictor."""
        preprocessor = ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median", keep_empty_features=True), [*numeric, *TIME_FEATURES]),
                ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)),
            ]
        )
        regressor = (
            DummyRegressor(strategy="median") if strategy == "median"
            else RandomForestRegressor(n_estimators=64, random_state=42, n_jobs=1, min_samples_leaf=3, max_depth=8)
        )
        return Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])

    def _save_model(self, model: TrainedModel) -> None:
        """Write the model atomically without destroying the previous snapshot."""
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=self._model_path.parent, delete=False) as file:
                temp_path = Path(file.name)
            joblib.dump(model, temp_path)
            os.replace(temp_path, self._model_path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    async def async_predict_temperature(self, sensor_data: Mapping[str, str]) -> float | None:
        """Predict with the currently published model, even during retraining."""
        model = self._model
        if model is None or not self.is_trained:
            return None
        return await self.hass.async_add_executor_job(self._predict_temperature_sync, model, dict(sensor_data))

    @staticmethod
    def _predict_temperature_sync(model: TrainedModel, sensor_data: dict[str, str]) -> float | None:
        try:
            data = pd.DataFrame([sensor_data])
            timestamps = pd.Series(pd.to_datetime([dt_util.utcnow()], utc=True))
            frame = _feature_frame(data, timestamps, model.numeric, model.categorical, model.timezone)
            pipeline = model.pipeline
            if model.strategy == "context" and not MLCore._context_available(model, sensor_data):
                if model.fallback_pipeline is None:
                    return None
                pipeline = model.fallback_pipeline
            result = float(pipeline.predict(frame)[0])
            return result if math.isfinite(result) else None
        except Exception:
            _LOGGER.debug("Could not predict thermostat temperature", exc_info=True)
            return None


    @staticmethod
    def _context_available(model: TrainedModel, sensor_data: Mapping[str, str]) -> bool:
        """Require adequate coverage of known context before trusting a model."""
        usable = 0
        for name in model.numeric:
            value = _clean_sensor(sensor_data.get(name))
            if value is not None:
                try:
                    usable += int(math.isfinite(float(value)))
                except ValueError:
                    pass
        for name in model.categorical:
            value = _clean_sensor(sensor_data.get(name))
            if value in model.known_categories.get(name, frozenset()):
                usable += 1
        total = len(model.numeric) + len(model.categorical)
        return total > 0 and usable >= math.ceil(total * 0.75)
