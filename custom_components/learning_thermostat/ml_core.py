"""Train and predict using a consistent, versioned feature schema."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .storage import read_training_snapshot

_LOGGER = logging.getLogger(__name__)
MODEL_VERSION = 1
MIN_SAMPLES = 20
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


class MLCore:
    """Own a model snapshot; run CPU and file work outside the event loop."""

    def __init__(
        self,
        hass: HomeAssistant,
        data_path: str,
        model_path: str,
        *,
        feature_names: Sequence[str],
    ) -> None:
        self.hass = hass
        self._data_path = data_path
        self._model_path = Path(model_path)
        self._features = tuple(sorted(set(feature_names)))
        self._timezone = str(hass.config.time_zone)
        self._model: TrainedModel | None = None
        self._train_lock = asyncio.Lock()

    @property
    def is_trained(self) -> bool:
        """Whether a compatible fitted model is available."""
        return self._model is not None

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
            return True

    def _train_model_sync(self) -> TrainedModel | None:
        try:
            raw = read_training_snapshot(self._data_path)
            data = pd.read_csv(StringIO(raw), dtype=str, keep_default_na=False)
            target = pd.to_numeric(data["target_temperature"], errors="coerce")
            timestamps = pd.to_datetime(data["timestamp"], utc=True, errors="coerce", format="mixed")
            valid = target.notna() & np.isfinite(target) & timestamps.notna()
            data, target, timestamps = data.loc[valid], target.loc[valid], timestamps.loc[valid]
            if len(data) < MIN_SAMPLES:
                _LOGGER.debug("Need %d valid training observations; have %d", MIN_SAMPLES, len(data))
                return None

            numeric: list[str] = []
            categorical: list[str] = []
            for name in self._features:
                if name not in data:
                    continue
                values = data[name].map(_clean_sensor).dropna()
                if values.empty:
                    continue
                if pd.to_numeric(values, errors="coerce").notna().all():
                    numeric.append(name)
                else:
                    categorical.append(name)

            frame = _feature_frame(data, timestamps, numeric, categorical, self._timezone)
            preprocessor = ColumnTransformer(
                [
                    ("num", SimpleImputer(strategy="median", keep_empty_features=True), [*numeric, *TIME_FEATURES]),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
                ]
            )
            pipeline = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)),
                ]
            )
            pipeline.fit(frame, target)
            return TrainedModel(
                MODEL_VERSION, self._features, self._timezone,
                tuple(numeric), tuple(categorical), pipeline,
            )
        except FileNotFoundError:
            _LOGGER.debug("No thermostat training data yet")
        except Exception:
            _LOGGER.exception("Could not train thermostat model")
        return None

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
        if model is None:
            return None
        return await self.hass.async_add_executor_job(self._predict_temperature_sync, model, dict(sensor_data))

    @staticmethod
    def _predict_temperature_sync(model: TrainedModel, sensor_data: dict[str, str]) -> float | None:
        try:
            data = pd.DataFrame([sensor_data])
            timestamps = pd.Series(pd.to_datetime([dt_util.utcnow()], utc=True))
            frame = _feature_frame(data, timestamps, model.numeric, model.categorical, model.timezone)
            result = float(model.pipeline.predict(frame)[0])
            return result if math.isfinite(result) else None
        except Exception:
            _LOGGER.debug("Could not predict thermostat temperature", exc_info=True)
            return None
