"""Per-event feature construction shared by training, evaluation and the API."""

import pandas as pd

NUMERIC_FEATURES = [
    "process_id",
    "thread_id",
    "parent_process_id",
    "user_id",
    "mount_namespace",
    "event_id",
    "args_num",
    "return_value",
]
FEATURE_COLUMNS = [*NUMERIC_FEATURES, "event_name_freq"]


class EventNameFrequency:
    """Relative frequency of each event name, estimated on benign training events only."""

    def __init__(self) -> None:
        self.frequencies: dict[str, float] | None = None

    def fit(self, event_names: pd.Series) -> "EventNameFrequency":
        self.frequencies = event_names.value_counts(normalize=True).to_dict()
        return self

    def transform(self, event_names: pd.Series) -> pd.Series:
        if self.frequencies is None:
            raise RuntimeError("EventNameFrequency must be fitted before transform")
        return event_names.map(self.frequencies).fillna(0.0).astype(float)


def build_features(df: pd.DataFrame, encoder: EventNameFrequency) -> pd.DataFrame:
    """Return the model input matrix; label and free-text columns are never read."""
    numeric = df[NUMERIC_FEATURES].astype(float)
    return numeric.assign(event_name_freq=encoder.transform(df["event_name"]))[FEATURE_COLUMNS]
