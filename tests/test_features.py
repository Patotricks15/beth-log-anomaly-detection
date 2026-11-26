import numpy as np
import pandas as pd

from beth_anomaly.data import benign_mask
from beth_anomaly.features import FEATURE_COLUMNS, EventNameFrequency, build_features


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "process_id": [1, 2, 3, 4, 5, 6],
            "thread_id": [1, 2, 3, 4, 5, 6],
            "parent_process_id": [0, 1, 1, 1, 1, 1],
            "user_id": [0, 0, 0, 0, 0, 0],
            "mount_namespace": [1, 1, 1, 1, 1, 1],
            "event_id": [1, 1, 2, 2, 3, 3],
            "args_num": [0, 0, 1, 1, 2, 2],
            "return_value": [0, 0, 0, 0, 0, 0],
            "event_name": ["openat", "openat", "openat", "ptrace", "ptrace", "ptrace"],
            "sus": [0, 0, 0, 1, 1, 1],
            "evil": [0, 0, 0, 1, 1, 0],
        }
    )


def test_frequency_encoding_uses_only_benign_rows() -> None:
    df = _events()
    encoder = EventNameFrequency().fit(df[benign_mask(df)]["event_name"])

    features = build_features(df, encoder)

    assert encoder.frequencies == {"openat": 1.0}
    assert features["event_name_freq"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def test_label_columns_are_never_features() -> None:
    df = _events()
    encoder = EventNameFrequency().fit(df["event_name"])

    features = build_features(df, encoder)

    assert features.columns.tolist() == FEATURE_COLUMNS
    assert not {"sus", "evil"} & set(FEATURE_COLUMNS)
    assert np.isfinite(features.to_numpy()).all()
