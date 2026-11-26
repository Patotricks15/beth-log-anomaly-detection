import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from beth_anomaly.api import create_app
from beth_anomaly.features import EventNameFrequency, build_features
from beth_anomaly.train import fit_isolation_forest, save_bundle

EVENT = {
    "process_id": 381,
    "thread_id": 7337,
    "parent_process_id": 1,
    "user_id": 100,
    "mount_namespace": 4026532231,
    "event_id": 157,
    "args_num": 5,
    "return_value": 0,
    "event_name": "prctl",
}


@pytest.fixture
def model_path(tmp_path):
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {
            key: rng.integers(0, 1000, n)
            for key in EVENT
            if key != "event_name"
        }
    )
    df["event_name"] = rng.choice(["prctl", "close", "openat"], n)
    encoder = EventNameFrequency().fit(df["event_name"])
    model = fit_isolation_forest(build_features(df, encoder))
    path = tmp_path / "model.joblib"
    save_bundle({"model": model, "encoder": encoder, "threshold": 0.6}, path)
    return path


def test_health_and_score_response_shape(model_path) -> None:
    with TestClient(create_app(model_path)) as client:
        assert client.get("/health").json() == {"status": "ok"}

        response = client.post("/score", json=EVENT)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"anomaly_score", "is_anomaly", "threshold"}
    assert isinstance(body["anomaly_score"], float)
    assert isinstance(body["is_anomaly"], bool)
    assert body["threshold"] == 0.6


def test_missing_field_returns_422(model_path) -> None:
    payload = {key: value for key, value in EVENT.items() if key != "event_name"}
    with TestClient(create_app(model_path)) as client:
        response = client.post("/score", json=payload)

    assert response.status_code == 422


def test_missing_model_file_fails_at_startup(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        with TestClient(create_app(tmp_path / "absent.joblib")):
            pass
