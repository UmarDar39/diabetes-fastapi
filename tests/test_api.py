import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app.main import app

PAYLOADS = Path(__file__).parent / "payloads"


def load(name):
    return json.loads((PAYLOADS / name).read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # runs startup (loads the model)
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200 and "Welcome" in r.json()["message"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    r = client.get("/model")
    body = r.json()
    assert r.status_code == 200
    assert body["model_name"] == "Random Forest Classifier"
    assert body["n_features"] == 15


def test_predict_diabetic(client):
    r = client.post("/predict", json=load("valid_diabetic.json"))
    body = r.json()
    assert r.status_code == 200
    assert body["predicted_class"] == 1
    assert body["model_name"] == "Random Forest Classifier"


def test_predict_healthy(client):
    r = client.post("/predict", json=load("valid_healthy.json"))
    assert r.status_code == 200
    assert r.json()["predicted_class"] == 0


def test_invalid_values(client):
    r = client.post("/predict", json=load("invalid_values.json"))
    assert r.status_code == 422
    assert r.json()["error"] == "Validation failed"


def test_missing_fields(client):
    r = client.post("/predict", json=load("missing_fields.json"))
    assert r.status_code == 422
    fields = [d["field"] for d in r.json()["details"]]
    assert "hba1c" in fields


def test_unknown_field_rejected(client):
    data = load("valid_diabetic.json"); data["extra"] = 1
    assert client.post("/predict", json=data).status_code == 422


def test_malformed_json(client):
    r = client.post("/predict", content="{bad json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_wrong_method_and_route(client):
    assert client.get("/predict").status_code == 405
    assert client.get("/nope").status_code == 404
