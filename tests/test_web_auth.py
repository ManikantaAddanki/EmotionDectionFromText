"""Tests for Flask authentication (register/login/logout) and prediction routes."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.app import create_app
from src.predict import DEFAULT_MODEL_DIR


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(
        db_path=tmp_path / "test_app.db",
        model_dir=DEFAULT_MODEL_DIR,
        testing=True,
    )
    with app.test_client() as test_client:
        yield test_client


def test_protected_routes_require_login(client) -> None:
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]

    api_resp = client.post("/api/predict", json={"text": "I am very happy today!"})
    assert api_resp.status_code == 401


def test_register_validation_and_duplicate_checks(client) -> None:
    mismatch = client.post(
        "/register",
        data={
            "username": "alice",
            "email": "alice@example.com",
            "password": "secret123",
            "confirm_password": "different",
        },
        follow_redirects=True,
    )
    assert b"Passwords do not match" in mismatch.data

    ok = client.post(
        "/register",
        data={
            "username": "alice",
            "email": "alice@example.com",
            "password": "secret123",
            "confirm_password": "secret123",
        },
        follow_redirects=True,
    )
    assert ok.status_code == 200
    assert b"Signed in as" in ok.data
    assert b"alice" in ok.data

    client.post("/logout", follow_redirects=True)

    dup = client.post(
        "/register",
        data={
            "username": "alice",
            "email": "other@example.com",
            "password": "secret123",
            "confirm_password": "secret123",
        },
        follow_redirects=True,
    )
    assert b"already taken" in dup.data


def test_login_logout_predict_and_history(client) -> None:
    client.post(
        "/register",
        data={
            "username": "bob_ml",
            "email": "bob@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    client.post("/logout")

    bad_login = client.post(
        "/login",
        data={"identifier": "bob_ml", "password": "wrongpassword"},
        follow_redirects=True,
    )
    assert b"Invalid username/email or password" in bad_login.data

    good_login = client.post(
        "/login",
        data={"identifier": "bob@example.com", "password": "password123"},
        follow_redirects=True,
    )
    assert good_login.status_code == 200
    assert b"Emotion Detection from Text" in good_login.data

    form_pred = client.post(
        "/",
        data={"text": "Wow! This is amazing!"},
        follow_redirects=True,
    )
    assert form_pred.status_code == 200
    assert b"Surprise" in form_pred.data
    assert b"Recent Predictions" in form_pred.data

    api_pred = client.post(
        "/api/predict",
        json={"text": "I am scared of the result."},
    )
    assert api_pred.status_code == 200
    payload = api_pred.get_json()
    assert payload["emotion"] == "Fear"
    assert payload["confidence"] is not None

    cleared = client.post("/history/clear", follow_redirects=True)
    assert b"Prediction history cleared" in cleared.data
