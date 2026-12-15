"""Comprehensive real-world use-case & ground-truth test suite for FastAPI + Keras."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.main import FEATURE_COLUMNS, app

client = TestClient(app)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "Student Social Media And Mental Health Impact.csv"


def test_frontend_root_serves_html() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Student Mental Health" in resp.text


def test_health_endpoint_reports_ready() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["artifacts_loaded"] is True
    assert "preprocessor.pkl" in body["expected_files"]
    assert body["metrics"] is not None
    assert body["metrics"]["r2"] > 0.75


def test_four_real_world_student_archetypes_monotonic_ranking() -> None:
    """Verify predictions rank 4 realistic student use cases sensibly from Thriving -> High Risk."""
    archetypes = {
        "1. Thriving Focused Grad": {
            "Age": 24,
            "Gender": "Female",
            "Country": "Canada",
            "Academic_Level": "Graduate",
            "Most_Used_Platform": "LinkedIn",
            "Purpose_Of_Use": "Education",
            "Avg_Daily_Usage_Hours": 1.6,
            "Daily_Unlocks": 72,
            "Study_Hours": 6.5,
            "Physical_Activity_Hours": 2.5,
            "Sleep_Hours_Per_Night": 8.4,
            "Stress_Level": "Low",
        },
        "2. Balanced Undergrad": {
            "Age": 21,
            "Gender": "Male",
            "Country": "India",
            "Academic_Level": "Undergraduate",
            "Most_Used_Platform": "Instagram",
            "Purpose_Of_Use": "Entertainment",
            "Avg_Daily_Usage_Hours": 4.2,
            "Daily_Unlocks": 135,
            "Study_Hours": 4.2,
            "Physical_Activity_Hours": 1.9,
            "Sleep_Hours_Per_Night": 7.1,
            "Stress_Level": "Medium",
        },
        "3. Strained Heavy Scroller": {
            "Age": 20,
            "Gender": "Male",
            "Country": "USA",
            "Academic_Level": "Undergraduate",
            "Most_Used_Platform": "YouTube",
            "Purpose_Of_Use": "Entertainment",
            "Avg_Daily_Usage_Hours": 6.1,
            "Daily_Unlocks": 195,
            "Study_Hours": 2.0,
            "Physical_Activity_Hours": 1.1,
            "Sleep_Hours_Per_Night": 5.8,
            "Stress_Level": "High",
        },
        "4. High-Risk Sleep-Deprived Burnout": {
            "Age": 18,
            "Gender": "Female",
            "Country": "UK",
            "Academic_Level": "High School",
            "Most_Used_Platform": "TikTok",
            "Purpose_Of_Use": "Entertainment",
            "Avg_Daily_Usage_Hours": 8.2,
            "Daily_Unlocks": 255,
            "Study_Hours": 0.9,
            "Physical_Activity_Hours": 0.3,
            "Sleep_Hours_Per_Night": 4.5,
            "Stress_Level": "Very High",
        },
    }

    scores = []
    for label, payload in archetypes.items():
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200, f"Failed for {label}: {resp.text}"
        body = resp.json()
        scores.append(body["predicted_score"])
        assert 1.0 <= body["predicted_score"] <= 10.0
        assert len(body["insights"]) == 4

    # Strictly decreasing scores as lifestyle habits worsen from Thriving -> Burnout
    assert scores[0] > scores[1] > scores[2] > scores[3], f"Expected monotonic drop, got {scores}"
    assert scores[0] >= 7.5  # Thriving
    assert scores[3] <= 5.5  # Strained / High Risk


def test_held_out_ground_truth_accuracy_via_live_api() -> None:
    """Send 50 unseen test-split students through POST /api/predict and verify live MAE < 0.55."""
    df = pd.read_csv(CSV_PATH)
    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0.0)
    X = df[FEATURE_COLUMNS].copy()
    y = df["Mental_Health_Score"].astype(float).values

    _, X_temp, _, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
    _, X_test, _, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

    errors = []
    for idx in range(50):
        row = X_test.iloc[idx].to_dict()
        resp = client.post("/api/predict", json=row)
        assert resp.status_code == 200
        pred = resp.json()["predicted_score"]
        errors.append(abs(float(y_test[idx]) - pred))

    live_mae = float(np.mean(errors))
    assert live_mae < 0.55, f"Live API MAE too high: {live_mae:.4f}"


def test_unseen_country_and_pydantic_validation() -> None:
    """Verify unseen countries work smoothly while impossible hours return HTTP 422."""
    unseen_country_payload = {
        "Age": 22,
        "Gender": "Female",
        "Country": "Iceland",
        "Academic_Level": "Undergraduate",
        "Most_Used_Platform": "WhatsApp",
        "Purpose_Of_Use": "Networking",
        "Avg_Daily_Usage_Hours": 3.0,
        "Daily_Unlocks": 95,
        "Study_Hours": 5.0,
        "Physical_Activity_Hours": 2.0,
        "Sleep_Hours_Per_Night": 7.8,
        "Stress_Level": "Low",
    }
    ok_resp = client.post("/predict", json=unseen_country_payload)
    assert ok_resp.status_code == 200

    bad_payload = {**unseen_country_payload, "Avg_Daily_Usage_Hours": 35.0}
    bad_resp = client.post("/api/predict", json=bad_payload)
    assert bad_resp.status_code == 422
