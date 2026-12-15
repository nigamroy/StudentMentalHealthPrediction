"""Pydantic schemas for the Student Mental Health Prediction API.

Why do we use Pydantic schemas in a Deep Learning API?
------------------------------------------------------
Neural networks expect clean, properly typed, and bounded numerical/categorical
inputs matching the exact distribution they were trained on. Pydantic validates
every incoming JSON payload *before* it reaches our scikit-learn preprocessor or
Keras model—automatically rejecting invalid categories or impossible values
(like 30 hours of screen time in a 24-hour day) with clear HTTP 422 errors, and
auto-generating interactive Swagger documentation at `/docs`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StudentProfileRequest(BaseModel):
    """Input payload representing one student's lifestyle and social media habits.

    The 12 fields match the exact feature columns of
    `Student Social Media And Mental Health Impact.csv` (excluding the target
    column `Mental_Health_Score`).
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {
                    "Age": 21,
                    "Gender": "Female",
                    "Country": "India",
                    "Academic_Level": "Undergraduate",
                    "Most_Used_Platform": "Instagram",
                    "Purpose_Of_Use": "Entertainment",
                    "Avg_Daily_Usage_Hours": 4.5,
                    "Daily_Unlocks": 145,
                    "Study_Hours": 3.5,
                    "Physical_Activity_Hours": 1.8,
                    "Sleep_Hours_Per_Night": 7.0,
                    "Stress_Level": "Medium",
                }
            ]
        },
    )

    Age: int = Field(
        default=21,
        ge=13,
        le=60,
        description="Student's age in years (between 13 and 60).",
        examples=[21],
    )
    Gender: Literal["Male", "Female"] = Field(
        ...,
        description="Gender category as encoded in the training dataset.",
        examples=["Female"],
    )
    Country: str = Field(
        default="India",
        min_length=2,
        max_length=60,
        description=(
            "Student's country of residence. Unseen or low-frequency countries "
            "are safely grouped by the fitted OneHotEncoder."
        ),
        examples=["India"],
    )
    Academic_Level: Literal["High School", "Undergraduate", "Graduate"] = Field(
        ...,
        description="Current stage of academic enrollment.",
        examples=["Undergraduate"],
    )
    Most_Used_Platform: Literal[
        "Instagram",
        "TikTok",
        "Facebook",
        "LinkedIn",
        "YouTube",
        "Twitter",
        "Snapchat",
        "WhatsApp",
        "LINE",
        "VKontakte",
        "KakaoTalk",
        "WeChat",
    ] = Field(
        ...,
        description="Primary social media platform where the student spends the most time.",
        examples=["Instagram"],
    )
    Purpose_Of_Use: Literal["Entertainment", "Education", "Networking", "News"] = Field(
        ...,
        description="Main motivation for using social media.",
        examples=["Entertainment"],
    )
    Avg_Daily_Usage_Hours: float = Field(
        default=4.5,
        ge=0.0,
        le=24.0,
        description="Average hours spent on social media per day (0 to 24 hours).",
        examples=[4.5],
    )
    Daily_Unlocks: int = Field(
        default=145,
        ge=0,
        le=1000,
        description="Approximate number of times the phone is unlocked each day.",
        examples=[145],
    )
    Study_Hours: float = Field(
        default=3.5,
        ge=0.0,
        le=20.0,
        description="Average hours dedicated to focused studying or coursework per day.",
        examples=[3.5],
    )
    Physical_Activity_Hours: float = Field(
        default=1.8,
        ge=0.0,
        le=12.0,
        description="Average daily hours spent exercising, walking, or playing sports.",
        examples=[1.8],
    )
    Sleep_Hours_Per_Night: float = Field(
        default=7.0,
        ge=1.0,
        le=16.0,
        description="Average hours of sleep per night.",
        examples=[7.0],
    )
    Stress_Level: Literal["Low", "Medium", "High", "Very High"] = Field(
        ...,
        description="Self-reported perceived daily stress level.",
        examples=["Medium"],
    )


class PredictionResponse(BaseModel):
    """Structured mental health prediction and habit feedback returned by `/api/predict`."""

    predicted_score: float = Field(
        ...,
        description="Predicted Mental Health Score clamped to [1.0, 10.0] and rounded to 2 decimals.",
        examples=[6.85],
    )
    max_score: float = Field(
        default=10.0,
        description="Maximum possible score on the mental wellness scale.",
        examples=[10.0],
    )
    category: str = Field(
        ...,
        description='Wellness tier: "Thriving", "Balanced", "Strained", or "High Risk".',
        examples=["Balanced"],
    )
    summary: str = Field(
        ...,
        description="Human-readable interpretation of the predicted mental health score.",
        examples=[
            "Your predicted wellness score is 6.85/10 (Balanced). Your daily routine "
            "supports steady mental well-being, with room for small digital-habit adjustments."
        ],
    )
    insights: list[str] = Field(
        ...,
        description="3 to 4 personalized, actionable habit insights tailored to the student's inputs.",
        examples=[
            [
                "4.5 hrs/day on Instagram for Entertainment is moderate; try a 30-minute evening cutoff to protect wind-down time.",
                "7.0 hrs of sleep per night gives you a solid baseline—aiming for 7.5–8 hrs can sharpen focus and mood stability.",
                "1.8 hrs/day of physical activity is a strong protective buffer against academic and digital fatigue.",
            ]
        ],
    )
    model_metrics: dict[str, Any] | None = Field(
        default=None,
        description="Optional test-set evaluation metrics loaded from `artifacts/model_metadata.json`.",
    )


class HealthResponse(BaseModel):
    """Readiness probe payload returned by `GET /api/health`."""

    status: str = Field(
        ...,
        description='Service readiness state: "ready" or "waiting_for_artifacts".',
        examples=["ready"],
    )
    artifacts_loaded: bool = Field(
        ...,
        description="True when both `preprocessor.pkl` and `mental_health_model.keras` are loaded in memory.",
        examples=[True],
    )
    expected_files: list[str] = Field(
        ...,
        description="Required model artifact filenames expected inside the `artifacts/` directory.",
        examples=[["preprocessor.pkl", "mental_health_model.keras"]],
    )
    metrics: dict[str, Any] | None = Field(
        default=None,
        description="Optional evaluation metrics from `artifacts/model_metadata.json` if present.",
    )
