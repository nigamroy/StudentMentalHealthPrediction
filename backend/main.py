"""FastAPI inference server for Student Mental Health Prediction.

Architecture Overview (for students learning Deep Learning + FastAPI)
---------------------------------------------------------------------
1. **Training vs. Serving Separation**:
   Heavy model training happens once in Google Colab (`colab/train_mental_health_model.ipynb`),
   which exports three lightweight files into `artifacts/`:
   - `preprocessor.pkl`: Fitted scikit-learn `ColumnTransformer` (scaling + encoding).
   - `mental_health_model.keras`: Trained TensorFlow/Keras regression neural network.
   - `model_metadata.json` (optional): Test-set evaluation metrics (MAE, RMSE, R²).

2. **Zero-Restart Hot Loading**:
   When `uvicorn backend.main:app --reload` starts, the server tries to load the
   artifacts immediately during the FastAPI `lifespan` startup hook. If you haven't
   downloaded your Colab artifacts yet, the server still boots cleanly and reports
   `"waiting_for_artifacts"`. As soon as you drop the files into `artifacts/`, the
   next request to `/api/health` or `/api/predict` automatically detects and loads
   them—no server restart required!

3. **Leak-Free Inference Pipeline**:
   Incoming JSON -> Pydantic `StudentProfileRequest` validation -> 1-row `pandas.DataFrame`
   with exact training column order -> `preprocessor.transform(df)` ->
   `model.predict(..., verbose=0)` -> clamped `[1.0, 10.0]` wellness score + insights.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import pickle
import threading
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pandas as pd

# Support running either from project root (`uvicorn backend.main:app`)
# or directly inside `backend/` (`uvicorn main:app`).
try:
    from .schemas import HealthResponse, PredictionResponse, StudentProfileRequest
except ImportError:  # pragma: no cover
    from schemas import HealthResponse, PredictionResponse, StudentProfileRequest


# ---------------------------------------------------------------------------
# Path Resolution & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"

PREPROCESSOR_PATH: Path = ARTIFACTS_DIR / "preprocessor.pkl"
MODEL_PATH: Path = ARTIFACTS_DIR / "mental_health_model.keras"
METADATA_PATH: Path = ARTIFACTS_DIR / "model_metadata.json"

EXPECTED_ARTIFACT_FILES: list[str] = [
    "preprocessor.pkl",
    "mental_health_model.keras",
]

MISSING_ARTIFACTS_DETAIL: str = (
    "Model artifacts not found yet. Run colab/train_mental_health_model.ipynb "
    "in Google Colab and place preprocessor.pkl and mental_health_model.keras "
    "into the artifacts/ folder."
)

# Exact 12-column feature order used when fitting `ColumnTransformer` in Colab.
FEATURE_COLUMNS: list[str] = [
    "Age",
    "Gender",
    "Country",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
    "Stress_Level",
]

logger = logging.getLogger("uvicorn.error")


# ---------------------------------------------------------------------------
# Lazy / Hot-Reload-Friendly Artifact Manager
# ---------------------------------------------------------------------------
class ArtifactManager:
    """Thread-safe loader that caches ML artifacts and auto-detects newly added files."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.preprocessor: Any | None = None
        self.model: Any | None = None
        self.metrics: dict[str, Any] | None = None
        self._preprocessor_mtime: int | None = None
        self._model_mtime: int | None = None
        self._metadata_mtime: int | None = None

    @property
    def is_ready(self) -> bool:
        """Return True when both the preprocessor and Keras model are loaded."""
        return self.preprocessor is not None and self.model is not None

    @staticmethod
    def _load_preprocessor(path: Path) -> Any:
        """Load `preprocessor.pkl` using standard `pickle`, falling back to `joblib`.

        Includes a lightweight compatibility shim for `_RemainderColsList` so pickles
        exported from Google Colab (`scikit-learn 1.5/1.6`) load cleanly across newer
        local `scikit-learn` versions too.
        """
        import sklearn.compose._column_transformer as _ct

        if not hasattr(_ct, "_RemainderColsList"):
            _ct._RemainderColsList = type("_RemainderColsList", (list,), {})  # type: ignore[attr-defined]

        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except Exception as pickle_err:
            logger.info(
                "Standard pickle.load failed (%s); trying joblib.load fallback...",
                pickle_err,
            )
            import joblib

            return joblib.load(path)

    @staticmethod
    def _load_keras_model(path: Path) -> Any:
        """Load `mental_health_model.keras` using TensorFlow/Keras.

        Importing TensorFlow lazily here keeps FastAPI startup instantaneous even
        before model artifacts have been placed into `artifacts/`.
        """
        from tensorflow.keras.models import load_model

        return load_model(path)

    @staticmethod
    def _extract_metrics(raw_metadata: dict[str, Any]) -> dict[str, Any] | None:
        """Extract clean evaluation metrics from `model_metadata.json`."""
        if not isinstance(raw_metadata, dict) or not raw_metadata:
            return None

        # Common notebook conventions: nested under "metrics" or "test_metrics".
        for key in ("metrics", "test_metrics", "evaluation_metrics"):
            nested = raw_metadata.get(key)
            if isinstance(nested, dict) and nested:
                return nested

        # Otherwise return scalar metadata/metric fields (excluding bulky feature lists).
        scalar_metrics = {
            k: v
            for k, v in raw_metadata.items()
            if isinstance(v, (int, float, str, bool))
        }
        return scalar_metrics or raw_metadata

    def ensure_loaded(self) -> bool:
        """Attempt to load (or refresh) artifacts from `artifacts/` if present on disk.

        Returns:
            bool: True if both required artifacts are loaded and ready for inference.
        """
        with self._lock:
            # 1. Load or refresh optional metadata JSON whenever present.
            if METADATA_PATH.is_file():
                meta_mtime = METADATA_PATH.stat().st_mtime_ns
                if self._metadata_mtime != meta_mtime:
                    try:
                        raw_meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
                        self.metrics = self._extract_metrics(raw_meta)
                        self._metadata_mtime = meta_mtime
                        logger.info("Loaded model metadata from %s", METADATA_PATH)
                    except Exception as exc:
                        logger.warning("Could not parse %s: %s", METADATA_PATH, exc)
            else:
                self.metrics = None
                self._metadata_mtime = None

            # 2. Verify both required model artifacts exist on disk.
            if not (PREPROCESSOR_PATH.is_file() and MODEL_PATH.is_file()):
                self.preprocessor = None
                self.model = None
                self._preprocessor_mtime = None
                self._model_mtime = None
                return False

            prep_mtime = PREPROCESSOR_PATH.stat().st_mtime_ns
            model_mtime = MODEL_PATH.stat().st_mtime_ns

            # Fast path: already loaded and neither file changed on disk.
            if (
                self.is_ready
                and self._preprocessor_mtime == prep_mtime
                and self._model_mtime == model_mtime
            ):
                return True

            # 3. Load (or hot-reload) preprocessor and Keras neural network.
            try:
                if self.preprocessor is None or self._preprocessor_mtime != prep_mtime:
                    logger.info("Loading scikit-learn preprocessor from %s", PREPROCESSOR_PATH)
                    self.preprocessor = self._load_preprocessor(PREPROCESSOR_PATH)
                    self._preprocessor_mtime = prep_mtime

                if self.model is None or self._model_mtime != model_mtime:
                    logger.info("Loading Keras model from %s", MODEL_PATH)
                    self.model = self._load_keras_model(MODEL_PATH)
                    self._model_mtime = model_mtime

                logger.info("All ML artifacts loaded and ready for predictions!")
                return True
            except Exception as exc:
                logger.exception("Failed to load ML artifacts from %s: %s", ARTIFACTS_DIR, exc)
                self.preprocessor = None
                self.model = None
                self._preprocessor_mtime = None
                self._model_mtime = None
                return False


artifact_manager = ArtifactManager()


# ---------------------------------------------------------------------------
# FastAPI Lifespan & Application Setup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Try loading ML artifacts on server startup without crashing if missing."""
    if artifact_manager.ensure_loaded():
        logger.info("Startup check: artifacts loaded from %s", ARTIFACTS_DIR)
    else:
        logger.warning(
            "Startup check: waiting for artifacts in %s (%s). "
            "Drop them in anytime—no restart required.",
            ARTIFACTS_DIR,
            ", ".join(EXPECTED_ARTIFACT_FILES),
        )
    yield


app = FastAPI(
    title="Student Mental Health Prediction API",
    description=(
        "Deep Learning REST API that predicts a student's Mental Health Score (1–10) "
        "from social media usage, phone unlocks, sleep, study habits, physical activity, "
        "and stress indicators."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow browser frontends (whether served from FastAPI or a separate local dev port)
# to call the API without Cross-Origin Resource Sharing (CORS) errors.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Domain Logic: Wellness Categorization & Personalized Habit Insights
# ---------------------------------------------------------------------------
def categorize_score(score: float) -> tuple[str, str]:
    """Map a numeric wellness score (1.0–10.0) to a category and human summary."""
    if score >= 7.5:
        return (
            "Thriving",
            (
                f"Predicted score: {score:.2f}/10 (Thriving). Your restorative habits "
                "and digital boundaries strongly support long-term mental well-being."
            ),
        )
    if score >= 6.0:
        return (
            "Balanced",
            (
                f"Predicted score: {score:.2f}/10 (Balanced). Your daily routine maintains "
                "steady mental wellness, with a few targeted habits that could boost resilience."
            ),
        )
    if score >= 4.8:
        return (
            "Strained",
            (
                f"Predicted score: {score:.2f}/10 (Strained). Digital overload, stress, or "
                "recovery gaps appear to be weighing on your day-to-day mental energy."
            ),
        )
    return (
        "High Risk",
        (
            f"Predicted score: {score:.2f}/10 (High Risk). Your current routine shows heavy "
            "strain—prioritizing sleep, stress relief, and screen breaks is strongly recommended, "
            "alongside reaching out to campus wellness support if you feel overwhelmed."
        ),
    )


def build_habit_insights(profile: StudentProfileRequest) -> list[str]:
    """Generate 3–4 concise, personalized habit insights from the student's inputs.

    Priority notes (areas needing attention) are surfaced first, followed by
    positive habit reinforcements so every student receives 4 tailored takeaways.
    """
    priority_notes: list[str] = []
    positive_notes: list[str] = []

    # 1. Screen time & platform purpose
    usage = profile.Avg_Daily_Usage_Hours
    platform = profile.Most_Used_Platform
    purpose = profile.Purpose_Of_Use
    if usage >= 5.5:
        priority_notes.append(
            f"Screen time is high at {usage:.1f} hrs/day on {platform} ({purpose.lower()}); "
            "setting an app timer to trim 60–90 minutes can meaningfully reduce digital fatigue."
        )
    elif usage >= 3.5:
        priority_notes.append(
            f"At {usage:.1f} hrs/day on {platform}, try keeping the last 45 minutes before bed "
            "screen-free so late scrolling does not cut into deep rest."
        )
    else:
        positive_notes.append(
            f"Keeping {platform} usage around {usage:.1f} hrs/day ({purpose.lower()}) reflects "
            "healthy intentionality and leaves room for offline recovery."
        )

    # 2. Sleep duration
    sleep = profile.Sleep_Hours_Per_Night
    if sleep < 6.5:
        priority_notes.append(
            f"Averaging {sleep:.1f} hrs of sleep per night creates a recovery deficit; "
            "gradually shifting bedtime 45–60 minutes earlier is one of the fastest mood boosters."
        )
    elif sleep > 9.5:
        priority_notes.append(
            f"Sleeping {sleep:.1f} hrs/night can sometimes signal exhaustion or irregular schedules—"
            "anchoring a consistent wake-up time helps stabilize daytime energy."
        )
    else:
        positive_notes.append(
            f"Your {sleep:.1f} hrs/night sleep routine falls in the restorative 7–9 hr window "
            "that protects focus and emotional regulation."
        )

    # 3. Stress level & phone unlock frequency
    unlocks = profile.Daily_Unlocks
    stress = profile.Stress_Level
    if stress in ("High", "Very High"):
        priority_notes.append(
            f"Reporting '{stress}' daily stress puts extra load on mental bandwidth—schedule short "
            "decompression breaks (breathing walks, peer check-ins, or campus counseling) between tasks."
        )
    elif stress == "Low":
        positive_notes.append(
            "Maintaining a low daily stress level provides a strong cushion against academic pressure."
        )

    if unlocks >= 160:
        priority_notes.append(
            f"Checking your phone {unlocks} times/day fragments attention; batching non-urgent "
            "notifications into 2–3 check-in windows can calm mental restlessness."
        )
    elif unlocks <= 90:
        positive_notes.append(
            f"At {unlocks} unlocks/day, you avoid constant context-switching and protect deep focus."
        )

    # 4. Physical activity & study balance
    exercise = profile.Physical_Activity_Hours
    study = profile.Study_Hours
    if exercise < 1.0:
        priority_notes.append(
            f"With {exercise:.1f} hrs/day of physical activity, adding even a 25-minute brisk walk "
            "or stretch session can lower stress hormones and improve sleep quality."
        )
    else:
        positive_notes.append(
            f"Logging {exercise:.1f} hrs/day of physical activity acts as a reliable natural buffer "
            "against stress and screen fatigue."
        )

    if study > 8.5:
        priority_notes.append(
            f"Studying {study:.1f} hrs/day increases burnout risk—use structured Pomodoro blocks "
            "with genuine offline rest breaks."
        )
    elif study < 1.5:
        priority_notes.append(
            f"At {study:.1f} hrs/day of study time, pairing a consistent 60-minute focus block with "
            "phone-in-another-room mode can ease last-minute academic stress."
        )
    else:
        positive_notes.append(
            f"Your {study:.1f} hrs/day study pace balances academic progress without crowding out rest."
        )

    combined = priority_notes + positive_notes
    return combined[:4]


def run_prediction(profile: StudentProfileRequest) -> PredictionResponse:
    """Validate artifact availability, preprocess features, run Keras inference, and format output."""
    if not artifact_manager.ensure_loaded():
        raise HTTPException(status_code=503, detail=MISSING_ARTIFACTS_DETAIL)

    # Step 1: Assemble a 1-row DataFrame in the exact column order seen during training.
    payload = profile.model_dump()
    input_df = pd.DataFrame(
        [[payload[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )

    # Step 2: Apply the fitted scikit-learn ColumnTransformer (scaling + encoding).
    # Note: We call `.transform()` (never `.fit_transform()`) at inference time!
    X_transformed = artifact_manager.preprocessor.transform(input_df)
    if hasattr(X_transformed, "toarray"):
        # Convert sparse matrix output (if any) to a dense NumPy array for Keras.
        X_transformed = X_transformed.toarray()

    # Step 3: Run forward pass through the trained Keras regression network.
    raw_score = float(
        artifact_manager.model.predict(X_transformed, verbose=0).squeeze()
    )

    # Step 4: Clamp regression output to valid [1.0, 10.0] scale and round to 2 decimals.
    predicted_score = round(max(1.0, min(10.0, raw_score)), 2)

    # Step 5: Map numeric score to a wellness tier and generate personalized insights.
    category, summary = categorize_score(predicted_score)
    insights = build_habit_insights(profile)

    return PredictionResponse(
        predicted_score=predicted_score,
        max_score=10.0,
        category=category,
        summary=summary,
        insights=insights,
        model_metrics=artifact_manager.metrics,
    )


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get(
    "/api/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check API readiness and model artifact status",
)
def health_check() -> HealthResponse:
    """Return whether `preprocessor.pkl` and `mental_health_model.keras` are loaded.

    Also triggers a lazy check of `artifacts/` so newly downloaded Colab files
    are picked up automatically without restarting Uvicorn.
    """
    loaded = artifact_manager.ensure_loaded()
    return HealthResponse(
        status="ready" if loaded else "waiting_for_artifacts",
        artifacts_loaded=loaded,
        expected_files=EXPECTED_ARTIFACT_FILES,
        metrics=artifact_manager.metrics,
    )


@app.post(
    "/api/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict student mental health score from lifestyle & social media habits",
)
def predict_api(profile: StudentProfileRequest) -> PredictionResponse:
    """Primary JSON endpoint consumed by the frontend web application."""
    return run_prediction(profile)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict student mental health score (convenience alias for /api/predict)",
)
def predict_root_alias(profile: StudentProfileRequest) -> PredictionResponse:
    """Alias route supporting direct calls to `POST /predict`."""
    return run_prediction(profile)


# ---------------------------------------------------------------------------
# Static Frontend Mount (MUST be registered AFTER all API routes!)
# ---------------------------------------------------------------------------
# Mounting at "/" last ensures `/docs`, `/openapi.json`, `/api/health`,
# `/api/predict`, and `/predict` always take precedence over static file lookup.
if FRONTEND_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )
