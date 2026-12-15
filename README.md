# Student Mental Health Prediction (Deep Learning + FastAPI)

An end-to-end **Deep Learning** web application that predicts a student's **Mental Health Wellness Score (`0–10`)** from daily social media screen time, phone unlock frequency, sleep duration, physical activity, study workload, and perceived stress—presented through a calming **MindSpace** interface with a three-step check-in, quick sample presets, a visual well-being report (wellness index gauge, daily rhythm chart, habit comparison bars, 5-pillar balance radar), personalized reflections, and gentle self-care tips.

![MindSpace Student Mental Health Dashboard](./docs/dashboard-preview-v4.png)

---

## System Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline: Training"]
        direction TB
        A["CSV Dataset<br/>5,000 rows x 13 columns"] --> B["Preprocessing<br/>StandardScaler / OrdinalEncoder / OneHotEncoder"]
        B --> C["Keras MLP<br/>128 -> 64 -> 32 -> 1"]
        C --> D["Exported Artifacts<br/>preprocessor.pkl<br/>mental_health_model.keras<br/>model_metadata.json"]
    end

    subgraph SERVER["Online: FastAPI Server"]
        direction TB
        E["Pydantic validation<br/>12 input fields"] --> F["Preprocessor.transform()"]
        F --> G["Keras model.predict()"]
        G --> H["Score clamp 1-10<br/>Category + habit insights"]
    end

    subgraph BROWSER["Browser: MindSpace UI"]
        direction TB
        I["3-step check-in form<br/>or sample preset"] --> J["GET /api/health<br/>POST /api/predict"]
        J --> K["Well-being report<br/>gauge / daily rhythm / bars / radar<br/>reflections / self-care tips"]
    end

    D --> E
    I --> J
    J --> E
    H --> K
```

A prediction travels through these steps:

1. The browser form sends 12 fields to `POST /api/predict`.
2. Pydantic checks types and ranges. Bad input returns HTTP 422.
3. The saved `preprocessor.pkl` scales and encodes the row with the exact training rules.
4. The saved Keras model runs one forward pass and returns a score.
5. The server clamps the score to `1–10`, assigns a category, and adds habit insights.
6. The UI renders the score, charts, radar, and reflections.

---

## Repository Structure

```text
StudentMentalHealthPrediction/
├── colab/
│   └── train_mental_health_model.ipynb     # 15-cell educational Google Colab notebook
├── scripts/
│   └── train_model.py                      # Reproducible CLI training & artifact export script
├── data/
│   └── raw/
│       └── Student Social Media And Mental Health Impact.csv
├── artifacts/
│   ├── preprocessor.pkl                    # Pickled scikit-learn ColumnTransformer
│   ├── mental_health_model.keras           # Trained TensorFlow/Keras 3-layer Deep Neural Network
│   └── model_metadata.json                 # Held-out test-set metrics & feature schema
├── backend/
│   ├── main.py                             # FastAPI server with zero-restart artifact hot-loading
│   └── schemas.py                          # Pydantic v2 validation schemas for all 12 inputs
├── frontend/
│   ├── assets/
│   │   └── hero-mindful.jpg                # Hero illustration for the dashboard
│   ├── index.html                          # 3-step check-in form, sample presets, report and self-care sections
│   ├── styles.css                          # MindSpace design system and responsive layout
│   └── script.js                           # /api/health probe, /api/predict call, sliders, SVG gauge and charts
├── docs/
│   └── dashboard-preview-v4.png            # Full-page screenshot used in this README
├── tests/
│   └── test_api.py                         # Automated end-to-end FastAPI + Keras integration tests
├── requirements.txt
└── README.md
```

---

## Deep Learning Pipeline & Key Engineering Decisions

1. **Data Hygiene Audit:** Verified zero null entries across `5,000` student records and clipped physically impossible negative values in `Physical_Activity_Hours` (`-0.4 → 0.0`). The file also has `2` duplicate rows, which were kept.
2. **Strict Leak-Free Splitting:** Split into **`70%` Train (`3,500`) / `15%` Validation (`750`) / `15%` Test (`750`)** *before* fitting any scalers or encoders.
3. **Preprocessing (`preprocessor.pkl`):**
   - `StandardScaler` on the `6` continuous numeric features.
   - `OrdinalEncoder` preserving rank order on `Academic_Level` and `Stress_Level`.
   - `OneHotEncoder(min_frequency=25, handle_unknown="infrequent_if_exist")` on nominal features. The dataset has `111` distinct countries; the `83` with fewer than `25` rows are grouped into one infrequent bucket, and unseen countries at inference time map to the same bucket.
4. **Keras Deep Neural Network (`mental_health_model.keras`):**
   - `Input` → `Dense(128) + BatchNorm + ReLU + Dropout(0.20)` → `Dense(64) + BatchNorm + ReLU + Dropout(0.15)` → `Dense(32, ReLU)` → `Dense(1, Linear)`.
   - Trained with **`Adam`** (`lr=1e-3`), **`Huber` loss**, **`ReduceLROnPlateau`**, and **`EarlyStopping(restore_best_weights=True)`**.

### Held-Out Test Set Benchmark (`750` Unseen Students)

| Model | $R^2$ Score | MAE (Points) | RMSE (Points) | Within $\pm 0.5$ Pts |
| :--- | :---: | :---: | :---: | :---: |
| Naive Mean Baseline | `-0.0051` | `1.0924` | `1.2994` | `24.93%` |
| Ridge Linear Regression | `0.7862` | `0.4756` | `0.5993` | `60.00%` |
| **Keras Deep Neural Network (MLP)** | **`0.8415`** | **`0.3948`** | **`0.5160`** | **`70.93%`** |
| Random Forest Benchmark (200 trees) | `0.9143` | `0.2781` | `0.3793` | `83.60%` |

The Random Forest scores higher on this dataset. The Keras model is the one deployed, because the goal of the project is to build and serve a deep learning model. The deployed model's metrics are stored in `artifacts/model_metadata.json` and returned by `GET /api/health`.

---

## Quick Start (Local Web Application)

> **Note:** TensorFlow requires **Python 3.10–3.12**. Using [`uv`](https://docs.astral.sh/uv/) automatically creates an isolated Python 3.12 virtual environment. The Colab notebook also uses `matplotlib` and `seaborn` for its EDA charts. Install them with `.venv/bin/pip install matplotlib seaborn` if you run the notebook locally.

```bash
# 1. Create Python 3.12 virtual environment & install dependencies
uv venv --python 3.12 --seed .venv
.venv/bin/pip install -r requirements.txt

# 2. (Option A) Drop your downloaded Google Colab files into artifacts/
#    OR (Option B) Run training locally in one command:
.venv/bin/python scripts/train_model.py

# 3. Run automated API tests
.venv/bin/python -m pytest -v tests/test_api.py

# 4. Launch the FastAPI + Frontend web server
.venv/bin/uvicorn backend.main:app --reload
```

Open **`http://127.0.0.1:8000`** for the interactive web app, or **`http://127.0.0.1:8000/docs`** for Swagger UI.

> *Disclaimer: Educational deep learning portfolio project — not intended for clinical diagnosis or medical advice.*
