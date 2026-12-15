# Student Mental Health Prediction (Deep Learning + FastAPI)

An end-to-end **Deep Learning** web application predicting student **Mental Health Scores** (`0–10`) from social media usage, sleep, study habits, physical activity, and stress indicators.

## Architecture
1. **Dataset (`data/raw/`)**: *Student Social Media And Mental Health Impact* (`5,000` student records × `13` features).
2. **Model Training (`colab/train_mental_health_model.ipynb`)**: Story-driven EDA, leak-free `ColumnTransformer` preprocessing (`StandardScaler`, `OrdinalEncoder`, frequency-capped `OneHotEncoder`), baseline comparisons, and a **TensorFlow / Keras Deep Neural Network** trained in Google Colab.
3. **Exported Artifacts (`artifacts/`)**:
   - `preprocessor.pkl`: Fitted `scikit-learn` preprocessing pipeline.
   - `mental_health_model.keras`: Best-checkpoint Keras regression model.
   - `model_metadata.json`: Feature schema and test-set evaluation metrics.
4. **Backend (`backend/`)**: **FastAPI + Pydantic** REST API serving `/predict` and automatic OpenAPI docs at `/docs`.
5. **Frontend (`frontend/`)**: Responsive **HTML, CSS, and JavaScript** interface for real-time student wellness prediction.

## Workflow
1. Open `colab/train_mental_health_model.ipynb` in **Google Colab**, upload `data/raw/Student Social Media And Mental Health Impact.csv`, and run all cells.
2. Download the exported files (`preprocessor.pkl`, `mental_health_model.keras`, and `model_metadata.json`) into `artifacts/`.
3. Start the FastAPI server locally:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn backend.main:app --reload
   ```
4. Open `http://127.0.0.1:8000` in your browser (or `http://127.0.0.1:8000/docs` for Swagger UI).
