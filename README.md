# CEM729-week-11 – Model Deployment

End-to-end ML pipeline on the California Housing dataset:

1. Train three models (Linear Regression, Random Forest, XGBoost) configured in `config/params.yaml`
2. Track parameters and metrics (R², RMSE) with **MLflow**
3. Save the best model (highest R²) to `models/best_model.pkl` with joblib
4. Serve predictions with **FastAPI** (`app/api.py`) and a **Streamlit** UI (`app/streamlit_app.py`)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the pipeline

Run these from the repository root:

```bash
python -m src.train                                   # train, log to MLflow, save best model
mlflow ui                                             # view experiments at http://127.0.0.1:5000
uvicorn app.api:app --reload --host 0.0.0.0 --port 8000   # API docs at http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py                    # web UI at http://localhost:8501
```

## Example API request

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"MedInc": 8.3, "HouseAge": 41, "AveRooms": 6.98, "AveBedrms": 1.02, "Population": 322, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}'
```
