# Quick ML — Iris Classifier

A compact but complete machine-learning project: it loads the Iris dataset,
standard-scales the features, trains **two** models (Random Forest and Logistic
Regression), compares them by cross-validated accuracy, saves the better one,
and serves predictions over a **FastAPI** REST API. Ships with Docker support,
a virtual-environment workflow, Windows batch files, and unit tests.

## Project structure

```
py-machinelearning/
├── src/
│   ├── __init__.py
│   ├── train.py         # Train + compare 2 models, save the best
│   └── evaluate.py      # Evaluate the saved model (report + confusion matrix)
├── api/
│   ├── __init__.py
│   ├── main.py          # FastAPI app (/health, /metadata, /predict)
│   └── schemas.py       # Pydantic request/response models
├── tests/
│   ├── __init__.py
│   └── test_api.py      # Training + API integration tests
├── models/              # Generated artifacts (git-ignored)
├── Dockerfile
├── requirements.txt
├── setup_venv.bat       # Create venv + install deps
├── run_train.bat        # Train and save the model
├── run_api.bat          # Serve the API
├── run_tests.bat        # Run the test suite
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.10+ on PATH
- Windows (batch files provided); equivalent commands shown below for other shells

## Setup & run (Windows)

```bat
setup_venv.bat     :: create venv and install dependencies
run_train.bat      :: train models, save best to .\models\model.joblib
run_api.bat        :: serve at http://127.0.0.1:8000
run_tests.bat      :: run pytest
```

Each batch file activates the virtual environment, runs its command, then
deactivates it.

## Setup & run (manual / other shells)

```bash
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt

python -m src.train        # train
python -m src.evaluate     # optional: detailed evaluation report
uvicorn api.main:app --reload
pytest -v
deactivate
```

## Using the API

Interactive docs (Swagger UI): <http://127.0.0.1:8000/docs>

| Method | Path        | Description                                  |
|--------|-------------|----------------------------------------------|
| GET    | `/health`   | Liveness + whether a model is loaded         |
| GET    | `/metadata` | Best model, CV scores, class names           |
| POST   | `/predict`  | Predict species + confidence for one sample  |

Example prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict ^
     -H "Content-Type: application/json" ^
     -d "{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}"
```

Response:

```json
{
  "predicted_class": "setosa",
  "predicted_index": 0,
  "confidence": 1.0,
  "probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}
}
```

## Docker

```bash
docker build -t quick-ml .
docker run -p 8000:8000 quick-ml
```

The model is trained during the image build, so the container is ready to serve
immediately.

## Notes

- `venv/` and `models/` are git-ignored — regenerate them with the batch files.
- The winning model is chosen by 5-fold CV accuracy on the training split, then
  refit and scored on a held-out test split.
