# Diabetes Prediction API (FastAPI)

REST API that serves the best-performing model from Assignment 1 (**Random Forest**, trained on a Min-Max
scaled, SMOTE-balanced training set) to predict whether a patient has diabetes.

## Features

- FastAPI with automatic interactive docs (`/docs`)
- Pydantic validation of all 15 patient fields (types and medical value ranges)
- Model + Min-Max scaler loaded once at startup
- Clean JSON error responses (422 for invalid input, 503 if the model is not loaded, 500 for unexpected errors)
- Automated tests (pytest) and curl test cases

## Project Structure

```
diabetes-fastapi/
├── app/
│   ├── main.py            # FastAPI app and endpoints
│   ├── schemas.py         # Pydantic request/response schemas
│   └── model_service.py   # loads model + scaler, runs predictions
├── models/
│   ├── random_forest.pkl      # trained model (from Assignment 1)
│   ├── minmax_scaler.pkl      # fitted scaler (from Assignment 1)
│   └── model_metadata.json
├── tests/
│   ├── payloads/          # JSON files used by curl and pytest
│   └── test_api.py
├── requirements.txt
└── README.md
```

## Why Random Forest?

In Assignment 1 all models were evaluated on the untouched test set:

| Model               | Accuracy   | Precision  | Recall     |
| ------------------- | ---------- | ---------- | ---------- |
| Logistic Regression | 0.9600     | 0.9856     | 0.9520     |
| **Random Forest**   | **1.0000** | **1.0000** | **1.0000** |
| KNN                 | 0.9010     | 0.9566     | 0.8870     |

Random Forest scored highest on every metric, so it is the deployed model. (Perfect scores are due to the dataset being synthetic.)

## Installation

```bash
git clone <https://github.com/UmarDar39/diabetes-fastapi.git>
cd diabetes-fastapi
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn app.main:app --reload
```

API: http://127.0.0.1:8000 | Docs: http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint   | Description                          |
| ------ | ---------- | ------------------------------------ |
| GET    | `/`        | Welcome message                      |
| GET    | `/health`  | API / model status                   |
| GET    | `/model`   | Information about the deployed model |
| POST   | `/predict` | Predict diabetes from patient data   |

### Input fields for `/predict`

| Field                   | Type  | Allowed range        |
| ----------------------- | ----- | -------------------- |
| age                     | int   | 1 – 120              |
| sex                     | int   | 0 = female, 1 = male |
| bmi                     | float | 10 – 70              |
| systolic_bp             | int   | 60 – 260             |
| diastolic_bp            | int   | 30 – 160             |
| fasting_glucose         | int   | 30 – 600             |
| hba1c                   | float | 3 – 20               |
| fasting_insulin         | float | 0 – 500              |
| total_cholesterol       | int   | 50 – 500             |
| hdl                     | int   | 5 – 150              |
| ldl                     | int   | 5 – 400              |
| triglycerides           | int   | 10 – 2000            |
| smoker                  | int   | 0 or 1               |
| physically_active       | int   | 0 or 1               |
| family_history_diabetes | int   | 0 or 1               |

Unknown extra fields are rejected.

## Example curl Commands

(On Windows use `curl.exe`; run from the project folder while the server is running.)

**1. Health check**

```bash
curl.exe http://127.0.0.1:8000/health
```

```json
{ "status": "ok", "model_loaded": true }
```

**2. Welcome message**

```bash
curl.exe http://127.0.0.1:8000/
```

**3. Model information**

```bash
curl.exe http://127.0.0.1:8000/model
```

**4. Valid prediction**

```bash
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @tests/payloads/valid_diabetic.json
```

```json
{
  "model_name": "Random Forest Classifier",
  "predicted_class": 1,
  "predicted_label": "Diabetes",
  "probability_diabetes": 0.99
}
```

**5. Another valid prediction (healthy patient)**

```bash
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @tests/payloads/valid_healthy.json
```

```json
{
  "model_name": "Random Forest Classifier",
  "predicted_class": 0,
  "predicted_label": "No diabetes",
  "probability_diabetes": 0.0
}
```

**6. Invalid values** (negative age, sex = 3, text in `hba1c`)

```bash
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @tests/payloads/invalid_values.json
```

```json
{
  "error": "Validation failed",
  "details": [
    {
      "field": "age",
      "message": "Input should be greater than or equal to 1",
      "type": "greater_than_equal"
    },
    {
      "field": "sex",
      "message": "Input should be less than or equal to 1",
      "type": "less_than_equal"
    },
    {
      "field": "hba1c",
      "message": "Input should be a valid number, unable to parse string as a number",
      "type": "float_parsing"
    }
  ]
}
```

**7. Missing fields**

```bash
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @tests/payloads/missing_fields.json
```

Returns HTTP 422 with `"Field required"` for every missing field.

## Automated Tests

```bash
python -m pytest -v
```

10 tests cover all endpoints, valid predictions, invalid values, missing fields, unknown fields, malformed JSON, and wrong routes/methods.

## HTTP Status Codes

| Code      | Meaning                      |
| --------- | ---------------------------- |
| 200       | Success                      |
| 422       | Invalid or missing input     |
| 404 / 405 | Unknown route / wrong method |
| 503       | Model not loaded             |
| 500       | Unexpected prediction error  |

## Disclaimer

Educational project using synthetic data. Not for real medical decisions.
