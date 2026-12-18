"""Pydantic schemas: validate incoming patient data and shape API responses."""
from typing import Dict, List
from pydantic import BaseModel, ConfigDict, Field


class PatientData(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # reject unknown fields
        json_schema_extra={
            "example": {
                "age": 57, "sex": 1, "bmi": 25.6,
                "systolic_bp": 118, "diastolic_bp": 87,
                "fasting_glucose": 138, "hba1c": 6.8, "fasting_insulin": 22.9,
                "total_cholesterol": 186, "hdl": 46, "ldl": 33, "triglycerides": 157,
                "smoker": 0, "physically_active": 1, "family_history_diabetes": 0,
            }
        },
    )

    age: int = Field(..., ge=1, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="0 = female, 1 = male")
    bmi: float = Field(..., ge=10, le=70, description="Body Mass Index")
    systolic_bp: int = Field(..., ge=60, le=260, description="Systolic blood pressure (mmHg)")
    diastolic_bp: int = Field(..., ge=30, le=160, description="Diastolic blood pressure (mmHg)")
    fasting_glucose: int = Field(..., ge=30, le=600, description="Fasting glucose (mg/dL)")
    hba1c: float = Field(..., ge=3, le=20, description="HbA1c (%)")
    fasting_insulin: float = Field(..., ge=0, le=500, description="Fasting insulin (uIU/mL)")
    total_cholesterol: int = Field(..., ge=50, le=500, description="Total cholesterol (mg/dL)")
    hdl: int = Field(..., ge=5, le=150, description="HDL cholesterol (mg/dL)")
    ldl: int = Field(..., ge=5, le=400, description="LDL cholesterol (mg/dL)")
    triglycerides: int = Field(..., ge=10, le=2000, description="Triglycerides (mg/dL)")
    smoker: int = Field(..., ge=0, le=1, description="0 = no, 1 = yes")
    physically_active: int = Field(..., ge=0, le=1, description="0 = no, 1 = yes")
    family_history_diabetes: int = Field(..., ge=0, le=1, description="0 = no, 1 = yes")


class PredictionResponse(BaseModel):
    model_name: str
    predicted_class: int
    predicted_label: str
    probability_diabetes: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    algorithm: str
    n_features: int
    features: List[str]
    classes: Dict[str, str]
    preprocessing: str
    metadata: dict
