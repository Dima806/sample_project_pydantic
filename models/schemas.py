# models/schemas.py
from pydantic import BaseModel, Field
from typing import Optional
import yaml

class TrainingConfig(BaseModel):
    learning_rate: float = Field(..., gt=0, le=1.0)
    n_estimators: int = Field(..., gt=10, lt=10000)
    test_size: float = Field(..., gt=0.0, lt=1.0)
    target_column: str

    @classmethod
    def from_yaml(cls, path: str):
        with open(path, "r") as f:
            config = yaml.safe_load(f)
        return cls(**config)


class DataRow(BaseModel):
    feature_1: float
    feature_2: float
    feature_3: float
    target: Optional[float]

class InferenceRequest(BaseModel):
    feature_1: float
    feature_2: float
    feature_3: float

class InferenceResponse(BaseModel):
    prediction: float
