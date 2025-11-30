# tests/test_schemas.py
import pytest
from pydantic import ValidationError
from models.schemas import TrainingConfig

def test_invalid_learning_rate():
    with pytest.raises(ValidationError):
        TrainingConfig(
            learning_rate=-0.1,
            n_estimators=100,
            test_size=0.2,
            target_column="target"
        )
