# Sample Project

A machine learning project using Pydantic for configuration and data validation, scikit-learn for model training, and YAML for config files.

## Prerequisites

- Python 3.10 or higher
- [uv](https://docs.astral.sh/uv/) (fast Python package installer)

## Installation

1. **Clone the repository** (if applicable):
```bash
git clone <repository-url>
cd sample-project
```

2. **Install dependencies**:

Using uv:
```bash
uv sync
```

Or install with pip if uv is not available:
```bash
pip install -e .
```

## Running the Project

### Run the main training pipeline:

```bash
uv run main.py
```

This will:
1. Load and validate the training configuration from `config/training_config.yaml`
2. Load and validate the training data from `data/training.csv`
3. Train the model and display RMSE metrics
4. Run an inference example

### Run tests:

```bash
uv run pytest tests/
```

Or run with coverage:
```bash
uv run pytest tests/ --cov=models
```

### Code linting:

```bash
uv run ruff check
```

## Saving and Loading Models

### Save a trained model:

The `ModelTrainer` class provides a `save_model()` method to persist trained models:

```python
from models.trainer import ModelTrainer
from models.schemas import TrainingConfig

# Train the model
config = TrainingConfig.from_yaml("config/training_config.yaml")
trainer = ModelTrainer(config)
df = trainer.load_and_validate_data("data/training.csv")
train_rmse, test_rmse = trainer.train(df)

# Save the trained model
trainer.save_model("models/trained_model.pkl")
```

### Load a saved model:

Use the static `load_model()` method to restore a saved model:

```python
from models.trainer import ModelTrainer
from models.schemas import InferenceRequest

# Load the saved model
model = ModelTrainer.load_model("models/trained_model.pkl")

# Make predictions
example = InferenceRequest(feature_1=0.7, feature_2=1.2, feature_3=3.4)
pred = model.predict(example)
print(f"Prediction → {pred:.4f}")
```

## Project Structure

```
├── main.py                 # Entry point for training pipeline
├── pyproject.toml          # Project configuration and dependencies
├── README.md               # This file
├── config/
│   └── training_config.yaml # Training configuration
├── data/
│   └── training.csv        # Training dataset
├── models/
│   ├── __init__.py
│   ├── schemas.py          # Pydantic models for config and data validation
│   └── trainer.py          # Model training logic
└── tests/
    ├── __init__.py
    └── test_schemas.py     # Unit tests
```

## Configuration

Edit `config/training_config.yaml` to customize model training parameters.

## License

Apache-2.0 license
