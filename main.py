# main.py
from models.schemas import TrainingConfig, InferenceRequest
from models.trainer import ModelTrainer
# filter warnings
import warnings
warnings.filterwarnings("ignore")


def main():
    # Load and validate config
    config = TrainingConfig.from_yaml("config/training_config.yaml")
    print("Config validated!")

    # Initialize trainer
    trainer = ModelTrainer(config)

    # Load and validate dataset
    df = trainer.load_and_validate_data("data/training.csv")
    print(f"Loaded {len(df)} validated rows")

    # Training
    train_rmse, test_rmse = trainer.train(df)
    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Test RMSE:  {test_rmse:.4f}")
    # Save model
    trainer.save_model("models/model.pkl")
    print("Model training complete and saved.")

    # Inference example
    example = InferenceRequest(feature_1=0.7, feature_2=1.2, feature_3=3.4)
    pred = trainer.predict(example)
    print(f"Example prediction: {pred:.4f}")


if __name__ == "__main__":
    main()
