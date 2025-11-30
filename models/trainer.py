# models/trainer.py
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
import pandas as pd
from typing import Tuple, List
import joblib
import os

from models.schemas import DataRow, TrainingConfig


class ModelTrainer:

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.model = GradientBoostingRegressor(
            learning_rate=config.learning_rate,
            n_estimators=config.n_estimators
        )

    def load_and_validate_data(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path)

        validated_rows: List[dict] = []
        for _, row in df.iterrows():
            validated = DataRow(**row.to_dict())
            validated_rows.append(validated.model_dump())

        return pd.DataFrame(validated_rows)

    def train(self, df: pd.DataFrame) -> Tuple[float, float]:
        X = df.drop(columns=[self.config.target_column])
        y = df[self.config.target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=42
        )

        self.model.fit(X_train, y_train)

        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)

        train_rmse = root_mean_squared_error(y_train, train_pred)
        test_rmse = root_mean_squared_error(y_test, test_pred)

        return train_rmse, test_rmse

    def predict(self, request):
        return self.model.predict([[
            request.feature_1,
            request.feature_2,
            request.feature_3
        ]])[0]

    @staticmethod
    def save_model(self, path: str = "model.pkl") -> None:
        """Save the trained model to a file using joblib."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")

    @staticmethod
    def load_model(path: str):
        """Load a trained model from a file."""
        model = joblib.load(path)
        print(f"Model loaded from {path}")
        return model
