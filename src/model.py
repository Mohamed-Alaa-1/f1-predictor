from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np

class F1RacePredictor:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42):
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state
        )
        self.is_trained = False

    def train(self, X, y):
        """
        Trains the Gradient Boosting model.
        """
        self.model.fit(X, y)
        self.is_trained = True

    def predict(self, X):
        """
        Predicts target values (race time).
        """
        if not self.is_trained:
            raise RuntimeError("Model is not trained yet.")
        return self.model.predict(X)

    def evaluate(self, y_true, y_pred):
        """
        Returns the Mean Absolute Error.
        """
        return mean_absolute_error(y_true, y_pred)

    def get_feature_importance(self, feature_names):
        """
        Returns a dictionary of feature names and their importance scores.
        """
        if not self.is_trained:
            return {}
        importances = self.model.feature_importances_
        return dict(zip(feature_names, importances))
