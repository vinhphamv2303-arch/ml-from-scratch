import numpy as np
from .base import BaseModel

class LinearRegression(BaseModel):
    def __init__(self, n_features):
        super().__init__()
        self.params = {
            "W": np.zeros((n_features, 1)),
            "b": np.zeros((1,))
        }

    def forward(self, X):
        return X @ self.params["W"] + self.params["b"]

    def compute_loss(self, X, y):
        y = np.asarray(y).reshape(-1, 1)
        y_pred = self.forward(X)
        return np.mean((y_pred - y) ** 2)

    def compute_gradients(self, X, y):
        y = np.asarray(y).reshape(-1, 1)
        y_pred = self.forward(X)

        n = X.shape[0]
        error = y_pred - y
        loss = np.mean(error ** 2)

        dW = (2 / n) * (X.T @ error)
        db = (2 / n) * np.sum(error)

        grads = {
            "W": dW,
            "b": db
        }
        return grads, loss

    def predict(self, X):
        return self.forward(X)