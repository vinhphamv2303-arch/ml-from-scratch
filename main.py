import numpy as np
from models.linear_regression import LinearRegression
from core.optimizers import GradientDescent
from core.trainer import train

X = np.array([[1], [2], [3], [4], [5]], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)

model = LinearRegression(n_features=1)
optimizer = GradientDescent(lr=0.01)

history = train(model, X, y, optimizer, epochs=1000)

print("W =", model.params["W"])
print("b =", model.params["b"])