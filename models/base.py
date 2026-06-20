from abc import ABC, abstractmethod

class BaseModel(ABC):
    def __init__(self):
        self.params = {}

    @abstractmethod
    def forward(self, X):
        pass

    @abstractmethod
    def compute_loss(self, X, y):
        pass

    @abstractmethod
    def compute_gradients(self, X, y):
        """
        Return:
            grads: dict có cùng key với self.params
            loss: float
        """
        pass

    @abstractmethod
    def predict(self, X):
        pass