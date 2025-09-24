from abc import ABC, abstractmethod
import numpy as np



class AdValBaseModel(ABC):
    def __init__(self, val_size: float=0.2, test_size: float=0.2,):
        self._val_size = val_size
        self._test_size = test_size

    @abstractmethod
    def _create_dataset(self, train_X: np.array, test_X: np.array):
        raise NotImplementedError

    @abstractmethod
    def _fit(self, lgb_train, lgb_val):
        raise NotImplementedError

    @abstractmethod
    def _predict(self, model, data: np.array):
        raise NotImplementedError

    @abstractmethod
    def run(self, train_X: np.array, test_X: np.array):
        raise NotImplementedError