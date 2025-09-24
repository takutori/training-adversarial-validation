




class AdversarialValidation:
    def __init__(self, model_cls):
        self._model_cls = model_cls

    def run(self, train_X, test_X):
        y_true, y_predict = self._model_cls.run(
            train_X,
            test_X
        )

        return y_true, y_predict



class Vizalize:
    def __init__(self, y_true, y_predict):
        self._y_true = y_true
        self._y_predict = y_predict

    def roc_auc(self):
        