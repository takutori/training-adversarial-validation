import numpy as np
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt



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

    def roc_curve(self) -> tuple[plt.figure, float]:
        fpr, tpr, thresholds = roc_curve(self._y_true, self._y_predict)
        roc_auc = auc(fpr, tpr)

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(1,1,1)
        ax.plot(fpr, tpr)

        ax.set_xlabel("fpt", fontsize=18)
        ax.set_ylabel("tpr", fontsize=18)

        ticks_list = [round(x,1) for x in np.arange(0, 1.1, 0.1)]
        ax.set_xticks(ticks_list)
        ax.set_xticklabels(ticks_list)
        ax.set_yticks(ticks_list)
        ax.set_yticklabels(ticks_list)

        ax.tick_params(labelsize=12)
        ax.grid(linestyle="--")
        ax.set_title(f"Adversarial Validation ROC-CURVE AUC: {100*round(roc_auc, 4)}%", fontsize=16)

        return fig, roc_auc