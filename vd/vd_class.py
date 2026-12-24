"""Virtual diagnostic (VD) model wrapper.

A ``VD`` object takes predictors ``X`` (e.g. accelerator scalars or a binned
radiation spectrum, shape ``(n_shots, n_features)``) and targets ``y`` (e.g. a
current profile or a flattened longitudinal phase-space image, shape
``(n_shots, n_outputs)``), scales them, splits train/test (80/20) and trains a
fully connected network.  Uncertainty is obtained either with Monte-Carlo
dropout (``mc=True``) or by calling :meth:`VD.vd_trainer` repeatedly to build a
deep ensemble.

Originally written in 2018-2020 for TF 1.15 / standalone Keras; ported to
``tensorflow.keras`` (TF 2.x, Keras 2 or 3) without changing the methods.

Author: Adi Hanuka
"""

import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn import preprocessing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
from tqdm import tqdm

from .spec_utils import plot_model_history, show_if_interactive

random.seed(777)


@keras.utils.register_keras_serializable(package="vd")
class MCDropout(layers.Dropout):
    """Dropout that stays active at inference time (Monte-Carlo dropout).

    Equivalent to the original ``layers.Dropout(p)(x, training=True)`` call,
    written as a layer so it behaves the same under Keras 2 and Keras 3 and
    survives save/load.
    """

    def call(self, inputs, training=None):
        return super().call(inputs, training=True)


class VD:
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.prepare_data(X, y)
        self.jitter = 1.0e-4  # increase for numerical stability
        self.sample_times = 50

    def prepare_data(self, X, y):
        Xn = self.X

        # Normalize y (the current) by its global maximum
        yn = self.y / np.max(self.y)

        # Scale the input data between 0 and 1
        self.scaler = preprocessing.MinMaxScaler(feature_range=(0, 1))
        Xscale = self.scaler.fit_transform(Xn)

        # split data
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            Xscale, yn, test_size=0.2, random_state=69, shuffle=True
        )

        return (self.x_train, self.y_train), (self.x_test, self.y_test)

    def get_dropout(self, input_tensor, p=0.05, mc=False):
        if mc:
            return MCDropout(p)(input_tensor)
        else:
            return input_tensor

    def _compile(self, inp, out):
        self.model = keras.Model(inputs=inp, outputs=out)
        # mean squared error regression; MAE is tracked as a metric only
        self.model.compile(loss="mse", optimizer="adam", metrics=["mae"])
        self.model.summary()
        return self.model

    def get_model_keras(self, p=0.05, mc=False, act="relu"):
        inp = keras.Input(shape=(self.x_train.shape[1],))
        x = layers.Dense(200, activation=act)(inp)
        x = self.get_dropout(x, p=p, mc=mc)
        x = layers.Dense(100, activation=act)(x)
        x = self.get_dropout(x, p=p, mc=mc)
        x = layers.Dense(50, activation=act)(x)
        # output layer has the shape of the target (e.g. current profile)
        out = layers.Dense(self.y_train.shape[1], activation="linear")(x)
        return self._compile(inp, out)

    def get_model_keras_MBI(self, p=0.05, mc=False, act="relu"):
        """Wider network used for the LCLS-II microbunching (MBI) study."""
        inp = keras.Input(shape=(self.x_train.shape[1],))
        x = layers.Dense(1000, activation=act)(inp)
        x = self.get_dropout(x, p=p, mc=mc)
        x = layers.Dense(800, activation=act)(x)
        x = self.get_dropout(x, p=p, mc=mc)
        x = layers.Dense(500, activation=act)(x)
        x = self.get_dropout(x, p=p, mc=mc)
        out = layers.Dense(self.y_train.shape[1], activation="linear")(x)
        return self._compile(inp, out)

    def get_model_MLP(self):
        """scikit-learn MLP baseline (20, 10, tanh)."""
        import sklearn.neural_network as nn

        self.model = nn.MLPRegressor(
            activation="tanh",
            alpha=1.0e-5,  # L2 penalty parameter (default 1e-4)
            batch_size="auto",
            hidden_layer_sizes=(20, 10),
            learning_rate="adaptive",
            learning_rate_init=0.001,  # only for sgd or adam
            max_iter=1000,
            solver="lbfgs",
            beta_1=0.3,
            beta_2=0.59,  # only used for adam
            shuffle=True,
            early_stopping=True,
            validation_fraction=0.1,
            verbose=True,
            warm_start=False,
            random_state=None,
        )
        return self.model

    def evaluate_mc(self, batch_size=50, epochs=100):
        err = 0.0
        sample_times = self.sample_times

        for batch_id in tqdm(range(self.x_test.shape[0] // batch_size)):
            x = self.x_test[batch_id * batch_size : (batch_id + 1) * batch_size]
            y_ = np.zeros((sample_times, batch_size, self.y_test[0].shape[0]))

            for sample_id in range(sample_times):
                y_[sample_id] = self.model.predict(x, batch_size, verbose=0)

            mean_y = y_.mean(axis=0)
            y = self.y_test[batch_id * batch_size : (batch_id + 1) * batch_size]
            err += np.count_nonzero(np.not_equal(mean_y.argmax(axis=1), y.argmax(axis=1)))

        err = err / self.x_test.shape[0]

        return 1.0 - err

    def fit_model(self, batch_size, epochs):
        start_time = time.time()

        history = self.model.fit(
            self.x_train,
            self.y_train,
            batch_size=batch_size,
            epochs=epochs,
            verbose=0,
            validation_split=0.1,
        )

        print("Time to perform fit [mins] =  {0:.3f}".format((time.time() - start_time) / 60))
        plot_model_history(history)
        print("loss: ", history.history["loss"][-1])
        print("Validation loss: ", history.history["val_loss"][-1])

        return history

    def vd_trainer(self, batch_size=50, epochs=100, mc=False, mbi=False, p=0.1):
        """Build, train and evaluate a Keras VD.

        Returns ``(y_predict_test, y_predict_train)`` for a deterministic
        network, or ``(mc_mean, mc_std, mc_predictions)`` on the test set when
        ``mc=True`` (MC dropout with rate ``p``).  Call repeatedly with
        ``mc=False`` to build a deep ensemble.
        """
        # 1 - build a model
        builder = self.get_model_keras_MBI if mbi else self.get_model_keras
        if mc:
            self.model = builder(p, mc=True, act="relu")
        else:
            self.model = builder(mc=False, act="relu")

        # 2 - fit the model
        history = self.fit_model(batch_size, epochs)

        if mc:
            score = self.evaluate_mc(batch_size=batch_size)
            print("Test accuracy: ", score)
        else:
            score = self.model.evaluate(x=self.x_test, y=self.y_test, batch_size=batch_size, verbose=0)
            print("Test loss:", score[0])
            print("Test accuracy:", score[1])

        # 3 - predict using model on test points
        if mc:
            print("test score for different number of averaged forward passes in MC dropout averaged with 1 repetition")
            mc_accuracy = []
            mc_predictions = []
            mc_predictions_mean = []
            mc_predictions_std = []
            for i in tqdm(range(self.sample_times)):
                y_p = self.model.predict(self.x_test, batch_size=batch_size, verbose=0)
                mc_predictions.append(y_p)
                self.mc_mean = np.array(mc_predictions).mean(axis=0)
                mc_std = np.array(mc_predictions).std(axis=0)
                mc_predictions_mean.append(self.mc_mean)
                mc_predictions_std.append(mc_std)
            mc_accuracy.append(
                [mean_squared_error(self.y_test.T, mc_predictions_mean[i].T) for i in range(len(mc_predictions_mean))]
            )

            plt.errorbar(
                np.arange(len(mc_predictions_mean)),
                np.array(mc_accuracy).mean(axis=0),
                yerr=np.array(mc_accuracy).std(axis=0),
                marker=".",
                fmt="--",
            )
            plt.ylabel("error")
            plt.xlabel("MC samples")
            plt.title("test score for different number of averaged forward passes in MC dropout", fontsize=12)
            show_if_interactive()

            return self.mc_mean, mc_std, mc_predictions

        else:
            self.y_predict_test = self.model.predict(self.x_test, verbose=0)
            self.y_predict_train = self.model.predict(self.x_train, verbose=0)
            return self.y_predict_test, self.y_predict_train

    def save_model(self, model_name, path="Models"):
        """Save the Keras model to ``<path>/<model_name>`` (``.keras`` format)."""
        filename = os.path.join(path, model_name)
        if not os.path.splitext(filename)[1]:
            filename += ".keras"
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        self.model.save(filename)
        return filename

    @staticmethod
    def load_model(model_name):
        """Load a model saved with :meth:`save_model` (extension optional)."""
        if not os.path.exists(model_name) and os.path.exists(model_name + ".keras"):
            model_name += ".keras"
        return keras.models.load_model(model_name, custom_objects={"MCDropout": MCDropout})

    def plot_hist(self, metric=["mean_absolute_error", "r2_score", "mean_squared_error"][0]):
        if metric == "r2_score":
            score = r2_score(self.y_test.T, self.y_predict_test.T, multioutput="raw_values")
            score_mc = r2_score(self.y_test.T, self.mc_mean.T, multioutput="raw_values")

        elif metric == "mean_squared_error":
            score = mean_squared_error(self.y_test.T, self.y_predict_test.T, multioutput="raw_values")
            score_mc = mean_squared_error(self.y_test.T, self.mc_mean.T, multioutput="raw_values")

        elif metric == "mean_absolute_error":
            score = mean_absolute_error(self.y_test.T, self.y_predict_test.T, multioutput="raw_values")
            score_mc = mean_absolute_error(self.y_test.T, self.mc_mean.T, multioutput="raw_values")

        print("mean score w/o MC:   ", np.mean(score))
        print("mean score w/ mc:", np.mean(score_mc))

        plt.hist(score, label="w/o MC", alpha=0.8, bins=20)
        plt.hist(score_mc, label="MC", alpha=0.5, bins=20)
        plt.title("Histogram of the " + metric)
        plt.legend()
        plt.show()
        return score, score_mc

    def vd_trainer_MLP(self):
        self.model = self.get_model_MLP()

        self.model.fit(self.x_train, self.y_train)

        print("Score on training set = ", str(self.model.score(self.x_train, self.y_train)))
        print("Score on test set = ", str(self.model.score(self.x_test, self.y_test)))

        self.y_predict_test = self.model.predict(self.x_test)
        self.y_predict_train = self.model.predict(self.x_train)
        return self.y_predict_test, self.y_predict_train
