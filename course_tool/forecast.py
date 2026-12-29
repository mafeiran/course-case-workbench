from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .data import numeric
from .models import BaseModel, Evaluator


class LSTMCell:
    @staticmethod
    def forward(x, h, c, W, U, b):
        gates = x @ W + h @ U + b
        f, i, g, o = np.split(gates, 4, axis=-1)
        f, i, g, o = expit(f), expit(i), np.tanh(g), expit(o)
        new_c = f * c + i * g
        new_h = o * np.tanh(new_c)
        return new_h, new_c, (f, i, g, o)

    @staticmethod
    def backward(dh, dc, c, previous_c, gates):
        f, i, g, o = gates
        tc = np.tanh(c)
        dc = dc + dh * o * (1 - tc**2)
        dz = np.concatenate((dc * previous_c * f * (1 - f),
                             dc * g * i * (1 - i), dc * i * (1 - g**2),
                             dh * tc * o * (1 - o)), axis=-1)
        return dz, dc * f


class LSTMForecaster(BaseModel):
    def __init__(self, units, epochs, learning_rate, batch_size, seed):
        self.units, self.epochs = units, epochs
        self.learning_rate, self.batch_size, self.seed = learning_rate, batch_size, seed

    def forward(self, X):
        h = c = np.zeros((len(X), self.units))
        history = []
        for x in X.transpose(1, 0, 2):
            previous_h, previous_c = h, c
            h, c, gates = LSTMCell.forward(x, h, c, self.W, self.U, self.b)
            history.append((x, previous_h, previous_c, c, gates))
        return h @ self.V + self.a, h, history

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        features = X.shape[-1]
        self.W = rng.normal(0, 1 / np.sqrt(features), (features, 4 * self.units))
        self.U = rng.normal(0, 1 / np.sqrt(self.units), (self.units, 4 * self.units))
        self.b = np.r_[np.ones(self.units), np.zeros(3 * self.units)]
        self.V = rng.normal(0, 1 / np.sqrt(self.units), (self.units, y.shape[-1]))
        self.a = np.zeros(y.shape[-1])
        params = [self.W, self.U, self.b, self.V, self.a]
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        self.losses_ = []
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                j = order[start:start + self.batch_size]
                predicted, h, history = self.forward(X[j])
                error = predicted - y[j]
                dy = 2 * error / error.size
                dw, du, db = (np.zeros_like(p) for p in params[:3])
                dv, da = h.T @ dy, dy.sum(axis=0)
                dh, dc = dy @ self.V.T, np.zeros_like(h)
                for x, old_h, old_c, c, gates in reversed(history):
                    dz, dc = LSTMCell.backward(dh, dc, c, old_c, gates)
                    dw += x.T @ dz
                    du += old_h.T @ dz
                    db += dz.sum(axis=0)
                    dh = dz @ self.U.T
                gradients = [dw, du, db, dv, da]
                clip = max(1.0, np.sqrt(sum(np.square(g).sum() for g in gradients)) / 5)
                step += 1
                for index, (parameter, gradient) in enumerate(zip(params, gradients)):
                    gradient = gradient / clip
                    first[index] = 0.9 * first[index] + 0.1 * gradient
                    second[index] = 0.999 * second[index] + 0.001 * gradient**2
                    parameter -= self.learning_rate * (first[index] / (1 - .9**step)) / (np.sqrt(second[index] / (1 - .999**step)) + 1e-8)
            self.losses_.append(float(np.mean((self.predict(X) - y)**2)))
        if not np.isfinite(self.losses_).all():
            raise ValueError("LSTM 训练发散，请降低学习率")
        return self

    def predict(self, X):
        return self.forward(X)[0]


class TabularForecaster(BaseModel):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator.fit(X.reshape(len(X), -1), y)
        return self

    def predict(self, X):
        return self.estimator.predict(X.reshape(len(X), -1)).reshape(len(X), -1)


class KerasForecaster(BaseModel):
    def __init__(self, architecture, units, epochs, learning_rate, batch_size, seed):
        self.architecture = architecture
        self.units, self.epochs, self.learning_rate = units, epochs, learning_rate
        self.batch_size, self.seed = batch_size, seed

    def fit(self, X, y):
        try:
            import tensorflow as tf
        except ImportError as error:
            raise ValueError("GRU 和 Transformer 需要安装 training 依赖") from error
        keras = tf.keras
        keras.utils.set_random_seed(self.seed)
        inputs = keras.Input(shape=X.shape[1:])
        if self.architecture == "gru":
            hidden = keras.layers.GRU(self.units)(inputs)
        else:
            projected = keras.layers.Dense(self.units)(inputs)
            position = np.arange(X.shape[1])[:, None]
            frequency = 10000 ** (-2 * (np.arange(self.units) // 2) / self.units)
            angles = position * frequency
            encoding = np.where(np.arange(self.units) % 2 == 0, np.sin(angles), np.cos(angles))
            projected = projected + tf.constant(encoding[None, :, :], dtype=tf.float32)
            attention = keras.layers.MultiHeadAttention(num_heads=2, key_dim=max(1, self.units // 2))(projected, projected)
            hidden = keras.layers.LayerNormalization()(projected + attention)
            feed_forward = keras.layers.Dense(self.units)(keras.layers.Dense(self.units * 2, activation="relu")(hidden))
            hidden = keras.layers.Flatten()(keras.layers.LayerNormalization()(hidden + feed_forward))
        self.model = keras.Model(inputs, keras.layers.Dense(y.shape[1])(hidden))
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse")
        self.losses_ = self.model.fit(X, y, epochs=self.epochs, batch_size=self.batch_size, verbose=0).history["loss"]
        return self

    def predict(self, X):
        return self.model(X, training=False).numpy()


class WindowDataset:
    def __init__(self, table, columns, date=None, window=10, test_size=0.2, cutoff=None, standardize=True,
                 target_columns=None):
        if window < 1 or not 0 < test_size < 1:
            raise ValueError("窗口必须为正整数，测试比例须在 0 和 1 之间")
        frame = table.frame.copy()
        dates = None
        if date:
            frame[date] = pd.to_datetime(frame[date], errors="raise")
            if frame[date].isna().any() or frame[date].duplicated().any():
                raise ValueError("日期应唯一且完整，面板时间序列请用 panel_forecast")
            frame = frame.sort_values(date)
            dates = frame[date].reset_index(drop=True)
        if cutoff is not None and dates is None:
            raise ValueError("提供 cutoff 时需要日期列")
        cutoff_date = pd.Timestamp(cutoff) if cutoff is not None else None
        split = int((dates < cutoff_date).sum()) if cutoff_date is not None else int(len(frame) * (1 - test_size))
        if split <= window or split >= len(frame):
            raise ValueError("训练期、测试期或窗口长度不足")
        if not columns or len(set(columns)) != len(columns) or date in columns:
            raise ValueError("历史特征应非空且唯一，日期列仅用于排序")
        self.columns = columns
        self.targets = target_columns if target_columns is not None else columns
        if not self.targets or len(set(self.targets)) != len(self.targets) or not set(self.targets) <= set(columns):
            raise ValueError("目标列应非空、唯一，且包含在历史输入特征中")
        self.positions = [columns.index(column) for column in self.targets]
        self.raw = numeric(frame[columns].to_numpy(), 2)
        self.scaler = StandardScaler(with_mean=standardize, with_std=standardize).fit(self.raw[:split])
        values = self.scaler.transform(self.raw)
        self.X = np.stack([values[i-window:i] for i in range(window, len(values))])
        self.y = values[window:, self.positions]
        self.split = split - window
        self.dates = dates.iloc[window:].astype(str).tolist() if dates is not None else list(range(window, len(frame)))
        self.window = window
        self.last = values[-window:]

    def inverse(self, values):
        if not self.scaler.with_std:
            return values
        return values * self.scaler.scale_[self.positions] + self.scaler.mean_[self.positions]


class ForecastPipeline:
    def __init__(self, data):
        self.data = data

    def run(self, models, horizon, units, epochs, learning_rate, batch_size, seed, unit_multiplier, ensemble):
        d = self.data
        if not models or len(set(models)) != len(models) or min(units, epochs, batch_size) < 1 or learning_rate <= 0 or horizon < 0 or unit_multiplier <= 0:
            raise ValueError("模型列表或训练参数无效")
        if horizon and d.targets != d.columns:
            raise ValueError("递归预测需要预测全部历史输入列，或为其提供未来路径")
        actual = d.inverse(d.y[d.split:])
        entries = {}
        for name in models:
            if name == "last":
                predict = lambda X: X[:, -1, d.positions]
                losses = None
            else:
                if name == "lstm":
                    model = LSTMForecaster(units, epochs, learning_rate, batch_size, seed)
                elif name in {"gru", "transformer"}:
                    model = KerasForecaster(name, units, epochs, learning_rate, batch_size, seed)
                elif name in {"ols", "tree"}:
                    model = TabularForecaster(LinearRegression() if name == "ols" else DecisionTreeRegressor(max_depth=5, random_state=seed))
                else:
                    raise ValueError(f"未知预测模型 {name}")
                model.fit(d.X[:d.split], d.y[:d.split])
                predict, losses = model.predict, getattr(model, "losses_", None)
            predicted = d.inverse(predict(d.X[d.split:]))
            window = d.last.copy()
            future = []
            for _ in range(horizon):
                value = predict(window[None, :, :])[0]
                future.append(d.inverse(value))
                window = np.vstack((window[1:], value))
            entries[name] = self.result(actual, predicted, future, unit_multiplier)
            if losses is not None:
                entries[name]["training_loss"] = losses
        if ensemble:
            unknown = set(ensemble) - set(entries)
            weights = numeric(list(ensemble.values()))
            if unknown or np.any(weights < 0) or weights.sum() <= 0:
                raise ValueError("集成权重应为已运行的模型和非负数，且至少一个权重为正")
            selected = [entries[name] for name in ensemble]
            entries["ensemble"] = self.result(actual,
                np.average([entry["predicted"] for entry in selected], axis=0, weights=weights),
                np.average([entry["future"] for entry in selected], axis=0, weights=weights), unit_multiplier)
        return {"columns": d.targets, "train_shape": d.X[:d.split].shape, "test_shape": d.X[d.split:].shape,
                "target_shape": d.y.shape, "test_dates": d.dates[d.split:], "actual": actual, "models": entries,
                "test_mode": "一步滚动预测，使用每个预测日前已发生的真实历史",
                "future_mode": "递归预测", "metric_multiplier": unit_multiplier}

    @staticmethod
    def result(actual, predicted, future, multiplier):
        evaluation = Evaluator.regression(actual * multiplier, predicted * multiplier)
        return {"predicted": predicted, "future": future, "metrics": evaluation}
