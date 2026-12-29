from __future__ import annotations

from itertools import pairwise
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from .data import Dataset, TableSource, numeric
from .forecast import ForecastPipeline, LSTMCell, WindowDataset
from .models import ClusterModel, Evaluator, Experiment, ManualPCA, OLSModel
from .panel import PanelDataset, PolicyEvaluator
from .statistics import BoostingRound, ForestEffects, PropensityMatcher, QuantileModel


class DataOperations:
    def inspect(self, table: TableSource, sheet: str | int = 0, preview: int = 5):
        """查看行数、列名、字段类型及缺失值。"""
        if not 0 <= preview <= 50:
            raise ValueError("preview 应在 0–50 之间")
        return Dataset.read(table, sheet).inspect(preview)

    def clean(self, table: TableSource, columns: list[str] | None = None,
              missing: Literal["error", "drop"] = "error", deduplicate: bool = False, sheet: str | int = 0):
        """按题设选列、删缺失行或去重，返回可传入下一步的表格。"""
        return Dataset.read(table, sheet).clean(columns or [], missing, deduplicate)

    def evaluate(self, actual: list, prediction: list, method: Literal["regression", "classification"] = "regression"):
        """从题给真实值和预测值计算回归或分类指标。"""
        if len(actual) != len(prediction) or not actual:
            raise ValueError("真实及预测的样本数应非零且一致")
        if method == "regression":
            a, b = np.asarray(actual), np.asarray(prediction)
            if a.shape != b.shape:
                raise ValueError("真实与预测数组形状不一致")
            return Evaluator.regression(numeric(a, a.ndim), numeric(b, b.ndim))
        return Evaluator.classification(actual, prediction)


class ModelOperations:
    def ols(self, table: TableSource, features: list[str], target: str, intercept: bool = True,
            covariance: Literal["classical", "HC0", "HC1", "HC3"] = "classical", new_table: TableSource | None = None,
            confidence: float = .95, alternative: Literal["two-sided", "greater", "less"] = "two-sided",
            contrast: dict[str, float] | None = None, null: float = 0, profile: dict | None = None,
            test_size: float | None = None, date: str | None = None, seed: int = 42, sheet: str | int = 0):
        """OLS 拟合、经典或 HC3 推断、单/双侧检验、线性限制、预测剖面及样本外预测。"""
        if target in features:
            raise ValueError("结果列不能同时作为特征")
        data = Dataset.read(table, sheet)
        X, y = data.features(features), data.values(target)
        train, test = (np.arange(len(y)), None) if test_size is None else data.split(test_size, seed, date)
        model = OLSModel(intercept, covariance).fit(X[train], y[train])
        design = model.design(X[train])
        names = (["(intercept)"] if intercept else []) + features
        if len(set(names)) != len(names):
            raise ValueError("特征名与截距项重复")
        result = {"coefficients": {name: model.inference(c, alternative=alternative, confidence=confidence)
                                   for name, c in zip(names, np.eye(len(names)))},
                  "rss": model.rss_, "residual_variance": model.sigma2_, "df": model.df_, "train_indices": train,
                  "fitted": model.fitted_, "residuals": model.residuals_, "xtx": design.T @ design, "xty": design.T @ y[train],
                  "fit_metrics": Evaluator.regression(y[train], model.fitted_)}
        if contrast is not None:
            if set(contrast) - set(names):
                raise ValueError(f"限制涉及未知系数，允许 {names}")
            result["contrast"] = model.inference([contrast.get(name, 0) for name in names], null, alternative, confidence)
        if test is not None:
            predicted = model.predict(X[test])
            result["test"] = {"indices": test, "predicted": predicted, "actual": y[test],
                              "metrics": Evaluator.regression(y[test], predicted)}
        if new_table is not None:
            result["new_prediction"] = model.predict(Dataset.read(new_table).features(features))
        if profile is not None:
            variable = profile["feature"]
            values = numeric(profile["values"])
            fixed = X[train].mean(axis=0)
            given = profile.get("fixed", {})
            if set(given) - set(features):
                raise ValueError("剖面固定值涉及未知变量")
            fixed = [given.get(name, value) for name, value in zip(features, fixed)]
            rows = np.repeat(np.asarray(fixed, dtype=float)[None], len(values), axis=0)
            rows[:, features.index(variable)] = values
            result["profile"] = {"feature": variable, "x": values, "prediction": model.predict(rows),
                                 "fixed": {key: val for key, val in zip(features, fixed) if key != variable}}
        return result

    def experiment(self, table: TableSource, features: list[str], target: str,
                   models: list[dict], task: Literal["classification", "regression"] = "classification",
                   categorical: list[str] | None = None, missing: Literal["error", "impute"] = "error",
                   standardize: bool = False, test_size: float = .25, date: str | None = None,
                   stratify: bool | None = None, seed: int = 42, new_table: TableSource | None = None,
                   positive_label: str | int | None = None, threshold: float | None = None, sheet: str | int = 0):
        """共享测试划分比较决策树、随机森林、XGBoost、PCA+树及聚类映射分类。"""
        if target in features or len(set(features)) != len(features) or not features or date in features:
            raise ValueError("输入特征应非空且唯一，剔除标签和用于切分的日期")
        experiment = Experiment(Dataset.read(table, sheet), features, target, task, categorical, missing, standardize, seed)
        stratify = task == "classification" and date is None if stratify is None else stratify
        if stratify and task != "classification":
            raise ValueError("当前分层选项仅支持分类")
        return experiment.run(models, test_size, date, stratify, new_table, positive_label, threshold)

    def pca(self, table: TableSource, features: list[str], components: int | float = 2,
            standardize: bool = False, new_table: TableSource | None = None, sheet: str | int = 0):
        """中心化或标准化后拟合 PCA，输出协方差、解释方差、载荷和训练/新样本得分。"""
        X = Dataset.read(table, sheet).features(features)
        if len(X) < 2 or np.all(np.var(X, axis=0) == 0):
            raise ValueError("PCA 至少需要两个有变异的观测")
        pca = ManualPCA(components, standardize).fit(X)
        return {"features": features, "mean": pca.scaler.mean_, "scale": pca.scaler.scale_,
                "covariance": np.atleast_2d(np.cov(pca.scaler.transform(X), rowvar=False)),
                "directions": pca.model.components_, "eigenvalues": pca.model.explained_variance_,
                "explained_ratio": pca.model.explained_variance_ratio_,
                "cumulative_ratio": np.cumsum(pca.model.explained_variance_ratio_),
                "scores": pca.transform(X),
                "new_scores": pca.transform(Dataset.read(new_table).features(features)) if new_table is not None else None}

    def cluster(self, table: TableSource, features: list[str], clusters: list[int], standardize: bool = True,
                pca_components: int | None = None, pca_before_cluster: bool = False,
                initial: list[list[float]] | None = None, new_table: TableSource | None = None,
                seed: int = 42, sheet: str | int = 0):
        """比较 K-means 的 K 值，选择在原空间或 PCA 空间聚类并返回二维绘图数据。"""
        X = Dataset.read(table, sheet).features(features)
        if not clusters or any(not 1 <= k <= len(X) for k in clusters):
            raise ValueError("每个 K 必须介于 1 与样本数")
        if initial is not None and len(clusters) != 1:
            raise ValueError("给定初始中心时只支持一个 K")
        pca = ManualPCA(pca_components, standardize).fit(X) if pca_components else None
        projection = pca.transform(X) if pca else None
        if pca_before_cluster and pca is None:
            raise ValueError("先 PCA 再聚类时请指定 pca_components")
        basis = projection if pca_before_cluster else X
        results = {}
        for k in clusters:
            centers = pca.transform(numeric(initial, 2)) if pca_before_cluster and initial is not None else initial
            model = ClusterModel(k, standardize and not pca_before_cluster, seed, centers).fit(basis)
            result = model.evaluate(basis)
            if new_table is not None:
                incoming = Dataset.read(new_table).features(features)
                result["new_labels"] = model.predict(pca.transform(incoming) if pca_before_cluster else incoming)
            results[str(k)] = result
        return {"clusters": results, "projection": projection, "cluster_space": "pca" if pca_before_cluster else "features"}


class StatisticalOperations:
    def quantile_loss(self, residuals: list[float], quantile: float):
        """逐项计算 Pinball 损失并拆出正负残差。"""
        residual = numeric(residuals)
        loss = QuantileModel(quantile).loss(residual)
        return {"residuals": residual, "positive_parts": np.maximum(residual, 0), "negative_parts": np.maximum(-residual, 0),
                "loss": loss, "sum": loss.sum(), "mean": loss.mean()}

    def quantile(self, table: TableSource, features: list[str], target: str, quantiles: list[float],
                 intercept: bool = True, test_size: float | None = None, date: str | None = None,
                 new_table: TableSource | None = None, bootstrap: int = 0, confidence: float = .95,
                 seed: int = 42, sheet: str | int = 0):
        """线性规划拟合多分位点，输出覆盖率、检查损失、系数与独立观测的配对 bootstrap 区间。"""
        if not quantiles or len(set(quantiles)) != len(quantiles) or not 0 < confidence < 1 or bootstrap < 0:
            raise ValueError("请检查分位点、置信度及重复次数")
        if bootstrap and date:
            raise ValueError("当前 bootstrap 假定独立观测，时序输入请使用合适的依赖结构")
        if target in features:
            raise ValueError("结果列不能同时作为特征")
        data = Dataset.read(table, sheet)
        X, y = data.features(features), data.values(target)
        train, test = data.split(test_size, seed, date) if test_size is not None else (np.arange(len(y)), np.arange(len(y)))
        if not len(train) or not len(test):
            raise ValueError("切分后训练或测试集为空")
        names = (["(intercept)"] if intercept else []) + features
        results, predictions = {}, []
        for q in sorted(quantiles):
            rng = np.random.default_rng(seed)
            model = QuantileModel(q, intercept).fit(X[train], y[train])
            predicted = model.predict(X[test])
            residual = y[test] - predicted
            row = {"coef": dict(zip(names, model.coef_)), "prediction": predicted,
                   "pinball_mean": model.loss(residual).mean(), "coverage": np.mean(residual <= 1e-9)}
            if new_table is not None:
                row["new_prediction"] = model.predict(Dataset.read(new_table).features(features))
            if bootstrap:
                coefficients = []
                for _ in range(bootstrap):
                    sample = rng.choice(train, size=len(train), replace=True)
                    try:
                        coefficients.append(QuantileModel(q, intercept).fit(X[sample], y[sample]).coef_)
                    except ValueError:
                        continue
                row["bootstrap_success"] = len(coefficients)
                if len(coefficients) >= 20:
                    interval = np.quantile(coefficients, [(1-confidence)/2, (1+confidence)/2], axis=0)
                    row["interval"] = dict(zip(names, interval.T))
                    row["se"] = dict(zip(names, np.std(coefficients, axis=0, ddof=1)))
            results[str(q)] = row
            predictions.append(predicted)
        crossing = sum(int(np.sum(a > b + 1e-9)) for a, b in pairwise(predictions))
        return {"quantiles": results, "actual": y[test], "evaluation": "test" if test_size is not None else "in_sample",
                "train_indices": train, "evaluation_indices": test, "adjacent_crossings": crossing,
                "method": "检查损失线性规划，残差正负部分受非负约束"}

    def boosting(self, X: list[list[float]], y: list[float], predictions: list[float],
                 candidates: list[dict] | None = None, objective: Literal["binary", "squared", "custom"] = "binary",
                 prediction_scale: Literal["score", "probability"] = "score", regularization: float = 1,
                 gamma: float = 0, eta: float = .3, min_child_weight: float = 0,
                 gradients: list[float] | None = None, hessians: list[float] | None = None):
        """XGBoost 一轮验算。候选项 feature 为从零开始的列号，按 X < threshold 分裂。"""
        matrix = numeric(X, 2)
        if candidates is None:
            candidates = [{"feature": f, "threshold": float((a + b)/2)}
                          for f, values in enumerate(matrix.T) for a, b in pairwise(np.unique(values))]
        return BoostingRound(regularization, gamma, eta, min_child_weight).run(
            matrix, numeric(y), numeric(predictions), candidates, objective, prediction_scale, gradients, hessians)

    def propensity_score_matching(self, table: TableSource, outcome: str, treatment: str,
                                  covariates: list[str] | None = None, propensity: str | None = None,
                                  id_column: str | None = None, target: Literal["ATT", "ATU", "ATE"] = "ATT",
                                  method: Literal["nearest", "radius", "kernel", "local_linear"] = "nearest",
                                  neighbors: int = 1, replacement: bool = True, ties: bool = False,
                                  caliper: float | None = None, bandwidth: float = .05,
                                  kernel: Literal["normal", "epan", "uniform", "biweight"] = "normal",
                                  common: bool = True, scale: Literal["probability", "logit"] = "probability",
                                  assignment: Literal["greedy", "optimal"] = "greedy",
                                  order: Literal["input", "ascending", "descending"] = "input", sheet: str | int = 0,
                                  bootstrap: int = 0, confidence: float = .95, seed: int = 42, details: bool = True):
        """估计或使用题给倾向得分，输出反事实、共同支撑、平衡及效应；平滑匹配可重抽样。"""
        covariates = covariates or []
        if {outcome, treatment} & set(covariates):
            raise ValueError("结果和处理列不能作为倾向得分协变量")
        if bootstrap < 0 or not 0 < confidence < 1:
            raise ValueError("重抽样次数或置信水平无效")
        if bootstrap and method not in {"kernel", "local_linear"}:
            raise ValueError("普通个体 bootstrap 此处仅用于平滑匹配")
        model = PropensityMatcher(method, neighbors, replacement, ties, caliper, bandwidth, kernel, common, scale, assignment, order)
        data = Dataset.read(table, sheet)
        result = model.fit(data, outcome, treatment, covariates, propensity, id_column, target, details)
        if bootstrap:
            draws = {name: [] for name in result["effects"]}
            rng = np.random.default_rng(seed)
            for _ in range(bootstrap):
                sample = Dataset(data.frame.iloc[rng.integers(0, len(data.frame), size=len(data.frame))].reset_index(drop=True))
                try:
                    estimate = model.fit(sample, outcome, treatment, covariates, propensity, None, target, details=False)
                except ValueError:
                    continue
                for name, effect in estimate["effects"].items():
                    if effect["estimate"] is not None:
                        draws[name].append(effect["estimate"])
            for name, estimates in draws.items():
                row = {"requested": bootstrap, "successful": len(estimates)}
                if len(estimates) >= 20:
                    row.update(se=np.std(estimates, ddof=1),
                               ci=np.quantile(estimates, [(1-confidence)/2, (1+confidence)/2]))
                result["effects"][name]["bootstrap"] = row
            result["notes"].append("个体配对重抽样假定观测独立，若倾向得分由协变量估计，则每次重估。")
        return result

    def forest_weights(self, y: list[float], treatment: list[float], weights: list[float] | None = None,
                       leaves: list[list[int]] | None = None, target_leaves: list[int] | None = None):
        """按题给权重或多棵树的同叶编号，计算局部处理与对照的加权均值。"""
        if weights is None:
            if not leaves or target_leaves is None or len(leaves) != len(target_leaves):
                raise ValueError("请给权重，或给每棵树的样本叶编号和目标叶编号")
            vectors = []
            for row, target in zip(leaves, target_leaves):
                same = np.asarray(row) == target
                if len(row) != len(y) or not same.any():
                    raise ValueError("各树必须覆盖全部样本且目标叶有样本")
                vectors.append(same / same.sum())
            weights = np.mean(vectors, axis=0)
        return {"weights": weights, **ForestEffects.local(y, treatment, weights)}

    def causal_forest(self, table: TableSource, outcome: str, treatment: str, features: list[str],
                      controls: list[str] | None = None, new_table: TableSource | None = None,
                      trees: int = 100, seed: int = 42, sheet: str | int = 0):
        """拟合交叉拟合因果森林，输出 CATE、区间、样本 ATE 和重叠诊断。"""
        if {outcome, treatment} & set(features + (controls or [])):
            raise ValueError("结果和处理列不能作为协变量")
        return ForestEffects.train(Dataset.read(table, sheet), outcome, treatment, features, controls or [], new_table, trees, seed)

    def potential_outcomes(self, treated: list[float], control: list[float], treatment: list[float]):
        """从题给两种潜在结果计算 ATE、ATT、ATU、观测均值差及选择偏差。"""
        y1, y0, d = numeric(treated), numeric(control), numeric(treatment)
        if not len(y1) == len(y0) == len(d) or set(d) != {0, 1}:
            raise ValueError("数组需等长，且含处理与对照")
        effect = y1 - y0
        return {"effect": effect, "observed": np.where(d == 1, y1, y0), "ATE": effect.mean(), "ATT": effect[d == 1].mean(),
                "ATU": effect[d == 0].mean(), "treated_share": d.mean(), "raw_difference": y1[d == 1].mean() - y0[d == 0].mean(),
                "selection_bias": y0[d == 1].mean() - y0[d == 0].mean()}

    def did(self, table: TableSource, entity: str, period: str, outcome: str, treatment: str,
            controls: list[str] | None = None, method: Literal["twfe", "stacked"] = "stacked",
            leads: int = -3, lags: int = 3, baseline: int = -1, control_group: Literal["never", "not_yet"] = "never",
            confidence: float = .95, sheet: str | int = 0, unit_trends: bool = False,
            cohorts: list[int] | None = None):
        """双向固定效应或分批次堆叠 DID、事件研究、个体趋势稳健性和聚类推断。"""
        columns = [entity, period, outcome, treatment, *(controls or [])]
        if len(set(columns)) != len(columns):
            raise ValueError("面板列角色需要互不重复")
        model = PolicyEvaluator(Dataset.read(table, sheet), entity, period, outcome, treatment, controls or [])
        if method == "twfe" and cohorts is not None:
            raise ValueError("指定批次请使用 stacked")
        return (model.simple(confidence, unit_trends) if method == "twfe"
                else model.stacked(leads, lags, baseline, confidence, control_group, unit_trends, cohorts))


class ExerciseOperations:
    def gini(self, labels: list[str | int], splits: list[dict]):
        """逐候选切点验算节点 Gini 与加权不纯度下降。left 使用从零开始的行号。"""
        if not labels:
            raise ValueError("请提供样本标签")
        y = np.asarray(labels)
        def node(values):
            labels, counts = np.unique(values, return_counts=True)
            rate = counts / counts.sum()
            return {"counts": dict(zip(labels, counts)), "gini": 1 - rate @ rate}
        parent = node(y)
        candidates = []
        for split in splits:
            indices = set(split["left"])
            if not indices or len(indices) >= len(y) or min(indices) < 0 or max(indices) >= len(y):
                raise ValueError("左右节点都须有有效的样本号")
            left = np.isin(np.arange(len(y)), list(indices))
            a, b = node(y[left]), node(y[~left])
            weighted = (left.sum()*a["gini"] + (~left).sum()*b["gini"]) / len(y)
            candidates.append({"name": split.get("name"), "left": a, "right": b, "weighted": weighted,
                               "decrease": parent["gini"] - weighted})
        return {"parent": parent, "splits": candidates, "best": max(candidates, key=lambda x: x["decrease"], default=None)}

    def kmeans_step(self, X: list[list[float]], centers: list[list[float]], iterations: int = 1):
        """按题给初始中心演示 K-means，输出每一轮距离、分组、中心与目标函数。"""
        X, centers = numeric(X, 2), numeric(centers, 2)
        if X.shape[1] != centers.shape[1] or not 1 <= len(centers) <= len(X) or iterations < 1:
            raise ValueError("中心维度、数量或迭代次数无效")
        history = []
        for _ in range(iterations):
            distances = np.sum((X[:, None] - centers[None])**2, axis=-1)
            assignment = distances.argmin(axis=1)
            updated = np.stack([X[assignment == k].mean(axis=0) if np.any(assignment == k) else center
                                for k, center in enumerate(centers)])
            history.append({"begin_centers": centers, "squared_distances": distances, "cluster": assignment,
                            "end_centers": updated, "sse": np.sum((X - updated[assignment])**2),
                            "empty": [k for k in range(len(centers)) if not np.any(assignment == k)]})
            if np.allclose(centers, updated, rtol=0, atol=1e-12):
                break
            centers = updated
        return {"iterations": history, "tie_rule": "按中心输入顺序；空簇保留原中心"}

    def fourier(self, x: list[float], harmonics: int = 10, period: float = 2*np.pi, center: float = 0,
                low: float = -1, high: float = 1, duty: float = .5):
        """计算周期阶梯波的傅里叶系数、截断近似和参考值。"""
        locations = numeric(x)
        if harmonics < 1 or period <= 0 or not 0 < duty < 1:
            raise ValueError("谐波、周期和高电平占比无效")
        n = np.arange(1, harmonics + 1)
        theta = 2*np.pi*(locations - center)/period
        a = (high-low)*np.sin(2*np.pi*n*duty)/(np.pi*n)
        b = (high-low)*(1-np.cos(2*np.pi*n*duty))/(np.pi*n)
        mean = low + (high-low)*duty
        angle = theta[:,None]*n
        phase = np.mod((locations-center)/period, 1)
        truth = np.where(phase < duty, high, low)
        return {"x": locations, "harmonics": n, "a": a, "b": b, "mean": mean, "truth": truth,
                "approximation": mean + np.cos(angle)@a + np.sin(angle)@b,
                "convention": "高值区间从 center 开始，覆盖一个周期的 duty 比例"}

    def lstm_cell(self, x: list[float], h: list[float], c: list[float], W: list[list[float]],
                  U: list[list[float]], b: list[float], dh: list[float] | None = None, dc: list[float] | None = None):
        """LSTM 一步前向和反向验算。矩阵按输入行、门列存储，四组门顺序 f/i/g/o。"""
        x, h, c, W, U, b = numeric(x), numeric(h), numeric(c), numeric(W, 2), numeric(U, 2), numeric(b)
        width = len(h)
        if len(c) != width or W.shape != (len(x), 4*width) or U.shape != (width, 4*width) or b.shape != (4*width,):
            raise ValueError("LSTM 门权重与状态的维度不匹配")
        hidden, cell, gates = LSTMCell.forward(x, h, c, W, U, b)
        result = {"h": hidden, "c": cell, **dict(zip(["f", "i", "g", "o"], gates))}
        if dh is not None or dc is not None:
            dh = numeric(dh) if dh is not None else np.zeros(width)
            dc = numeric(dc) if dc is not None else np.zeros(width)
            if len(dh) != width or len(dc) != width:
                raise ValueError("状态梯度与隐藏宽度不匹配")
            dz, previous_c = LSTMCell.backward(dh, dc, cell, c, gates)
            result["gradients"] = {"x": dz@W.T, "previous_h": dz@U.T, "previous_c": previous_c,
                                   "W": np.outer(x, dz), "U": np.outer(h, dz), "b": dz}
        return result


class ForecastOperations:
    def windows(self, table: TableSource, columns: list[str], date: str | None = None, window: int = 10,
                test_size: float = .2, cutoff: str | None = None, standardize: bool = True,
                target_columns: list[str] | None = None, sheet: str | int = 0):
        """按时间切分，输出仅用训练期拟合的标准化参数、窗口与目标。"""
        d = WindowDataset(Dataset.read(table, sheet), columns, date, window, test_size, cutoff, standardize, target_columns)
        return {"X": d.X, "y": d.y, "shape": d.X.shape, "train_windows": d.split, "dates": d.dates,
                "mean": d.scaler.mean_, "scale": d.scaler.scale_}

    def forecast(self, table: TableSource, columns: list[str], models: list[str], date: str | None = None,
                 window: int = 10, test_size: float = .2, cutoff: str | None = None, standardize: bool = True,
                 target_columns: list[str] | None = None, horizon: int = 0, units: int = 12, epochs: int = 30,
                 learning_rate: float = .005, batch_size: int = 32, seed: int = 42, unit_multiplier: float = 1,
                 ensemble: dict[str, float] | None = None, sheet: str | int = 0):
        """相同窗口比较 OLS、树、LSTM、GRU、Transformer 和最后值基准，支持多步及加权集成。"""
        data = WindowDataset(Dataset.read(table, sheet), columns, date, window, test_size, cutoff, standardize, target_columns)
        return ForecastPipeline(data).run(models, horizon, units, epochs, learning_rate, batch_size, seed, unit_multiplier, ensemble)

    def panel_forecast(self, table: TableSource, entity: str, period: str, target: str, cutoff: int | str,
                       models: list[str], window: int = 3, seed: int = 42, sheet: str | int = 0):
        """按城市等个体构建滞后窗口，按统一时间边界比较 OLS、树和最后值。"""
        return PanelDataset(Dataset.read(table, sheet), entity, period, [target]).forecast(target, window, cutoff, models, seed)
