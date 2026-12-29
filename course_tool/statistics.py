from __future__ import annotations

import numpy as np
from scipy import sparse, stats
from scipy.optimize import linear_sum_assignment, linprog
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from .data import Dataset, numeric
from .models import BaseModel


class QuantileModel(BaseModel):
    def __init__(self, quantile, intercept=True):
        if not 0 < quantile < 1:
            raise ValueError("分位点必须在 0 和 1 之间")
        self.quantile = quantile
        self.intercept = intercept
        self.coef_ = None

    def design(self, X):
        return np.column_stack((np.ones(len(X)), X)) if self.intercept else X

    def loss(self, residuals):
        residuals = numeric(residuals)
        return np.maximum(self.quantile * residuals, (self.quantile - 1) * residuals)

    def fit(self, X, y):
        design = self.design(X)
        n, p = design.shape
        if np.linalg.matrix_rank(design) < p:
            raise ValueError("分位数回归设计矩阵不满列秩")
        identity = sparse.eye(n, format="csr")
        result = linprog(np.r_[np.zeros(p), np.full(n, self.quantile), np.full(n, 1 - self.quantile)],
                         A_eq=sparse.hstack([design, identity, -identity], format="csr"), b_eq=y,
                         bounds=[(None, None)] * p + [(0, None)] * (2 * n), method="highs")
        if not result.success:
            raise ValueError(result.message)
        self.coef_ = result.x[:p]
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise ValueError("请先拟合分位数回归")
        return self.design(X) @ self.coef_


class BoostingRound:
    def __init__(self, regularization, gamma, eta, min_child_weight=0):
        if min(regularization, gamma, min_child_weight) < 0 or not 0 < eta <= 1:
            raise ValueError("正则项和最小 Hessian 应非负，学习率应在 (0,1]")
        self.regularization, self.gamma, self.eta = regularization, gamma, eta
        self.min_child_weight = min_child_weight

    def node(self, g, h):
        G, H = g.sum(), h.sum()
        denominator = H + self.regularization
        if denominator <= 0:
            raise ValueError("H + lambda 必须为正")
        return {"G": G, "H": H, "weight": -G / denominator, "score": G**2 / denominator}

    def run(self, X, y, predictions, candidates, objective, prediction_scale, gradients=None, hessians=None):
        if objective not in {"binary", "squared", "custom"}:
            raise ValueError("objective 可取 binary、squared 或 custom")
        if objective == "binary":
            if prediction_scale not in {"score", "probability"} or not set(y) <= {0, 1}:
                raise ValueError("二分类需要 0/1 标签及 score 或 probability 输入")
            if prediction_scale == "probability" and np.any((predictions <= 0) | (predictions >= 1)):
                raise ValueError("初始概率必须严格介于 0 和 1")
            scores = predictions if prediction_scale == "score" else logit(predictions)
            probabilities = expit(scores)
            g, h = probabilities - y, probabilities * (1 - probabilities)
        elif objective == "custom":
            scores, g, h = predictions, numeric(gradients), numeric(hessians)
            if np.any(h < 0):
                raise ValueError("Hessian 必须非负")
        else:
            scores, g, h = predictions, predictions - y, np.ones_like(y)
        if not len(X) == len(y) == len(scores) == len(g) == len(h):
            raise ValueError("X、标签、预测及导数的长度应一致")
        parent = self.node(g, h)
        splits = []
        for candidate in candidates:
            feature, threshold = int(candidate["feature"]), float(candidate["threshold"])
            if not 0 <= feature < X.shape[1] or not np.isfinite(threshold):
                raise ValueError("候选特征列或切点无效")
            left = X[:, feature] < threshold
            if not left.any() or left.all():
                continue
            if min(h[left].sum(), h[~left].sum()) < self.min_child_weight:
                continue
            left_node, right_node = self.node(g[left], h[left]), self.node(g[~left], h[~left])
            gain = (left_node["score"] + right_node["score"] - parent["score"]) / 2 - self.gamma
            splits.append({"feature": feature, "threshold": threshold, "left_indices": np.flatnonzero(left),
                           "right_indices": np.flatnonzero(~left), "left": left_node, "right": right_node, "gain": gain})
        best = max(splits, key=lambda item: item["gain"], default=None)
        applied = best is not None and best["gain"] > 0
        weights = np.full(len(y), parent["weight"])
        if applied:
            weights[:] = best["right"]["weight"]
            weights[best["left_indices"]] = best["left"]["weight"]
        updated = scores + self.eta * weights
        return {"gradient": g, "hessian": h, "parent": parent, "candidates": splits, "best": best,
                "split_applied": applied, "updated_scores": updated,
                "updated_probabilities": expit(updated) if objective == "binary" else None}


class PropensityMatcher:
    def __init__(self, method, neighbors, replacement, ties, caliper, bandwidth, kernel, common, scale, assignment, order):
        if method not in {"nearest", "radius", "kernel", "local_linear"}:
            raise ValueError("不支持该匹配方法")
        if kernel not in {"normal", "epan", "uniform", "biweight"} or scale not in {"probability", "logit"}:
            raise ValueError("核函数或倾向得分尺度无效")
        if neighbors < 1 or (caliper is not None and caliper < 0):
            raise ValueError("邻居数应为正整数，卡尺须非负")
        if method == "radius" and caliper is None:
            raise ValueError("半径匹配需要明确半径 caliper")
        if method in {"kernel", "local_linear"} and bandwidth <= 0:
            raise ValueError("带宽须为正")
        if not replacement and (method != "nearest" or ties):
            raise ValueError("不放回仅支持最近邻，并需关闭 ties")
        if assignment not in {"greedy", "optimal"} or order not in {"input", "ascending", "descending"}:
            raise ValueError("匹配分配方式或处理对象顺序无效")
        if assignment == "optimal" and (replacement or neighbors != 1):
            raise ValueError("最优分配仅支持一对一无放回")
        self.method, self.neighbors, self.replacement, self.ties = method, neighbors, replacement, ties
        self.caliper, self.bandwidth, self.kernel, self.common, self.scale = caliper, bandwidth, kernel, common, scale
        self.assignment, self.order = assignment, order

    def weights(self, distances):
        u = distances / self.bandwidth
        kernels = {"normal": lambda: np.exp(-u*u/2), "epan": lambda: np.maximum(1-u*u, 0),
                   "uniform": lambda: (np.abs(u) <= 1).astype(float),
                   "biweight": lambda: np.maximum(1-u*u, 0)**2}
        weights = kernels[self.kernel]()
        if self.method == "local_linear" and len(weights):
            s1, s2 = np.dot(weights, distances), np.dot(weights, distances**2)
            denominator = weights.sum() * s2 - s1**2
            if denominator <= np.finfo(float).eps * max(weights.sum() * s2, s1**2):
                return np.zeros_like(weights)
            return weights * (s2 - s1 * distances) / denominator
        return weights

    def fit(self, data, outcome, treatment, covariates, propensity, id_column, target, details=True):
        if target not in {"ATT", "ATU", "ATE"}:
            raise ValueError("target 应为 ATT、ATU 或 ATE")
        y, d = data.values(outcome), data.values(treatment)
        if set(d) != {0, 1}:
            raise ValueError("处理变量必须含 0 和 1 两组")
        X = data.features(covariates) if covariates else None
        if propensity is None and X is None:
            raise ValueError("需要题给倾向得分或处理前协变量")
        if propensity is None:
            score = LogisticRegression(penalty=None, solver="lbfgs", max_iter=3000).fit(X, d).predict_proba(X)[:, 1]
        else:
            score = data.values(propensity)
        if np.any((score < 0) | (score > 1)) or (self.scale == "logit" and np.any((score == 0) | (score == 1))):
            raise ValueError("倾向得分超出有效范围")
        distances = logit(score) if self.scale == "logit" else score
        ids = data.frame[id_column].to_numpy() if id_column else np.arange(len(d))
        if id_column and (data.frame[id_column].isna().any() or data.frame[id_column].duplicated().any()):
            raise ValueError("样本 ID 应唯一且无缺失")
        ranges = [(score[d == group].min(), score[d == group].max()) for group in (0, 1)]
        lower, upper = max(a for a, _ in ranges), min(b for _, b in ranges)
        eligible = (score >= lower) & (score <= upper) if self.common else np.ones(len(d), dtype=bool)
        results = {}
        for name, source in (("ATT", 1), ("ATU", 0)):
            if target not in {name, "ATE"}:
                continue
            focal = np.flatnonzero((d == source) & eligible)
            comparison = np.flatnonzero((d != source) & eligible)
            if self.order != "input":
                focal = focal[np.argsort(distances[focal] * (1 if self.order == "ascending" else -1), kind="stable")]
            pairs, matched, used = [], [], set()
            assigned = {}
            if self.assignment == "optimal" and len(focal) and len(comparison):
                cost = np.abs(distances[focal, None] - distances[comparison])
                allowed = np.ones(cost.shape, dtype=bool) if self.caliper is None else cost <= self.caliper + 1e-12
                unmatched_cost = (len(focal) + 1) * (cost.max() + 1)
                matrix = np.column_stack((np.where(allowed, cost, 2 * unmatched_cost),
                                          np.full((len(focal), len(focal)), unmatched_cost)))
                rows, cols = linear_sum_assignment(matrix)
                assigned = {focal[r]: comparison[c] for r, c in zip(rows, cols) if c < len(comparison)}
            for i in focal:
                choices = np.array([j for j in comparison if j not in used], dtype=int)
                if self.assignment == "optimal":
                    choices = np.array([assigned[i]], dtype=int) if i in assigned else np.array([], dtype=int)
                distance = distances[choices] - distances[i]
                order = np.argsort(np.abs(distance), kind="stable")
                if self.caliper is not None:
                    order = order[np.abs(distance[order]) <= self.caliper + 1e-12]
                if self.method == "nearest" and len(order) < self.neighbors:
                    continue
                if self.method == "nearest" and len(order) > self.neighbors:
                    cutoff = abs(distance[order[self.neighbors - 1]])
                    order = order[np.abs(distance[order]) <= cutoff + 1e-12] if self.ties else order[:self.neighbors]
                neighbors = choices[order]
                if not len(neighbors):
                    continue
                weights = (self.weights(distance[order]) if self.method in {"kernel", "local_linear"}
                           else np.ones(len(order)))
                keep = np.abs(weights) > 1e-15
                weights, neighbors, order = weights[keep], neighbors[keep], order[keep]
                if not len(weights) or abs(weights.sum()) < 1e-15:
                    continue
                weights = weights / weights.sum()
                counterfactual = weights @ y[neighbors]
                row = {"effect": (y[i] - counterfactual) * (2 * source - 1)}
                if details:
                    row.update(id=ids[i], score=score[i], actual=y[i], counterfactual=counterfactual,
                               matches=[{"id": ids[j], "distance": abs(distance[k]), "weight": w, "outcome": y[j]}
                                        for j, k, w in zip(neighbors, order, weights)])
                    if X is not None:
                        row["covariate_difference"] = X[i] - weights @ X[neighbors]
                pairs.append(row)
                matched.append(i)
                if not self.replacement:
                    used.update(neighbors)
            size = int((d == source).sum())
            result = {"estimate": np.mean([row["effect"] for row in pairs]) if pairs else None,
                      "total": size, "matched": len(pairs), "pairs": pairs,
                      "unmatched_ids": ids[(d == source) & ~np.isin(np.arange(len(d)), matched)]}
            if X is not None and details:
                source_values, other_values = X[d == source], X[d != source]
                pooled = np.sqrt((source_values.var(axis=0) + other_values.var(axis=0)) / 2)
                pooled[pooled == 0] = np.nan
                difference = np.mean([row["covariate_difference"] for row in pairs], axis=0) if pairs else np.full(len(covariates), np.nan)
                result["balance"] = [
                    {"variable": col, "smd_before": a, "smd_after": b}
                    for col, a, b in zip(covariates, (source_values.mean(axis=0) - other_values.mean(axis=0)) / pooled,
                                         difference / pooled)
                ]
            results[name] = result
        if target == "ATE":
            att, atu = results["ATT"], results["ATU"]
            denom = att["matched"] + atu["matched"]
            if att["matched"] and atu["matched"]:
                results["ATE"] = {"estimate": (att["estimate"] * att["matched"] + atu["estimate"] * atu["matched"]) / denom,
                                  "scope": "全样本" if denom == len(d) else "可成功匹配的样本", "matched": denom}
            else:
                results["ATE"] = {"estimate": None, "matched": denom}
        return {"effects": results, "overlap": {"lower": lower, "upper": upper, "group_ranges": ranges},
                "scores": score, "treatment": d, "parameters": vars(self),
                "raw_difference": y[d == 1].mean() - y[d == 0].mean(),
                "assumptions": ["条件独立", "共同支撑", "处理定义一致和无相互干扰"],
                "notes": ["平衡用原组别固定标准差。剔除后结果对应实际匹配样本。"]}


class ForestEffects:
    @staticmethod
    def local(y, treatment, weights):
        y, treatment, weights = numeric(y), numeric(treatment), numeric(weights)
        if not len(y) == len(treatment) == len(weights) or not set(treatment) <= {0, 1} or np.any(weights < 0):
            raise ValueError("结果、0/1 处理和非负权重需等长")
        treated, controls = weights * treatment, weights * (1 - treatment)
        if min(treated.sum(), controls.sum()) <= 0:
            raise ValueError("局部邻域需要两组均有正权重")
        mu1, mu0 = treated @ y / treated.sum(), controls @ y / controls.sum()
        return {"treated_weight": treated.sum(), "control_weight": controls.sum(), "mu1": mu1,
                "mu0": mu0, "cate": mu1 - mu0, "normalized_treated": treated / treated.sum(),
                "normalized_control": controls / controls.sum()}

    @staticmethod
    def train(data, y, treatment, features, controls, new_data, trees, seed):
        try:
            from econml.dml import CausalForestDML
        except ImportError as error:
            raise ValueError(f"完整因果森林运行库加载失败：{error}") from error
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.model_selection import StratifiedKFold, cross_val_predict

        X, Y, T = data.features(features), data.values(y), data.values(treatment).astype(int)
        raw_treatment = data.values(treatment)
        if set(raw_treatment) != {0, 1} or min(np.bincount(T)) < 5 or trees < 8 or trees % 4:
            raise ValueError("两组至少各 5 个样本，trees 须为不小于 8 的 4 的倍数")
        W = data.features(controls) if controls else None
        nuisance_y = RandomForestRegressor(n_estimators=50, min_samples_leaf=5, random_state=seed)
        nuisance_t = RandomForestClassifier(n_estimators=50, min_samples_leaf=5, random_state=seed)
        cv = StratifiedKFold(3, shuffle=True, random_state=seed)
        design = np.column_stack((X, W)) if W is not None else X
        propensity = cross_val_predict(nuisance_t, design, T, cv=cv, method="predict_proba")[:, 1]
        model = CausalForestDML(model_y=nuisance_y, model_t=nuisance_t, discrete_treatment=True,
                                n_estimators=trees, random_state=seed, n_jobs=1, cv=cv)
        model.fit(Y, T, X=X, W=W)
        test = Dataset.read(new_data).features(features) if new_data is not None else X
        low, high = model.effect_interval(test)
        return {"cate": model.effect(test), "ci_low": low, "ci_high": high, "sample_ate": np.asarray(model.ate_).item(),
                "sample_ate_se": np.asarray(model.ate_stderr_).item(), "feature_importance": dict(zip(features, model.feature_importances_)),
                "overlap": {"propensity_oof": propensity, "quantiles": np.quantile(propensity, [0, .05, .5, .95, 1]),
                            "inside_05_95_fraction": np.mean((propensity >= .05) & (propensity <= .95))},
                "method": "EconML CausalForestDML，交叉拟合与 honest forest"}
