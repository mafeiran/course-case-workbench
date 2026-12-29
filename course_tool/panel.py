from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from .data import numeric
from .models import Evaluator


class PanelDataset:
    def __init__(self, data, entity, period, columns):
        self.entity, self.period = entity, period
        self.frame = data.frame[[entity, period, *columns]].copy()
        if self.frame[[entity, period]].isna().any().any() or self.frame.duplicated([entity, period]).any():
            raise ValueError("个体与时期应完整且组合唯一")
        self.frame = self.frame.sort_values([entity, period])
        numeric(self.frame[columns].to_numpy(), 2)

    def forecast(self, target, window, cutoff, models, seed):
        if window < 1 or not models:
            raise ValueError("窗口应为正整数并指定模型")
        grouped = self.frame.groupby(self.entity, sort=False)
        lags = [f"lag_{i}" for i in range(1, window + 1)]
        frame = self.frame.assign(**{name: grouped[target].shift(i) for i, name in enumerate(lags, 1)}).dropna()
        if frame.empty:
            raise ValueError("没有足够的历史观测构建窗口")
        train, test = frame[frame[self.period] < cutoff], frame[frame[self.period] >= cutoff]
        if train.empty or test.empty:
            raise ValueError("训练或测试窗口为空，请检查 cutoff")
        estimators = {"ols": LinearRegression(), "tree": DecisionTreeRegressor(max_depth=5, random_state=seed)}
        entries = {}
        for name in models:
            if name not in {"last", *estimators}:
                raise ValueError(f"面板预测不支持 {name}")
            predicted = test[lags[0]].to_numpy() if name == "last" else clone(estimators[name]).fit(train[lags], train[target]).predict(test[lags])
            entries[name] = {"predicted": predicted, "metrics": Evaluator.regression(test[target], predicted)}
        return {"train_windows": len(train), "test_windows": len(test), "entity": test[self.entity].tolist(),
                "period": test[self.period].tolist(), "actual": test[target].tolist(), "models": entries,
                "notes": ["窗口在个体内构造，按观测顺序滞后；请核对缺期是否符合题意。"]}


class FixedEffectsModel:
    def fit(self, frame, outcome, predictors, effects, cluster, confidence, trend=None):
        if not 0 < confidence < 1:
            raise ValueError("confidence 应在 0 和 1 之间")
        values = numeric(frame[[outcome, *predictors]].to_numpy(), 2).copy()
        grouped = [pd.factorize(frame[column], sort=False)[0] for column in effects]
        if any(np.any(codes < 0) for codes in grouped):
            raise ValueError("固定效应列有缺失")
        if trend is not None:
            time = numeric(frame[trend])
            group = grouped[0]
            slope_matrix = np.eye(group.max() + 1)[group] * (time - time.mean())[:, None]
            transformed = self.within(np.column_stack((values, slope_matrix)), grouped)
            values, slopes = transformed[:, :values.shape[1]], transformed[:, values.shape[1]:]
            values -= slopes @ np.linalg.lstsq(slopes, values, rcond=1e-10)[0]
        else:
            values = self.within(values, grouped)
        y, design = values[:, 0], values[:, 1:]
        coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-10)
        if rank != len(predictors):
            raise ValueError("有解释变量被固定效应吸收或存在共线性")
        residual = y - design @ coef
        ids, groups = pd.factorize(frame[cluster], sort=False)
        if len(groups) < 2 or (ids < 0).any():
            raise ValueError("聚类标准误需要至少两个完整的聚类")
        scores = pd.DataFrame(design * residual[:, None]).groupby(ids).sum().to_numpy()
        inverse = np.linalg.pinv(design, rcond=1e-10)
        bread = inverse @ inverse.T
        covariance = len(groups) / (len(groups) - 1) * (bread @ scores.T @ scores @ bread)
        se = np.sqrt(np.maximum(np.diag(covariance), 0))
        df = len(groups) - 1
        critical = stats.t.ppf((1 + confidence) / 2, df)
        rows = {name: {"estimate": value, "se": err, "p": 2 * stats.t.sf(abs(value / err), df) if err > 1e-14 else None,
                       "ci": [value - critical * err, value + critical * err]}
                for name, value, err in zip(predictors, coef, se)}
        return rows, covariance, len(groups)


    @staticmethod
    def within(values, groups):
        original = values.copy()
        for _ in range(2500):
            before = values.copy()
            for codes in groups:
                values -= pd.DataFrame(values).groupby(codes, sort=False).transform("mean").to_numpy()
            if np.max(np.abs(values - before)) <= 1e-10 * max(1, np.abs(original).max()):
                return values
        raise ValueError("固定效应交替去均值未收敛")


class PolicyEvaluator:
    def __init__(self, table, entity, period, outcome, treatment, controls):
        self.panel = PanelDataset(table, entity, period, [outcome, treatment, *controls])
        self.entity, self.period, self.outcome, self.treatment, self.controls = entity, period, outcome, treatment, controls

    def simple(self, confidence, unit_trends=False):
        f = self.panel.frame
        if set(f[self.treatment]) != {0, 1}:
            raise ValueError("处理列须为 0/1")
        rows, _, groups = FixedEffectsModel().fit(f, self.outcome, [self.treatment, *self.controls],
                                                  [self.entity, self.period], self.entity, confidence,
                                                  trend=self.period if unit_trends else None)
        return {"coefficients": rows, "clusters": groups, "observations": len(f), "method": "个体和时期双向固定效应", "unit_linear_trends": unit_trends}

    def stacked(self, leads, lags, baseline, confidence, control_group, unit_trends=False, cohorts=None):
        f = self.panel.frame.copy()
        year_values = numeric(f[self.period])
        if np.any(year_values != year_values.astype(int)) or set(f[self.treatment]) != {0, 1}:
            raise ValueError("堆叠 DID 需要整数年份和 0/1 处理状态")
        diff = f.groupby(self.entity)[self.treatment].diff()
        if (diff < 0).any():
            raise ValueError("发现处理退出，当前堆叠设计需要首次接受后持续处理")
        if not leads < baseline < lags or baseline >= 0 or control_group not in {"never", "not_yet"}:
            raise ValueError("事件窗口、基准期或对照规则无效")
        cohort = f[f[self.treatment] == 1].groupby(self.entity)[self.period].min()
        f["_cohort"] = f[self.entity].map(cohort)
        frames = []
        inclusion = []
        unknown = set(cohorts or []) - set(cohort.unique())
        if unknown:
            raise ValueError(f"数据中没有指定批次 {sorted(unknown)}")
        for year in sorted(cohort.unique() if cohorts is None else set(cohorts)):
            controls = f["_cohort"].isna()
            if control_group == "not_yet":
                controls |= f["_cohort"] > year + lags
            sub = f.loc[(controls | (f["_cohort"] == year)) & f[self.period].between(year + leads, year + lags)].copy()
            sub["_treated"] = sub["_cohort"] == year
            sub["_relative"] = sub[self.period] - year
            has_baseline_and_post = sub.groupby(self.entity)["_relative"].agg(lambda timings: baseline in set(timings) and any(timings >= 0))
            sub = sub[sub[self.entity].isin(has_baseline_and_post[has_baseline_and_post].index)].copy()
            if sub["_treated"].nunique() < 2:
                continue
            sub["_stack_entity"] = list(zip([year] * len(sub), sub[self.entity]))
            sub["_stack_period"] = list(zip([year] * len(sub), sub[self.period]))
            frames.append(sub)
            inclusion.append({"cohort": year, "treated": sub.loc[sub["_treated"], self.entity].nunique(),
                              "controls": sub.loc[~sub["_treated"], self.entity].nunique()})
        if not frames:
            raise ValueError("没有满足窗口、基准期和对照组条件的批次")
        stack = pd.concat(frames, ignore_index=True)
        supported = {time for time, part in stack.groupby("_relative") if part["_treated"].nunique() == 2}
        if baseline not in supported:
            raise ValueError("基准期缺少可比较的处理与对照样本")
        times = sorted(supported - {baseline})
        names = []
        for time in times:
            name = f"event_{time}"
            stack[name] = (stack["_relative"].eq(time) & stack["_treated"]).astype(float)
            names.append(name)
        effects = ["_stack_entity", "_stack_period"]
        trend = self.period if unit_trends else None
        rows, covariance, groups = FixedEffectsModel().fit(stack, self.outcome, names+self.controls, effects, self.entity, confidence)
        stack["_post_treated"] = ((stack["_relative"] >= 0) & stack["_treated"]).astype(float)
        did, _, _ = FixedEffectsModel().fit(stack, self.outcome, ["_post_treated", *self.controls], effects, self.entity, confidence,
                                           trend=trend)
        pre = [i for i, time in enumerate(times) if time < 0]
        joint = None
        if pre:
            subcov = covariance[np.ix_(pre, pre)]
            rank = np.linalg.matrix_rank(subcov)
            if rank == len(pre):
                values = np.array([rows[names[i]]["estimate"] for i in pre])
                chi2 = values @ np.linalg.solve(subcov, values)
                joint = {"chi2": chi2, "df": rank, "p": stats.chi2.sf(chi2, rank)}
        events = [{"relative_time": t, **rows[n]} for t, n in zip(times, names)]
        events.append({"relative_time": baseline, "estimate": 0, "ci": [0, 0], "reference": True})
        return {"did": did["_post_treated"], "events": sorted(events, key=lambda item: item["relative_time"]),
                "pretrend_joint": joint, "cohorts": inclusion, "observations": len(stack), "clusters": groups,
                "did_unit_linear_trends": unit_trends,
                "event_model": "事件研究未加入个体线性趋势，用于相同批次样本的前趋势核查",
                "method": "未加权堆叠回归，批次×个体与批次×时期固定效应，按原个体聚类",
                "notes": ["DID 系数依赖批次与观测权重，不自动等于所有处理对象的平均效应。",
                          "因果解释还需要平行趋势、无预期和合适对照。"]}
