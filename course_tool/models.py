from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score, silhouette_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

from .data import Dataset, numeric


class BaseModel(ABC):
    @abstractmethod
    def fit(self, X, y=None):
        pass

    @abstractmethod
    def predict(self, X):
        pass


class OLSModel(BaseModel):
    def __init__(self, intercept=True, covariance="classical"):
        self.intercept = intercept
        self.covariance = covariance
        self.coef_ = None

    def design(self, X):
        X = numeric(X, 2)
        return np.column_stack((np.ones(len(X)), X)) if self.intercept else X

    def fit(self, X, y=None):
        design = self.design(X)
        y = numeric(y)
        n, k = design.shape
        if n != len(y) or n <= k:
            raise ValueError("样本数应与 y 一致，并大于待估计系数数目")
        self.coef_, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < k:
            self.coef_ = None
            raise ValueError("设计矩阵不满列秩，请检查重复特征与截距")
        self.fitted_ = design @ self.coef_
        self.residuals_ = y - self.fitted_
        self.df_ = n - k
        self.rss_ = float(self.residuals_ @ self.residuals_)
        self.sigma2_ = self.rss_ / self.df_
        inverse = np.linalg.pinv(design)
        bread = inverse @ inverse.T
        if self.covariance == "classical":
            self.covariance_ = self.sigma2_ * bread
        elif self.covariance in {"HC0", "HC1", "HC3"}:
            leverage = np.einsum("ij,ji->i", design, inverse)
            if self.covariance == "HC3" and np.any(1 - leverage < 1e-12):
                self.coef_ = None
                raise ValueError("存在杠杆值接近 1 的样本，无法计算 HC3 标准误")
            adjusted = self.residuals_
            if self.covariance == "HC3":
                adjusted = adjusted / (1 - leverage)
            if self.covariance == "HC1":
                adjusted = adjusted * np.sqrt(n / self.df_)
            weighted = inverse * adjusted
            self.covariance_ = weighted @ weighted.T
        else:
            self.coef_ = None
            raise ValueError("covariance 可取 classical、HC0、HC1 或 HC3")
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise ValueError("请先拟合 OLS")
        return self.design(X) @ self.coef_

    def inference(self, contrast, null=0.0, alternative="two-sided", confidence=0.95):
        if not 0 < confidence < 1:
            raise ValueError("confidence 应在 0 和 1 之间")
        weights = numeric(contrast)
        estimate = float(weights @ self.coef_)
        se = float(np.sqrt(max(0.0, weights @ self.covariance_ @ weights)))
        critical = stats.t.ppf((1 + confidence) / 2, self.df_)
        result = {"estimate": estimate, "se": se, "ci": [estimate - critical * se, estimate + critical * se],
                  "null": null, "alternative": alternative, "t": None, "p": None}
        if alternative not in {"two-sided", "greater", "less"}:
            raise ValueError("alternative 可取 two-sided、greater 或 less")
        if se > 1e-12:
            t = (estimate - null) / se
            result.update(t=t, p={"two-sided": 2 * stats.t.sf(abs(t), self.df_),
                                 "greater": stats.t.sf(t, self.df_), "less": stats.t.cdf(t, self.df_)}[alternative])
        return result


class SklearnModel(BaseModel):
    def __init__(self, estimator, preprocessor=None):
        self.estimator = estimator
        self.pipeline = Pipeline([("features", preprocessor or "passthrough"), ("model", estimator)])

    def fit(self, X, y=None):
        self.pipeline.fit(X, y)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)


class Preprocessor:
    def __init__(self, features, categorical, standardize, missing):
        if not set(categorical) <= set(features):
            raise ValueError("分类特征应包含在 features 中")
        if missing not in {"error", "impute"}:
            raise ValueError("missing 可取 error 或 impute")
        numeric_cols = [column for column in features if column not in categorical]
        numerical = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True) if missing == "impute" else "passthrough"),
            ("scale", StandardScaler() if standardize else "passthrough"),
        ])
        categories = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True) if missing == "impute" else "passthrough"),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        self.transformer = ColumnTransformer([("numeric", numerical, numeric_cols), ("category", categories, categorical)])


class Evaluator:
    @staticmethod
    def regression(y, predicted):
        errors = np.asarray(y) - np.asarray(predicted)
        return {"rmse": float(np.sqrt(mean_squared_error(y, predicted))),
                "mae": float(mean_absolute_error(y, predicted)),
                "r2": float(r2_score(y, predicted)) if len(y) > 1 else None,
                "rmse_each": np.sqrt(np.mean(errors ** 2, axis=0))}

    @staticmethod
    def classification(y, predicted, probabilities=None, classes=None):
        labels = np.unique(np.concatenate((y, predicted)))
        result = {"labels": labels, "accuracy": accuracy_score(y, predicted),
                  "balanced_accuracy": balanced_accuracy_score(y, predicted),
                  "confusion_matrix": confusion_matrix(y, predicted, labels=labels),
                  "by_class": classification_report(y, predicted, labels=labels, output_dict=True, zero_division=0)}
        if probabilities is not None and len(classes) == 2 and len(np.unique(y)) == 2:
            result["roc_auc"] = roc_auc_score(np.asarray(y) == classes[1], probabilities[:, 1])
        return result


class ClusterClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_clusters=3, random_state=42):
        self.n_clusters, self.random_state = n_clusters, random_state

    def fit(self, X, y):
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.model_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state).fit(X)
        global_rate = np.bincount(encoded) / len(encoded)
        rates = []
        for k in range(self.n_clusters):
            members = encoded[self.model_.labels_ == k]
            rates.append(np.bincount(members, minlength=len(self.classes_)) / len(members) if len(members) else global_rate)
        self.rates_ = np.asarray(rates)
        return self

    def predict_proba(self, X):
        return self.rates_[self.model_.predict(X)]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class Experiment:
    def __init__(self, dataset, features, target, task, categorical=None, missing="error",
                 standardize=False, seed=42):
        self.dataset = dataset
        self.features = features
        self.target = target
        self.task = task
        self.seed = seed
        self.frame = dataset.frame[features]
        self.y = dataset.frame[target]
        if task == "regression":
            numeric(self.y.to_numpy())
        if self.y.isna().any() or (missing == "error" and self.frame.isna().any().any()):
            raise ValueError("结果列不得缺失。特征缺失需明确指定 missing=impute")
        self.preprocessor = Preprocessor(features, categorical or [], standardize, missing).transformer

    def estimator(self, name, options):
        models = {
            "classification": {"tree": DecisionTreeClassifier, "forest": RandomForestClassifier, "kmeans": ClusterClassifier},
            "regression": {"tree": DecisionTreeRegressor, "forest": RandomForestRegressor},
        }
        if name == "xgboost":
            try:
                from xgboost import XGBClassifier, XGBRegressor
            except Exception as error:
                raise ValueError(f"XGBoost 运行库加载失败：{error}") from error
            cls = XGBClassifier if self.task == "classification" else XGBRegressor
            return cls(**{"random_state": self.seed, "n_jobs": 1, **options})
        cls = models[self.task].get(name)
        if cls is None:
            raise ValueError(f"未知模型 {name}")
        return cls(**{"random_state": self.seed, **options})

    def run(self, models, test_size, date, stratify, new_data=None, positive_label=None, threshold=None):
        if not models:
            raise ValueError("请至少指定一个模型")
        if threshold is not None and (self.task != "classification" or not 0 <= threshold <= 1):
            raise ValueError("分类阈值应在 0 与 1 之间")
        train, test = self.dataset.split(test_size, self.seed, date, self.target if stratify else None)
        if not len(train) or not len(test):
            raise ValueError("切分后训练集或测试集为空")
        X_train, X_test = self.frame.iloc[train], self.frame.iloc[test]
        y_train, y_test = self.y.iloc[train], self.y.iloc[test]
        results = []
        for specification in models:
            name = specification["name"]
            estimator = self.estimator(name, specification.get("params", {}))
            preprocessor = clone(self.preprocessor)
            components = specification.get("pca_components")
            if components is not None:
                preprocessor = Pipeline([("encode", preprocessor), ("pca", PCA(n_components=components))])
            model = SklearnModel(estimator, preprocessor)
            encoder = None
            if self.task == "classification":
                from sklearn.preprocessing import LabelEncoder
                encoder = LabelEncoder().fit(y_train)
                if len(encoder.classes_) < 2 or not set(y_test) <= set(encoder.classes_):
                    raise ValueError("训练集需包含至少两类并覆盖测试集类别")
            model.fit(X_train, encoder.transform(y_train) if encoder else y_train)
            predicted = model.predict(X_test)
            entry = {"model": name, "params": estimator.get_params()}
            predict = model.predict
            if encoder:
                classes = encoder.classes_
                proba = model.pipeline.predict_proba
                probabilities = proba(X_test)
                if threshold is not None or positive_label is not None:
                    if len(classes) != 2:
                        raise ValueError("positive_label 和 threshold 适用于二分类")
                    positive = classes[1] if positive_label is None else positive_label
                    if positive not in classes:
                        raise ValueError(f"正类不在训练标签中 {list(classes)}")
                    position = list(classes).index(positive)
                    limit = 0.5 if threshold is None else threshold
                    predict = lambda rows: np.where(proba(rows)[:, position] >= limit, position, 1 - position)
                    predicted = predict(X_test)
                    entry.update(positive_label=positive, threshold=limit)
                predicted = encoder.inverse_transform(predicted)
                entry.update(metrics=Evaluator.classification(y_test, predicted, probabilities, classes),
                             probability_labels=classes, probabilities=probabilities)
            else:
                entry["metrics"] = Evaluator.regression(y_test, predicted)
            entry["predicted"] = predicted
            names = preprocessor.get_feature_names_out().tolist()
            if components is not None:
                entry["explained_ratio"] = preprocessor.named_steps["pca"].explained_variance_ratio_
            if name == "kmeans":
                entry["cluster_to_label"] = encoder.inverse_transform(estimator.rates_.argmax(axis=1))
                entry["label_distribution_by_cluster"] = estimator.rates_
            if hasattr(estimator, "feature_importances_"):
                entry["feature_importances"] = dict(zip(names, estimator.feature_importances_))
            if name == "tree":
                entry["tree_rules"] = export_text(estimator, feature_names=names, max_depth=8)
            if new_data is not None:
                prediction = predict(Dataset.read(new_data).frame[self.features])
                entry["new_prediction"] = encoder.inverse_transform(prediction) if encoder else prediction
            results.append(entry)
        return {"actual": y_test.tolist(), "train_indices": train, "test_indices": test, "models": results}


class ManualPCA:
    def __init__(self, components, standardize=False):
        self.components = components
        self.scaler = StandardScaler(with_std=standardize)
        self.model = PCA(n_components=components)

    def fit(self, X):
        self.model.fit(self.scaler.fit_transform(X))
        return self

    def transform(self, X):
        return self.model.transform(self.scaler.transform(X))


class ClusterModel(BaseModel):
    def __init__(self, clusters, standardize=False, seed=42, initial=None):
        self.scaler = StandardScaler() if standardize else None
        self.initial = initial
        self.clusters = clusters
        self.seed = seed

    def fit(self, X, y=None):
        transformed = self.scaler.fit_transform(X) if self.scaler else X
        initial = "k-means++"
        if self.initial is not None:
            initial = numeric(self.initial, 2)
            if self.scaler:
                initial = self.scaler.transform(initial)
        self.model = KMeans(n_clusters=self.clusters, init=initial, n_init=10 if self.initial is None else 1,
                            random_state=self.seed).fit(transformed)
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X) if self.scaler else X)

    def evaluate(self, X):
        labels = self.model.labels_
        transformed = self.scaler.transform(X) if self.scaler else X
        centers = self.model.cluster_centers_
        return {"labels": labels, "inertia": self.model.inertia_, "iterations": self.model.n_iter_,
                "centers": self.scaler.inverse_transform(centers) if self.scaler else centers,
                "silhouette": silhouette_score(transformed, labels) if 1 < len(set(labels)) < len(X) else None}
