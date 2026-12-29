from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def numeric(values, dimensions=1):
    array = np.asarray(values, dtype=float)
    if array.ndim != dimensions or any(size == 0 for size in array.shape):
        raise ValueError(f"需要非空的 {dimensions} 维数值数据")
    if not np.isfinite(array).all():
        raise ValueError("发现缺失值或无穷值，请明确清理规则")
    return array


TableSource = str | list[dict[str, Any]] | dict[str, Any]


@dataclass
class Dataset:
    frame: pd.DataFrame

    @classmethod
    def read(cls, source: TableSource, sheet: str | int = 0):
        if isinstance(source, list):
            frame = pd.DataFrame(source)
        elif isinstance(source, dict) and {"columns", "rows"} <= source.keys():
            frame = pd.DataFrame(source["rows"], columns=source["columns"])
        elif isinstance(source, dict):
            frame = pd.DataFrame(source)
        elif "\n" in source:
            frame = pd.read_csv(StringIO(source), sep=None, engine="python")
        else:
            path = Path(source).expanduser()
            extension = path.suffix.lower()
            if extension == ".xlsx":
                frame = pd.read_excel(path, sheet_name=sheet)
            elif extension == ".dta":
                frame = pd.read_stata(path, convert_categoricals=False)
            elif extension == ".json":
                frame = pd.read_json(path)
            elif extension in {".csv", ".tsv", ".txt"}:
                for encoding in ("utf-8-sig", "gb18030"):
                    try:
                        frame = pd.read_csv(path, sep=None, engine="python", encoding=encoding)
                        break
                    except UnicodeDecodeError:
                        if encoding == "gb18030":
                            raise
            else:
                raise ValueError("数据应为 CSV、TSV、XLSX、DTA、JSON 或题目中给定的表格")
        if frame.empty or frame.columns.has_duplicates:
            raise ValueError("表格为空或列名重复")
        return cls(frame)

    def inspect(self, preview: int = 5):
        return {
            "rows": len(self.frame),
            "columns": [
                {"name": str(column), "dtype": str(self.frame[column].dtype),
                 "missing": int(self.frame[column].isna().sum()),
                 "unique": int(self.frame[column].nunique())}
                for column in self.frame.columns
            ],
            "duplicate_rows": int(self.frame.duplicated().sum()),
            "preview": self.frame.head(preview).to_dict(orient="records"),
        }

    def features(self, columns: list[str]):
        if len(set(columns)) != len(columns) or not columns:
            raise ValueError("特征名应非空且唯一")
        return numeric(self.frame[columns].to_numpy(), 2)

    def values(self, column: str):
        return numeric(self.frame[column].to_numpy())

    def clean(self, columns: list[str], missing: str = "error", deduplicate: bool = False):
        selected = self.frame[columns].copy() if columns else self.frame.copy()
        if missing == "drop":
            selected = selected.dropna()
        elif missing == "error":
            if selected.isna().any().any():
                raise ValueError("选中列存在缺失值，请给定删行或训练集插补规则")
        else:
            raise ValueError("missing 可取 error 或 drop")
        if deduplicate:
            selected = selected.drop_duplicates()
        if selected.empty:
            raise ValueError("清理后没有样本")
        return {"data": selected.to_dict(orient="records"), "rows_removed": len(self.frame) - len(selected)}

    def split(self, test_size=0.25, seed=42, date=None, stratify=None):
        if not 0 < test_size < 1:
            raise ValueError("test_size 应在 0 和 1 之间")
        if date:
            if stratify:
                raise ValueError("时间切分不能同时按标签分层")
            dates = pd.to_datetime(self.frame[date], errors="raise")
            if dates.isna().any():
                raise ValueError("日期存在缺失")
            ordered = dates.sort_values(kind="stable")
            cutoff = ordered.iloc[int(len(ordered) * (1 - test_size))]
            train = ordered.index[ordered < cutoff].to_numpy()
            test = ordered.index[ordered >= cutoff].to_numpy()
            if not len(train) or not len(test):
                raise ValueError("切分后有一组为空，可能由于日期重复")
            return train, test
        labels = self.frame[stratify] if stratify else None
        return train_test_split(np.arange(len(self.frame)), test_size=test_size, random_state=seed, stratify=labels)
