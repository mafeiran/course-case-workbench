from __future__ import annotations

import inspect
import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, create_model

from .operations import (DataOperations, ExerciseOperations, ForecastOperations,
                         ModelOperations, StatisticalOperations)


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    operation: str
    arguments: dict[str, Any]


class Operation:
    def __init__(self, method):
        self.method = method
        self.description = inspect.getdoc(method)
        signature = inspect.signature(method)
        hints = get_type_hints(method)
        fields = {
            name: (hints[name], ... if value.default is inspect.Parameter.empty else value.default)
            for name, value in signature.parameters.items()
        }
        self.schema = create_model(method.__name__, __config__=ConfigDict(extra="forbid"), **fields)

    def execute(self, arguments):
        validated = self.schema.model_validate(arguments)
        values = {name: getattr(validated, name) for name in self.schema.model_fields}
        return json_value(self.method(**values))


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, date):
        return value.isoformat()
    return value


class Workbench:
    def __init__(self):
        modules = (DataOperations(), ModelOperations(), StatisticalOperations(), ExerciseOperations(), ForecastOperations())
        self.operations = {
            method.__name__: Operation(method)
            for module in modules
            for name, method in inspect.getmembers(module, inspect.ismethod)
            if not name.startswith("_")
        }

    def describe(self, operation=None):
        if operation is not None:
            selected = self.lookup(operation)
            return {"operation": operation, "description": selected.description, "schema": selected.schema.model_json_schema()}
        return [{"operation": name, "description": item.description} for name, item in self.operations.items()]

    def lookup(self, name):
        if name not in self.operations:
            raise ValueError(f"未知操作 {name}。请先调用 describe")
        return self.operations[name]

    def run(self, operation, arguments):
        return self.lookup(operation).execute(arguments)

    def run_plan(self, steps):
        if not steps:
            raise ValueError("流程至少需要一步")
        plan = [Step.model_validate(step) for step in steps]
        ids = [step.id for step in plan]
        if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", step_id) for step_id in ids):
            raise ValueError("步骤 ID 须唯一，只能包含字母、数字、连接符或下划线")
        results = {}
        for step in plan:
            try:
                results[step.id] = self.run(step.operation, self.resolve(step.arguments, results))
            except Exception as error:
                return {"complete": False, "steps": results, "failed": step.id,
                        "error": f"{type(error).__name__}: {error}"}
        return {"complete": True, "steps": results}

    def resolve(self, value, results):
        if isinstance(value, list):
            return [self.resolve(item, results) for item in value]
        if isinstance(value, dict):
            if set(value) == {"$ref"}:
                pieces = value["$ref"].split(".")
                current = results
                for key in pieces:
                    current = current[int(key)] if isinstance(current, list) else current[key]
                return current
            return {key: self.resolve(item, results) for key, item in value.items()}
        return value

    @staticmethod
    def save(result, path):
        output = Path(path).expanduser()
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        return str(output.resolve())
