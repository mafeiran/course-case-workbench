from __future__ import annotations

import os
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from .workbench import Workbench


class WorkbenchServer:
    def __init__(self):
        self.workbench = Workbench()
        self.mcp = FastMCP("course-case", instructions="先查看 schema。用结构化操作执行课程计算并核对中间量。")
        for method in (self.describe, self.inspect_data, self.run_operation, self.run_plan):
            self.mcp.tool()(method)

    def describe(self, operation: str | None = None) -> dict[str, Any]:
        """列出课程操作。传操作名可查完整参数、必填项和默认值。"""
        return {"result": self.workbench.describe(operation)}

    def inspect_data(self, table: str | list[dict] | dict, sheet: str | int = 0) -> dict[str, Any]:
        """检查老师提供的本地数据、粘贴的表格或 JSON 行。"""
        return self.workbench.run("inspect", {"table": table, "sheet": sheet})

    def run_operation(self, operation: str, arguments: dict[str, Any],
                      save_to: str | None = None, summary_only: bool = False) -> dict[str, Any]:
        """运行单个操作。save_to 保存完整 JSON；大结果请同时使用 summary_only。"""
        if summary_only and not save_to:
            raise ValueError("精简返回需要指定结果文件")
        result = self.workbench.run(operation, arguments)
        path = self.workbench.save(result, save_to) if save_to else None
        return {"result": summarize(result) if summary_only else result, "saved_to": path}

    def run_plan(self, steps: list[dict[str, Any]], save_to: str | None = None,
                 summary_only: bool = False) -> dict[str, Any]:
        """逐步运行，参数可用 {"$ref":"步骤ID.字段"} 引用先前结果。错误时保留已完成步骤。"""
        if summary_only and not save_to:
            raise ValueError("精简返回需要指定结果文件")
        result = self.workbench.run_plan(steps)
        path = self.workbench.save(result, save_to) if save_to else None
        return {"result": summarize(result) if summary_only else result, "saved_to": path}

    def serve(self):
        original = sys.stdin, sys.stdout
        reader = os.fdopen(os.dup(original[0].fileno()), "r", encoding="utf-8")
        writer = os.fdopen(os.dup(original[1].fileno()), "w", encoding="utf-8")
        sys.stdin, sys.stdout = reader, writer
        try:
            self.mcp.run(transport="stdio")
        finally:
            sys.stdin, sys.stdout = original
            for stream in (reader, writer):
                if not stream.closed:
                    stream.close()



def summarize(value, depth=0):
    if isinstance(value, list):
        if len(value) > 12 or depth > 5:
            return {"count": len(value), "first": summarize(value[:2], depth + 1) if depth <= 5 else None}
        return [summarize(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {key: summarize(entry, depth + 1) for key, entry in value.items()}
    return value
