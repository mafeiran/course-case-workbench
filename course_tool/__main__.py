from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="course-case", description="非参数统计与面向对象的程序设计案例工具")
    commands = parser.add_subparsers(dest="command")
    describe = commands.add_parser("describe", help="列出操作或查看参数")
    describe.add_argument("operation", nargs="?")
    for name in ("run", "plan"):
        run = commands.add_parser(name)
        run.add_argument("request", help="JSON 文件路径，- 表示标准输入")
        run.add_argument("--output")
    ui = commands.add_parser("app", help="打开本地操作界面")
    ui.add_argument("--port", type=int, default=0)
    ui.add_argument("--no-browser", action="store_true")
    commands.add_parser("mcp", help="启动 stdio MCP 服务")
    commands.add_parser("self-test", help="运行两门课的内置算例")
    args = parser.parse_args()
    if args.command in {None, "app"}:
        from .web import run_app
        run_app(getattr(args, "port", 0), not getattr(args, "no_browser", False))
        return
    if args.command == "mcp":
        from .mcp_server import WorkbenchServer
        WorkbenchServer().serve()
        return
    from .workbench import Workbench
    bench = Workbench()
    exit_code = 0
    try:
        if args.command == "describe":
            result = bench.describe(args.operation)
        elif args.command == "self-test":
            result = self_test(bench)
        else:
            request = json.load(sys.stdin) if args.request == "-" else json.loads(Path(args.request).read_text(encoding="utf-8-sig"))
            result = (bench.run(request["operation"], request["arguments"]) if args.command == "run"
                      else bench.run_plan(request["steps"]))
            if result.get("complete") is False:
                exit_code = 1
            if args.output:
                result = {"saved_to": bench.save(result, args.output), "complete": not exit_code}
    except Exception as error:
        print(json.dumps({"error": f"{type(error).__name__}: {error}"}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if exit_code:
        raise SystemExit(exit_code)


def self_test(bench):
    loss = bench.run("quantile_loss", {"residuals": [2, -2], "quantile": .75})
    gini = bench.run("gini", {"labels": [0, 0, 1, 1], "splits": [{"left": [0, 1]}]})
    if loss["loss"] != [1.5, .5] or gini["best"]["decrease"] != .5:
        raise ValueError("内置算例未通过")
    return {"ok": True, "checks": ["quantile_loss", "gini"]}


if __name__ == "__main__":
    main()
