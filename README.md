# 双课案例工具

本地软件用于非参数统计与面向对象的程序设计。可在浏览器界面操作，也可从 Codex 调用本地 MCP。两种入口和命令行共用同一套 Python 实现。题目数据在本机读取和计算。

## 打开软件

从 GitHub Releases 下载与你电脑系统匹配的发行包，完整解压。进入解压后的目录，Windows 双击「打开软件.cmd」，Apple Silicon Mac 双击「打开软件.command」，Linux 从终端运行 ./course-case app。界面自动打开在本地浏览器。

选择操作，导入文件或粘贴表格，填写题设参数。单击「查看字段」可以检查表头，单击「运行」可查看结果和支持的图形，再下载完整 JSON。关闭启动终端会结束软件。

发行包内含 Python 核心、完整 XGBoost 与因果森林运行库。GRU 和 Transformer 另用带 training 扩展的源码入口运行。LSTM 的 NumPy 训练与门控验算已内置。

## 连接 Codex

先用发行包里的 course-case self-test 自检。然后在终端用实际的绝对路径注册服务。

~~~sh
codex mcp add course-case -- "/完整路径/course-case" mcp
codex mcp list
~~~

Windows 把可执行文件替换为解压目录内的 course-case.exe。路径含空格时保留引号。将发行包内 .agents/skills/course-case-workbench 目录复制到考试工作区的 .agents/skills/ 下，打开该工作区的新 Codex 会话。也可以在同一会话里让 Codex 先读取 SKILL.md，再按其中的接口调用。用完可运行 codex mcp remove course-case。

考场按顺序输入提示词可参考 [考试工作区使用方式](COURSE-CASE-REQUESTS.md)。题目给数据文件时，在 Codex 里给出文件路径、用途和解题步骤。小表格也可直接粘贴。第一条提示词可要求 Codex 先检查 MCP、查看操作参数并读取表头。后续写明变量、选用方法、计算顺序和需要检查的结果。复杂题先用 inspect_data，再调用一个操作或用 run_plan 串接多个操作。

## 从源码运行

使用 Python 3.11 和 uv。解压即用的发行包无需本节步骤。

~~~sh
uv sync --locked --extra forest --extra xgboost
uv run --no-sync course-case self-test
uv run --no-sync course-case app
~~~

macOS 源码环境使用 XGBoost 时需要 OpenMP 运行库，可用 brew install libomp。若源码放在 exFAT 盘，可将 UV_PROJECT_ENVIRONMENT 指向内置盘的虚拟环境目录。需要运行 GRU 和 Transformer 时，可在 uv sync 加上 --extra training。训练扩展会安装 TensorFlow。

Codex 未注册 MCP 时，可以运行 course-case describe 查询操作和参数，用 course-case run 请求.json 执行，或用 course-case plan 流程.json 执行多步。操作 JSON 包含 operation 和 arguments 两个键。流程 JSON 含 steps 数组。步骤结构是 id、operation、arguments，引用上一步可用 {"$ref":"步骤ID.输出字段"}。传入 --output 结果.json 可保存完整结果，路径须为新文件。源码入口把上述命令前加 uv run --no-sync。

## 实现与验收

Dataset 负责读表和划分，BaseModel 声明拟合与预测接口，各模型保存自己的训练状态。Evaluator 负责指标，Experiment 和 ForecastPipeline 编排完整流程，Workbench 按结构化 schema 校验并调度。统计专题用专门的模型类保存参数并计算。Web、本地 MCP 和 CLI 调用同一 Workbench。

源码执行 python -m unittest discover -s tests -v 可运行验算。执行 python tests/check_mcp.py 可检查 MCP 握手、工具调用和多步传值。启用 EXTRA_MODEL_TESTS=1 可加测完整 XGBoost 和因果森林。发行包构建时会用实际可执行文件运行协议和科学库验收。
