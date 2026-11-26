# Quantify — A股量化分析与模拟回测

基于 Python、Streamlit 和 AkShare 的学习项目，提供行情筛选、技术因子分析、策略回测、参数优化和 AI 辅助分析。**不应将分析信号视为投资建议或直接用于实盘。**

## 启动

要求 Python 3.10 或更高版本。以下命令在仓库根目录执行：

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell 改用：
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements-lock.txt
python -m streamlit run app.py --server.port 57921
```

浏览器访问 http://localhost:57921 。Windows 用户可双击 `start.bat`。首次启动时脚本会创建本地 Python 环境并安装锁定依赖，面板运行后再次双击会打开现有实例。

## 测试

```bash
python -m pytest tests/ -q
```

默认测试使用合成数据与替身，并跳过 7 项在线行情检查，不验证真实 AI 服务。在线行情检查需显式开启，可能受网络、限流和缓存影响：

```bash
python -m pytest tests/ -q --run-live -m live
```

这些在线检查允许 API 返回空结果，测试通过不代表行情源可用或数据新鲜。

## 当前项目结构

- `app.py`：Streamlit 分析界面。
- `core/data.py`：行情获取与缓存。
- `core/factors.py`、`core/cross_section.py`、`core/analyzer.py`：因子与选股分析。
- `core/strategies.py`、`core/backtest.py`：传统策略与向量化回测。
- `core/optimizer.py`：参数搜索、策略权重与优化结果读取。
- `core/risk.py`、`core/regime.py`：风险辅助计算与市场状态。
- `core/ai_agent.py`、`ai.py`：AI 客户端与受限工具调用。
- `config/settings.yaml`：应用配置。
- `scheduler.py`、`daily_report.py`、`quick_scan.py`：调度、报告与扫描入口。
- `tests/`：自动化测试。

## AI 工具的边界

每次对话最多执行 5 个工具调用；写入工具另有频率限制。模型不能指定输出目录。保存的参数提案必须符合已定义的数值范围，窗口长度必须为整数；权重必须覆盖全部五种已知策略、总和为 1，且每项不低于 5%。

AI 参数和权重提案保存在 `results/optimizer/ai_overrides.json`。工具保存时返回 `active: false`。在侧栏设置里点「在本次会话应用当前 AI 提案」后，个股分析和信号扫描才会使用当前提案。随后保存的提案需要再次点击应用。审计记录位于 `results/audit/`。

## 回测限制

目前回测是简化的向量化模型：

- 策略信号滞后一根 K 线，使用收盘收益率计算。
- 计入比例佣金、滑点与卖出印花税；不模拟逐笔撮合、资金余额、100 股整手、最低佣金或完整 T+1 约束。
- 默认使用日线计算的收益率。调用引擎时也可传入 `price_limit` 截断单根收益。实际涨跌停和成交约束需要更完整的交易模型。
- 面板的胜率来自已平仓交易，并扣除开平仓比例成本。引擎另外提供按持仓区间汇总的毛收益。
- Walk-forward 的各测试窗口独立从空仓开始，净收益连续复利拼接。面板用训练期行情预热指标。

因此收益、回撤与交易统计仅用于研究比较，不应视为可兑现的实盘表现。

## 行情故障排查

行情依赖第三方服务，可能遇到限流、网络错误或数据延迟。先查看日志和缓存日期，稍后重试；不要把缺失行情解释为没有风险或没有交易机会。在线服务及 AI 配置请参照代码与 `config/`，不要将密钥提交到仓库。

个股日线依次尝试原有行情源和 TickFlow。在线请求均失败时，页面可以读取本地历史缓存，并显示数据来源及最后交易日。北交所旧代码按交易所公布的对照表转换。
