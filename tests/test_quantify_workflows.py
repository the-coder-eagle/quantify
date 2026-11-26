"""针对演示流程中已确认问题的回归测试。"""

from datetime import date, timedelta

import pandas as pd
import pytest

from core import data, tracking
from core.ai_agent import AIAgent, MAX_TOOL_CALLS_PER_TURN, ToolRegistry
from core.analyzer import analyze_stock
from core.backtest import BacktestEngine, walk_forward
from core.cross_section import ic_weighted_score
from core.indicators import rsi
from core.optimizer import load_latest_params


def test_tickflow_fallback_handles_empty_and_bad_akshare_data(monkeypatch, tmp_path):
    monkeypatch.setattr(data.ak, "stock_zh_a_daily", lambda **kw: pd.DataFrame())
    monkeypatch.setattr(data.ak, "stock_zh_a_hist", lambda **kw: pd.DataFrame({"日期": ["2026-07-20"]}))
    requests = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            stamp = pd.Timestamp("2026-07-20", tz="Asia/Shanghai").value // 10**6
            return {"timestamp": [stamp], "open": [10], "high": [11], "low": [9],
                    "close": [10], "volume": [20]}

    def tickflow(url, *, params, timeout):
        requests.append(params)
        return Response()

    monkeypatch.setattr(data.requests, "get", tickflow)
    manager = data.DataManager(tmp_path)
    result = manager.get("832662.BJ", "2026-07-20", "2026-07-20")
    cached = manager.get("920662", "2026-07-20", "2026-07-20")
    assert len(requests) == 1 and requests[0]["symbol"] == "920662.BJ"
    assert result.index[0] == pd.Timestamp("2026-07-20")
    assert result["Volume"].iloc[0] == 2000
    assert cached.attrs["source"] == "tickflow"
    assert cached.attrs["cached"] is True
    assert data.normalize_stock_code("873167") == "920367"


def test_eastmoney_stock_schema_and_cache_isolation(monkeypatch, tmp_path, sample_ohlcv):
    legacy = sample_ohlcv.iloc[:4]
    old_file = tmp_path / "600000.parquet"
    legacy.to_parquet(old_file)
    monkeypatch.setattr(data.ak, "stock_zh_a_daily", lambda **kw: None)
    monkeypatch.setattr(data.ak, "stock_zh_a_hist", lambda **kw: pd.DataFrame({
        "日期": ["2025-01-06"], "开盘": [10], "最高": [11], "最低": [9],
        "收盘": [9.5], "成交量": [50], "成交额": [50000],
    }))
    manager = data.DataManager(tmp_path)
    result = manager.get("600000", "2025-01-01", "2025-01-06", refresh=True)
    assert len(result) == 1 and result["Volume"].iloc[0] == 5000
    assert result.attrs["source"] == "eastmoney"
    pd.testing.assert_frame_equal(pd.read_parquet(old_file), legacy, check_freq=False)
    monkeypatch.setattr(data, "_fetch_stock_history", lambda *args: pd.DataFrame())
    fallback = manager.get("600000", "2025-01-01", "2025-01-06", refresh=True)
    assert len(fallback) == 4
    assert fallback.attrs["stale_cache"] is True


def test_sell_votes_use_selling_weight(sample_ohlcv, monkeypatch):
    class Sell:
        def generate_signals(self, df):
            return pd.Series(-1, index=df.index)

    monkeypatch.setattr("core.analyzer.ALL_STRATEGY_CLASSES", [("卖出", Sell)])
    result = analyze_stock(sample_ohlcv)
    assert result["signal"] == "SELL" and result["confidence"] == 1


def test_walk_forward_uses_warmup_and_compounds_exact_windows():
    class Warmup:
        def __init__(self, days):
            self.days = days

        def generate_signals(self, df):
            signal = pd.Series(1, index=df.index)
            signal.iloc[:self.days] = 0
            return signal

    history = pd.DataFrame({"Close": [1.01**i for i in range(63)]})
    result = walk_forward(Warmup, history, {"days": [20]}, train_months=1, test_months=1, warmup=True)
    assert result["n_windows"] == 2
    assert result["equity"].iloc[-1] == pytest.approx((1.01 - 0.0013)**2 * 1.01**40)


def test_closed_trade_ignores_price_move_after_exit_and_deducts_cost():
    class Fixed:
        def generate_signals(self, df):
            return pd.Series([1, 0, 0], index=df.index)

    result = BacktestEngine(Fixed()).run(pd.DataFrame({"Close": [10, 12, 6]}))
    assert result.benchmark_equity.iloc[-1] == pytest.approx(0.6)
    assert result.closed_trades["return"].iloc[0] == pytest.approx((1.2 - 0.0013) * (1 - 0.0023) - 1)
    assert result.summary()["Win Rate"] == "100.0%"


def test_signed_ic_and_flat_rsi():
    assert ic_weighted_score({"a": 1}, {"a": -0.05}) == -1
    assert rsi(pd.Series([10.0] * 20)).iloc[-1] == 50


def test_tracking_uses_first_close_and_rechecks_old_record(monkeypatch):
    day = date.today() - timedelta(days=4)
    first_trade = day + timedelta(days=2)

    class History:
        def get(self, code, start, end):
            assert start == (day + timedelta(days=1)).isoformat()
            return pd.DataFrame({"Close": [11, 9]}, index=pd.to_datetime([first_trade, date.today()]))

    monkeypatch.setattr(tracking, "DataManager", History)
    record = {"date": day.isoformat(), "code": "600519", "price": 10,
              "advice": "买入", "checked": True, "result": "❌"}
    today = {**record, "date": date.today().isoformat()}
    tracking.verify_pending([record, today])
    assert record["checked_date"] == first_trade.isoformat()
    assert record["result"] == "✅" and record["pct"] == 10
    assert "checked_date" not in today


def test_agent_proposals_are_loaded_and_merged_with_user_opt_in(tmp_path):
    registry = ToolRegistry()
    assert registry._adjust_strategy_params("趋势-均线", {"fast": 15}, override_dir=tmp_path)["status"] == "saved"
    assert registry._adjust_strategy_params("趋势-均线", {"slow": 45}, override_dir=tmp_path)["status"] == "saved"
    assert load_latest_params(tmp_path) is None
    assert load_latest_params(tmp_path, include_ai_proposals=True)["趋势-均线"]["params"] == {"fast": 15, "slow": 45}
    assert "error" in registry._adjust_strategy_params("趋势-均线", {"fast": 50}, override_dir=tmp_path)


def test_agent_validates_tool_calls_and_carries_the_question(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    prompt = "查看样本"
    block = '<function_call>{"name":"fake","arguments":{}}</function_call>'

    class Model:
        def chat(self, system, user):
            if user == prompt:
                return block * (MAX_TOOL_CALLS_PER_TURN + 1)
            assert prompt in user
            return "结论"

    agent = AIAgent(Model())
    calls = []
    agent.tools._register("fake", lambda: calls.append("fake") or {"ok": True}, "read")
    out = agent.chat(prompt)
    assert len(calls) == MAX_TOOL_CALLS_PER_TURN and "结论" in out
    assert "error" in agent.execute_tool("add_to_watchlist", {"code": "600519", "override_dir": str(tmp_path)})


def test_news_respects_akshare_named_fields(monkeypatch):
    from news import fetch

    monkeypatch.setattr(data.ak, "stock_news_em", lambda **kw: pd.DataFrame([{
        "关键词": "600519", "新闻标题": "业绩快报", "发布时间": "2026-07-20 16:00",
        "文章来源": "示例", "新闻链接": "https://example.com",
    }]))
    assert fetch("600519") == [{"title": "业绩快报", "time": "2026-07-20 16:00",
                                "source": "示例", "url": "https://example.com"}]
