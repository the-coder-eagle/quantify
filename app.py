"""
Quantify v4 — Professional Semi-Automated Trading Terminal
core/: data, indicators, strategies, backtest, risk, regime
"""
import sys, os, warnings, re as _re
from datetime import date, datetime, time, timedelta
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from loguru import logger

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import (DataManager, market_snapshot, sma, macd, bollinger_bands,
                   ALL_STRATEGIES, analyze_stock, BacktestEngine, drawdown_series, walk_forward,
                   regime_risk_multiplier, load_latest_weights, load_latest_params,
                   AIAgent)
from ai import AIClient
from core.data import daily_history_caption, normalize_stock_code
from core.tracking import read_tracking, update_tracking, valid_record, verify_pending

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(page_title="Quantify Pro", page_icon="", layout="wide")
st.markdown("""<style>
.card{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:14px 18px;margin:6px 0;}
.card-buy{border-left:4px solid #ef4444}.card-sell{border-left:4px solid #22c55e}.card-hold{border-left:4px solid #9ca3af}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-size:12px;font-weight:600}
.badge-buy{background:#fef2f2;color:#dc2626}.badge-sell{background:#f0fdf4;color:#16a34a}.badge-hold{background:#f3f4f6;color:#6b7280}
</style>""", unsafe_allow_html=True)

from config import app_capital, app_risk_pct, app_max_price, app_min_price, app_scan_default

# Runtime config — loaded from config/settings.yaml
CAPITAL = app_capital()
RISK_PCT = app_risk_pct()
DEFAULT_MAX_PRICE = app_max_price()
DEFAULT_MIN_PRICE = app_min_price()
DEFAULT_SCAN = app_scan_default()

MARKET_NAMES = {
    "茅台":"600519","贵州茅台":"600519","五粮液":"000858","宁德":"300750","宁德时代":"300750",
    "比亚迪":"002594","平安":"601318","中国平安":"601318","招商银行":"600036","招行":"600036",
    "美的":"000333","美的集团":"000333","格力":"000651","格力电器":"000651","伊利":"600887",
    "中国银行":"601988","中行":"601988","宝钢":"600019","宝钢股份":"600019",
}

# ============================================================
# Optimizer state (loaded at startup from latest results)
# ============================================================
_session_proposals = st.session_state.get("ai_proposals", {})
_opt_params = _session_proposals.get("params") or load_latest_params() or {}
_opt_weights = _session_proposals.get("weights") or load_latest_weights() or {}
_opt_date = "未优化"
# Find latest optimization date
import glob as _glob
_opt_dirs = sorted(_glob.glob("results/optimizer/20*"), reverse=True)
if _opt_dirs:
    _opt_date = os.path.basename(_opt_dirs[0])

# ============================================================
# Helpers
# ============================================================
def apply_ai_proposals():
    st.session_state["ai_proposals"] = {
        "params": load_latest_params(include_ai_proposals=True),
        "weights": load_latest_weights(include_ai_proposals=True),
    }


def clear_ai_proposals():
    st.session_state.pop("ai_proposals", None)


def is_trading_now():
    now = datetime.now()
    return now.weekday() < 5 and time(9,30) <= now.time() <= time(15,0)

@st.cache_data(ttl=120 if is_trading_now() else 600)
def load_market(limit, min_price, max_price):
    return market_snapshot(limit, min_price, max_price)

@st.cache_data(ttl=120 if is_trading_now() else 600)
def load_history(code, days=250):
    dm = DataManager()
    end = date.today().strftime("%Y-%m-%d")
    start = (date.today() - timedelta(days=days)).strftime("%Y-%m-%d")
    return dm.get(code, start, end)

def analyze(code):
    """Full analysis: strategies + regime + position sizing.

    Uses optimizer results (strategy_overrides + weights) when available.
    """
    df = load_history(code)
    if isinstance(df, dict):
        df = df.get(code.zfill(6), pd.DataFrame())

    # Build strategy_overrides from optimizer results
    overrides = None
    weights = None
    if _opt_params:
        overrides = {}
        for sname, best in _opt_params.items():
            if "params" in best:
                overrides[sname] = best["params"]
    if _opt_weights:
        weights = _opt_weights

    info = analyze_stock(df, CAPITAL, RISK_PCT,
                         strategy_overrides=overrides,
                         strategy_weights=weights,
                         code=code)
    if info is None:
        return None
    info["code"] = code
    info["df"] = df
    return info

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.title("Quantify Pro")
    st.caption("半自动量化交易决策系统")
    in_trade = is_trading_now()
    st.caption(f"{'🟢 交易中' if in_trade else '⚫ 已收盘'} | {date.today()}")

    with st.expander("设置", expanded=False):
        scan_n = st.slider("扫描数量", 100, 5000, DEFAULT_SCAN, 100)
        min_p = st.slider("最低股价", 1.0, 50.0, DEFAULT_MIN_PRICE, 0.5)
        max_p = st.slider("最高股价", 5.0, 200.0, DEFAULT_MAX_PRICE, 1.0,
                         help=f"过滤高价股。{CAPITAL:.0f}元资金最多买{CAPITAL/100:.0f}元/股（1手=100股）")
        ai_key = st.text_input("DeepSeek Key", type="password", placeholder="sk-...")
        st.button("在本次会话应用当前 AI 提案", on_click=apply_ai_proposals)
        if _session_proposals:
            st.button("恢复自动优化参数与权重", on_click=clear_ai_proposals)

    if st.button("刷新数据", width="stretch"):
        st.cache_data.clear(); st.rerun()

    st.divider()
    st.caption(f"上次优化: {_opt_date}")
    st.caption(f"优化策略: {'✓' if _opt_params else '默认参数'}")
    st.caption("数据: 新浪财经 | core/模块化架构")

ai_client = None
if ai_key.strip():
    try:
        ai_client = AIClient(api_key=ai_key.strip())
    except Exception as e:
        logger.warning(f"AIClient 初始化失败: {e}")

# ============================================================
# LOAD
# ============================================================
with st.spinner("加载全市场数据..."):
    market = load_market(scan_n, min_p, max_p)

# Surface data-source degradation: when Eastmoney's push2 clist endpoint is
# unreachable (proxy/VPN routing the 101.226.x segment badly, or IP banned),
# market_snapshot falls back to Sina, which lacks PE/PB / turnover_rate /
# market-cap fields. Tell the user instead of silently showing empty columns.
if not market.empty and "pe_ttm" not in market.columns:
    st.caption("⚠️ 主数据源 Eastmoney 行情接口不可达，已降级到新浪；PE/PB、换手率、市值字段暂缺。"
               "如长期不可用，请检查代理/VPN 是否拦截了 push2.eastmoney.com。")

# ============================================================
# TABS
# ============================================================
t1, t2, t3, t4, t5, t6 = st.tabs([
    "全市场扫描", "个股分析", "AI决策助手", "策略验证", "交易信号", "追踪记录"
])

# ============================================================
# TAB 1
# ============================================================
with t1:
    if market.empty:
        st.warning("数据加载失败，点击侧栏「刷新数据」")
    else:
        if "pct_chg" in market.columns:
            up = (market["pct_chg"] > 0).sum(); dn = (market["pct_chg"] < 0).sum()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("上涨", f"{up}只"); c2.metric("下跌", f"{dn}只")
            c3.metric("平均涨跌", f"{market['pct_chg'].mean():+.2f}%")
            c4.metric("样本", f"{len(market)}只")

        kw = st.text_input("搜索", placeholder="代码/名称").strip()
        flt = st.selectbox("筛选", ["全部","涨幅>5%","涨幅>2%","跌幅>2%","跌幅>5%"])

        disp = market.copy()
        if kw:
            m = disp["code"].astype(str).str.contains(kw, case=False, regex=False, na=False)
            if "name" in disp.columns:
                m |= disp["name"].str.contains(kw, case=False, regex=False, na=False)
            disp = disp[m]
        thresholds = {"涨幅>5%": 5, "涨幅>2%": 2, "跌幅>5%": -5, "跌幅>2%": -2}
        if "pct_chg" in disp.columns and flt in thresholds:
            threshold = thresholds[flt]
            disp = disp[disp["pct_chg"] > threshold] if threshold > 0 else disp[disp["pct_chg"] < threshold]

        cols_show = []
        for cn, en in [("代码","code"),("名称","name"),("最新价","price"),("涨跌%","pct_chg"),
                        ("涨跌额","change"),("今开","open"),("最高","high"),("最低","low"),
                        ("昨收","prev_close"),("成交额(亿)","turnover")]:
            if en in disp.columns: cols_show.append((cn, en))

        tbl = disp[[en for _, en in cols_show]].copy()
        tbl.columns = [cn for cn, _ in cols_show]
        if "成交额(亿)" in tbl.columns: tbl["成交额(亿)"] = (tbl["成交额(亿)"] / 1e8).round(2)
        if "涨跌%" in tbl.columns: tbl["涨跌%"] = tbl["涨跌%"].round(2)

        def color_pct(v):
            try: fv = float(v); return "color:#ef4444;font-weight:600" if fv > 0 else ("color:#22c55e" if fv < 0 else "")
            except (ValueError, TypeError): return ""

        styled = tbl.style.map(color_pct, subset=["涨跌%"] if "涨跌%" in tbl.columns else [])
        fmt = {cn: st.column_config.NumberColumn(format=f) for cn, f in
               [("最新价","%.2f"),("涨跌%","%+.2f"),("涨跌额","%+.2f"),
                ("今开","%.2f"),("最高","%.2f"),("最低","%.2f"),("昨收","%.2f"),("成交额(亿)","%.2f")] if cn in tbl.columns}
        st.dataframe(styled, width="stretch", height=700, column_config=fmt)

# ============================================================
# TAB 2: Individual Stock Analysis
# ============================================================
with t2:
    code = st.text_input("股票代码", "600519").strip()
    if st.button("分析", type="primary") or st.session_state.get("t2c") == code:
        st.session_state["t2c"] = code
        try:
            info = analyze(normalize_stock_code(code))
        except ValueError as exc:
            st.error(str(exc))
            info = None
        else:
            if info is None:
                st.warning("数据不足（需60个交易日）")
        if info is not None:
            df = info["df"]; c = df["Close"]; price = info["price"]
            reg = info["regime"]

            # Header
            st.header(info["code"])
            st.caption(daily_history_caption(df))
            if df.attrs.get("stale_cache"):
                st.warning("在线日线暂不可用，当前分析使用本地历史缓存。")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("最后收盘价", f"{price:.2f}")
            m2.metric("RSI(14)", f"{info['rsi']}")
            m3.metric("市场状态", reg["regime"].replace("_"," "))
            m4.metric("波动率(年)", f"{reg.get('vol_20',0)*100:.1f}%")
            m5.metric("趋势强度", f"{reg.get('trend_strength',0)*100:.1f}%")
            st.divider()

            left, right = st.columns([0.9, 1.5])
            with left:
                st.subheader("因子评分")
                if info.get("factor_score") is not None:
                    fs = info["factor_score"]
                    pct = info.get("percentile")
                    st.metric("综合因子得分", f"{fs:.4f}")
                    if pct is not None:
                        st.caption(f"{info['rank_date']} · 样本分位 {pct:.0%}（分数越高分位越高）")
                else:
                    # Fallback: old strategy voting
                    st.subheader("策略投票")
                    for name, _2 in ALL_STRATEGIES:
                        s = info["details"].get(name, 0)
                        icon = {1:"🟢", -1:"🔴", 0:"⚪"}.get(s, "⚪")
                        label = {1:"买入", -1:"卖出", 0:"观望"}.get(s, "?")
                        st.write(f"{icon} {name}: {label}")

                badge = "badge-buy" if info["signal"] == "BUY" else ("badge-sell" if info["signal"] == "SELL" else "badge-hold")
                st.markdown(f"**综合: <span class='badge {badge}'>{info['signal']}</span> (同向票权重 {info['confidence']:.0%})**",
                            unsafe_allow_html=True)

                # Regime-aware risk adjustment
                adj_risk = RISK_PCT * regime_risk_multiplier(reg)
                if info["signal"] == "BUY" and info["shares"] > 0:
                    st.info(f"建议买入 {info['shares']} 股 | 止损 {info['stop']} | "
                            f"风险调整: {RISK_PCT*100:.0f}%→{adj_risk*100:.1f}% (状态: {reg['regime']})")

                # Regime info
                st.divider()
                st.caption(f"价格在 MA20 {reg.get('price_vs_ma20','?')} | "
                          f"波动变化: {reg.get('vol_change',1):.1f}x")

            with right:
                fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                                     row_heights=[0.55, 0.2, 0.25])
                fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"],
                                              close=df["Close"], name="K线",
                                              increasing_line_color="#ef4444", decreasing_line_color="#22c55e"),
                              row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=sma(c, 20), line=dict(color="#3b82f6", width=1.5), name="MA20"), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=sma(c, 50), line=dict(color="#f59e0b", width=1.5), name="MA50"), row=1, col=1)
                bb = bollinger_bands(c, 20, 2)
                fig.add_trace(go.Scatter(x=df.index, y=bb["upper"], line=dict(color="#9ca3af", width=0.8, dash="dot"),
                                          showlegend=False), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=bb["lower"], fill="tonexty",
                                          fillcolor="rgba(156,163,175,0.08)",
                                          line=dict(color="#9ca3af", width=0.8, dash="dot"), showlegend=False), row=1, col=1)
                vc = ["#ef4444" if df["Close"].iloc[i] >= df["Open"].iloc[i] else "#22c55e" for i in range(len(df))]
                fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vc, showlegend=False), row=2, col=1)
                m = macd(c)
                fig.add_trace(go.Scatter(x=df.index, y=m["macd"], line=dict(color="#3b82f6", width=1), name="MACD"), row=3, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=m["signal"], line=dict(color="#f59e0b", width=1), name="Signal"), row=3, col=1)
                mcs = ["#ef4444" if v >= 0 else "#22c55e" for v in m["histogram"]]
                fig.add_trace(go.Bar(x=df.index, y=m["histogram"], marker_color=mcs, showlegend=False), row=3, col=1)
                fig.update_layout(height=550, xaxis_rangeslider_visible=False,
                                   legend=dict(orientation="h", yanchor="bottom", y=1.01),
                                   margin=dict(l=0, r=0, t=20, b=0), plot_bgcolor="white", paper_bgcolor="white")
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ============================================================
# TAB 3: AI Decision Assistant
# ============================================================
with t3:
    st.header("AI 决策助手")
    if "chat" not in st.session_state: st.session_state.chat = []

    # Build market context
    ctx = ""
    up = dn = 0
    top5 = ""
    if not market.empty and "pct_chg" in market.columns:
        up = int((market["pct_chg"] > 0).sum()); dn = int((market["pct_chg"] < 0).sum())
        top5 = ", ".join(f"{r['code']}{r.get('name','')}({r.get('pct_chg',0):+.1f}%)"
                         for _, r in market.head(5).iterrows())
        ctx = f"行情样本{len(market)}只 | 上涨{up}下跌{dn} | 成交额前5: {top5}"

    with st.expander("AI 可见数据", expanded=False):
        st.code(ctx or "等待行情数据...", language="")

    msg = st.chat_input("例如: 分析茅台、推荐低价股、解释RSI、我的仓位合理吗...")
    if msg:
        st.session_state.chat.append({"role": "user", "content": msg})
        codes_found = _re.findall(r'(?<![0-9])([0-9]{6})(?![0-9])', msg)
        codes_found.extend(cd for name, cd in MARKET_NAMES.items() if name in msg)
        codes_found = list(dict.fromkeys(codes_found))
        if ai_client:
            if "agent" not in st.session_state:
                st.session_state.agent = AIAgent(ai_client)
            agent = st.session_state.agent
            agent.ai = ai_client

            extra = ""
            for cd in codes_found[:3]:
                info = analyze(normalize_stock_code(cd))
                if info:
                    extra += f"\n{cd}: ¥{info['price']} RSI{info['rsi']} {info['signal']}(买{info['buys']}卖{info['sells']}) 状态:{info['regime']['regime']}"
                    extra += f" | {daily_history_caption(info['df'])}"
                    if info.get("factor_score") is not None:
                        extra += f" | 因子得分 {info['factor_score']}（{info['rank_date']}）"

            market_ctx = f"资金{CAPITAL:.0f}元 | {ctx or '行情暂不可用'}"

            with st.spinner("AI 分析中（可使用回测/参数调整工具）..."):
                resp = agent.chat(msg, market_context=market_ctx, stock_info=extra)
        else:
            if codes_found:
                info = analyze(normalize_stock_code(codes_found[0]))
                resp = (f"规则分析 {codes_found[0]} · 收盘价 ¥{info['price']:.2f} · RSI {info['rsi']} · {info['signal']}\n\n"
                        f"{daily_history_caption(info['df'])}" if info else "数据不足")
            else:
                resp = "输入股票代码获取分析，或输入 DeepSeek Key 启用 AI。"
        st.session_state.chat.append({"role": "assistant", "content": resp})

    for m in st.session_state.chat:
        st.chat_message(m["role"]).write(m["content"])

# ============================================================
# TAB 4: Strategy Validation
# ============================================================
with t4:
    st.header("策略验证")
    c1, c2 = st.columns([1, 1])
    with c1: bt_code = st.text_input("代码", "600519", key="btc").strip()
    with c2: bt_method = st.selectbox("验证方式", ["标准回测", "Walk-Forward验证"])

    if st.button("运行验证", type="primary"):
        try:
            bt_code = normalize_stock_code(bt_code)
            df = load_history(bt_code, 1000 if bt_method == "Walk-Forward验证" else 500)
        except ValueError as exc:
            st.error(str(exc))
            df = pd.DataFrame()
        else:
            if len(df) < 100:
                st.warning(f"回测至少需要 100 个交易日，当前可用 {len(df)} 个。")
        if len(df) >= 100:
            st.caption(daily_history_caption(df))
            strat = ALL_STRATEGIES[0][1]  # MA Trend as default
            engine = BacktestEngine(strat, long_only=True)
            result = engine.run(df, bt_code)
            s = result.summary()

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sharpe", f"{s['Sharpe']:.3f}")
            c2.metric("最大回撤", s["Max DD"])
            c3.metric("胜率", s["Win Rate"])
            c4.metric("已平仓交易", str(s["Trades"]))
            st.caption("回测用前一交易日信号计算收盘到收盘收益，扣除比例交易成本。")

            if bt_method == "Walk-Forward验证":
                st.info("Walk-Forward: 在训练集上优化参数，在测试集上验证。如果OOS表现远差于IS，策略过拟合。")
                try:
                    wf = walk_forward(strat, df, train_months=12, test_months=3, warmup=True)
                    if wf:
                        wf_ret = (wf["equity"].iloc[-1] - 1) * 100
                        st.metric(f"WF验证 ({wf['n_windows']}窗口)", f"{wf_ret:+.1f}%")
                        st.caption("显示各样本外区间的累计收益。")
                    else:
                        st.warning("日线不足以构造完整的训练和验证窗口。")
                except Exception as e:
                    st.warning(f"Walk-Forward未完成: {e}")

            # Equity curve
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=result.equity.index, y=result.equity.values,
                                      name="策略", line=dict(color="#3b82f6", width=2)))
            fig.add_trace(go.Scatter(x=result.benchmark_equity.index, y=result.benchmark_equity.values,
                                      name="买入持有", line=dict(color="#d1d5db", width=1, dash="dash")))
            fig.add_hline(y=1.0, line_dash="dot")
            fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

            dd = drawdown_series(result.equity) * 100
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=dd.index, y=dd.values, fill="tozeroy",
                                       line=dict(color="#ef4444", width=1.5)))
            fig2.update_layout(height=200, yaxis_title="回撤%", margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

# ============================================================
# TAB 5: Trading Signals
# ============================================================
with t5:
    st.header("交易信号")

    if market.empty:
        st.warning("请先加载市场数据")
    else:
        # Use market data for scan candidates (top N by turnover)
        codes = market["code"].dropna().astype(str).str.zfill(6)
        codes_all = codes[codes.str.fullmatch(r"[0-9]{6}")].drop_duplicates().tolist()
        scan_limit = min(300, len(codes_all))
        scan_count = scan_limit
        if scan_limit > 1:
            scan_count = st.slider("扫描数量", 1, scan_limit, min(50, scan_limit),
                                   help="从当前行情样本中优先扫描成交额较高的股票")
        codes_scan = codes_all[:scan_count]

        c_left, c_right = st.columns([1, 3])
        with c_left:
            do_scan = st.button("扫描信号", type="primary", width="stretch", disabled=not codes_scan)
        with c_right:
            st.caption(f"将从 {scan_count} 只候选股中筛选买卖信号")

        if do_scan:
            results = []
            bar = st.progress(0)
            total = len(codes_scan)
            for i, cd in enumerate(codes_scan):
                info = analyze(cd)
                if info and info["signal"] != "HOLD" and info["confidence"] >= 0.4:
                    results.append({"code": cd, "signal": info["signal"],
                                    "confidence": f"{info['confidence']:.0%}",
                                    "price": info["price"], "rsi": info["rsi"],
                                    "shares": info["shares"], "stop": info["stop"],
                                    "date": info["df"].index[-1].date().isoformat(),
                                    "regime": info["regime"]["regime"],
                                    "buys": info["buys"], "sells": info["sells"]})
                bar.progress((i + 1) / total)
            bar.empty()

            if results:
                buys = [r for r in results if r["signal"] == "BUY"]
                sells = [r for r in results if r["signal"] == "SELL"]
                st.success(f"扫描 {total} 只 → 🔴买入 {len(buys)} | 🟢卖出 {len(sells)}")

                results.sort(key=lambda x: float(x["confidence"].replace("%", "")), reverse=True)
                for a in results:
                    card_cls = "card-buy" if a["signal"] == "BUY" else "card-sell"
                    badge_cls = "badge-buy" if a["signal"] == "BUY" else "badge-sell"
                    emoji = "🔴" if a["signal"] == "BUY" else "🟢"
                    st.markdown(f"""<div class="card {card_cls}">
                    <b>{emoji} {a['code']}</b> <span class="badge {badge_cls}">{a['signal']}</span>
                    同向票权重{a['confidence']} | {a['date']} 收盘 ¥{a['price']:.2f} | RSI{a['rsi']}
                    | 状态:{a['regime']} | 买{a['buys']}票卖{a['sells']}票
                    </div>""", unsafe_allow_html=True)
                    if a["signal"] == "BUY" and a["shares"] > 0:
                        st.success(f"建议 {a['shares']} 股 (约{a['shares']*a['price']:,.0f}元) | 止损 ¥{a['stop']}")
            else:
                st.info("无明确信号。市场可能处于震荡或观望状态。")

# ============================================================
# TAB 6: Tracking
# ============================================================
with t6:
    st.header("决策追踪")
    st.caption("用记录日之后第一个交易日的收盘价验证方向。")

    tracking_available = True
    try:
        preds = read_tracking()
    except (OSError, ValueError):
        st.error("无法读取本地追踪记录。")
        tracking_available = False
        preds = []

    cc1, cc2, cc3 = st.columns(3)
    with cc1: t_code = st.text_input("股票代码", key="tcd").strip()
    with cc2: t_advice = st.selectbox("方向", ["买入", "卖出", "观望"], key="tadv")
    with cc3: t_price = st.number_input("价格", 0.0, 10000.0, 0.0, 0.01, key="tpr")

    t_note = st.text_input("理由", placeholder="为什么做这个决定？").strip()
    if st.button("记录", type="primary", disabled=not tracking_available):
        try:
            code = normalize_stock_code(t_code)
            if t_price <= 0:
                raise ValueError("请输入大于 0 的记录价格。")
            record = {"date": date.today().isoformat(), "code": code,
                      "advice": t_advice, "price": t_price, "note": t_note}
            preds = update_tracking(lambda rows: rows.append(record))
            st.success("已记录")
        except ValueError as exc:
            st.error(str(exc))
        except OSError:
            st.error("追踪记录保存失败。")

    if preds and st.button("验证待跟踪记录"):
        try:
            with st.spinner("查询记录日之后的行情…"):
                preds = update_tracking(verify_pending)
        except (OSError, ValueError):
            st.error("追踪结果更新失败。")

    valid_preds = [p for p in preds if valid_record(p)]
    if len(valid_preds) < len(preds):
        st.warning("部分旧记录缺少代码、日期或有效价格，已略过显示。")
    scored = [p for p in valid_preds if p.get("checked_date") and p.get("result") in {"✅", "❌"}]
    if scored:
        right = sum(p["result"] == "✅" for p in scored)
        c1, c2 = st.columns(2)
        c1.metric("已验证方向", str(len(scored)))
        c2.metric("方向命中率", f"{right / len(scored):.0%}")

    for p in reversed(valid_preds):
        code = p["code"]
        advice = p["advice"]
        price = float(p["price"])
        details = "待验证"
        if p.get("checked_date"):
            details = f"{p['checked_date']} 收盘 ¥{p.get('current')} · {p.get('pct')}% {p.get('result', '')}"
        elif p.get("checked"):
            details = "旧结果待复核"
        st.write(f"{p['date']} · {code} · {advice} @ ¥{price:.2f} · {details}")
        if p.get("note"):
            st.caption(str(p["note"]))

st.divider()
st.caption("Quantify Pro v4 | core/ modular | 半自动决策系统 | 仅供学习")
