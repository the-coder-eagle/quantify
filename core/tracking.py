"""保存本地决策，并按记录日后的第一根日线复盘方向。"""

import json
from datetime import date, timedelta
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .data import DataManager, normalize_stock_code

TRACK_FILE = Path(__file__).resolve().parents[1] / "data_cache" / "tracking.json"
_write_lock = Lock()


def read_tracking():
    try:
        records = json.loads(TRACK_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(records, list):
        raise ValueError("追踪文件内容应为列表")
    return records


def update_tracking(update):
    with _write_lock:
        records = read_tracking()
        update(records)
        TRACK_FILE.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=TRACK_FILE.parent, delete=False
            ) as handle:
                temporary_path = Path(handle.name)
                json.dump(records, handle, ensure_ascii=False, indent=2)
            temporary_path.replace(TRACK_FILE)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return records


def valid_record(record):
    try:
        date.fromisoformat(record["date"])
        normalize_stock_code(record["code"])
        price = float(record["price"])
        return record["advice"] in {"买入", "卖出", "观望"} and isfinite(price) and price > 0
    except (AttributeError, ValueError, KeyError, TypeError):
        return False


def verify_pending(records):
    today = date.today()
    dm = DataManager()
    for record in records:
        if not valid_record(record) or record.get("checked_date"):
            continue
        first = date.fromisoformat(record["date"]) + timedelta(days=1)
        if first > today:
            continue
        history = dm.get(record["code"], first.isoformat(), today.isoformat())
        if history.empty:
            continue
        price = float(history["Close"].iloc[0])
        if price <= 0:
            continue
        change = (price / float(record["price"]) - 1) * 100
        record.update(
            current=round(price, 2), pct=round(change, 2), checked=True,
            checked_date=history.index[0].date().isoformat(),
        )
        if record["advice"] == "买入":
            record["result"] = "✅" if change > 0 else "❌"
        elif record["advice"] == "卖出":
            record["result"] = "✅" if change < 0 else "❌"
