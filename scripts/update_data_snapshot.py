"""Incrementally update local rolling market data snapshots (`data/*.pkl`) for all 13 coins.

Designed for daily GitHub Actions archival into GitHub Release (`data-latest`),
keeping historical klines fresh without bloating the Git repository.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.live_feed import fetch_recent_klines

CFG_PATH = ROOT / "config" / "default.yaml"
DATA_DIR = ROOT / "data"


def _merge_save(path: Path, df_new: pd.DataFrame) -> int:
    if df_new is None or df_new.empty:
        return 0
    if path.exists():
        df_old = pd.read_pickle(path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df = df.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").reset_index(drop=True)
    df.to_pickle(path)
    return len(df)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    symbols = cfg["symbols"]["primary"] + cfg["symbols"]["cross_asset"]
    primaries = set(cfg["symbols"]["primary"])

    for sym in symbols:
        tfs = ("1h", "4h", "1d") if sym in primaries else ("15m", "1h", "4h", "1d")
        counts = []
        for tf in tfs:
            try:
                df_new = fetch_recent_klines(sym, interval=tf, limit=1000)
                total = _merge_save(DATA_DIR / f"{sym}_{tf}.pkl", df_new)
                counts.append(f"{tf}={total}")
            except Exception as exc:
                counts.append(f"{tf}=ERR({exc})")
        print(f"  [{sym:9s}] " + ", ".join(counts))


if __name__ == "__main__":
    main()
