"""
PRUEBA CIEGA VIRGEN PRE-HISTÓRICA (2022-11-01 A 2024-11-01 — CERO SOLAPAMIENTO, N = 1 INTENTO)
==============================================================================================
Nuestro dataset anterior empezaba el 2024-11-04 02:00 UTC. Jamás se descargó ni se probó una sola
vela de 2022-2024 (colapso de FTX, mercado bajista/lateral 2023, previas de ETFs 2024).

Este script descarga ese bloque virgen de 2 años (cero solapamiento con 2024-2026) y ejecuta UNA
SOLA VEZ (`N = 1`, prohibido re-optimizar) las mismas estrategias exactas de
`auditoria_independiente_dsr_purged_wf.py` para comprobar si el sistema V3.1 estaba sobreajustado
al régimen 2024-2026 o si existe algún edge real fuera del periodo contaminado.
"""
import sys
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from auditoria_independiente_dsr_purged_wf import (
    DATA_DIR, COINS, EMBARGO_BARS, sha256_file, run_minimal_backtest, compute_dsr
)

START_MS = int(pd.Timestamp("2022-11-01 00:00:00", tz="UTC").timestamp() * 1000)
END_MS = int(pd.Timestamp("2024-11-01 00:00:00", tz="UTC").timestamp() * 1000)


def download_blind_2022_2024(sym: str) -> Path:
    out_csv = DATA_DIR / f"{sym}USDT_1h_ciego_2022_2024.csv"
    if out_csv.exists() and out_csv.stat().st_size > 500_000:
        return out_csv

    cur = START_MS
    rows = []
    while cur < END_MS:
        url = f"https://api.binance.com/api/v3/klines?symbol={sym}USDT&interval=1h&startTime={cur}&endTime={END_MS}&limit=1000"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            batch = json.loads(resp.read().decode())
        if not batch:
            break
        for k in batch:
            vol = float(k[5])
            tb = float(k[9])
            rows.append({
                "timestamp": pd.Timestamp(int(k[0]), unit="ms", tz="UTC").isoformat(),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "vol": vol,
                "delta": tb - (vol - tb),
            })
        last_open = int(batch[-1][0])
        if last_open <= cur or len(batch) < 1000:
            cur = last_open + 3_600_000
            if len(batch) < 1000:
                break
        else:
            cur = last_open + 3_600_000
        time.sleep(0.05)

    df = pd.DataFrame(rows).drop_duplicates("timestamp")
    df.to_csv(out_csv, index=False)
    return out_csv


def main():
    print("=" * 105)
    print(" DESCARGANDO Y VERIFICANDO PERIODO CIEGO VIRGEN: 2022-11-01 -> 2024-11-01 (CERO SOLAPAMIENTO)")
    print("=" * 105)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(download_blind_2022_2024, COINS))

    raw_dfs = {}
    common_idx = None
    for sym, p in zip(COINS, paths):
        df = pd.read_csv(p)
        dt_s = pd.to_datetime(df["timestamp"], utc=True)
        df = df.assign(_dt=dt_s).sort_values("_dt").drop_duplicates("_dt").set_index("_dt")
        raw_dfs[sym] = (p, df)
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)

    import numpy as np
    datasets = {}
    for sym in COINS:
        f_csv, df = raw_dfs[sym]
        df = df.reindex(common_idx).reset_index()
        dt_s = df["_dt"]
        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        v = df["vol"].astype(float)

        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean().bfill()
        df["vol_ratio"] = v / v.rolling(20).mean().replace(0, 1e-8)
        df["delta"] = df["delta"].astype(float)
        df["u96"] = h.shift(1).rolling(96).max()
        df["l96"] = l.shift(1).rolling(96).min()
        df["e50"] = c.ewm(span=50, adjust=False).mean()
        df["e200"] = c.ewm(span=200, adjust=False).mean()

        up_dm = h.diff()
        dn_dm = -l.diff()
        p_dm = np.where((up_dm > dn_dm) & (up_dm > 0), up_dm, 0.0)
        m_dm = np.where((dn_dm > up_dm) & (dn_dm > 0), dn_dm, 0.0)
        atr_s = tr.rolling(14).mean().replace(0, 1e-8)
        p_di = 100.0 * pd.Series(p_dm).rolling(14).mean() / atr_s
        m_di = 100.0 * pd.Series(m_dm).rolling(14).mean() / atr_s
        dx = (100.0 * (p_di - m_di).abs() / (p_di + m_di).replace(0, 1e-8)).fillna(0.0)
        df["adx"] = dx.rolling(14).mean().fillna(0.0)

        df["day_idx"] = ((dt_s - dt_s.iloc[0]).dt.total_seconds() // 86400).astype(int)
        df["hour_utc"] = dt_s.dt.hour
        print(
            f"  {f_csv.name:<34} | Filas: {len(df):5d} | {str(dt_s.iloc[0])[:16]} -> {str(dt_s.iloc[-1])[:16]} | SHA256: {sha256_file(f_csv)}"
        )
        datasets[sym] = df

    total_bars = len(datasets["BTC"])
    modes = [
        "NUCLEO_A_SWEEP_4PARAMS",
        "NUCLEO_B_BREAKOUT_4PARAMS",
        "NUCLEO_C_SWEEP_FILTRO_EMA200_5PARAMS",
        "V3_1_SIN_PIRAMIDAR",
        "V3_1_COMPLEJO",
    ]

    print("\n" + "=" * 105)
    print(" RESULTADO CIEGO VIRGEN 2022-2024 (SIN TOCAR UN SOLO PARÁMETRO — RIESGO $5.00 USDC / 0.64%)")
    print("=" * 105)
    print(f"{'Estrategia':<36} | {'Trades':>6} | {'WR%':>5} | {'PF':>5} | {'Neto $':>9} | {'MaxDD $ (%)':>15} | {'SR Anual':>8} | {'PSR(N=1)':>8} | {'DSR(N=5)':>8}")
    print("-" * 125)

    for m in modes:
        res = run_minimal_backtest(datasets, m, 210, total_bars, risk_usd=5.0)
        dsr_info = compute_dsr(res["daily_rets"], [1, 5], 1.0 / (720.0 ** 0.5))
        d = dsr_info["dsr"]
        dd_str = f"{res['max_dd_usd']:+6.1f}$ ({res['max_dd_pct']:5.1f}%)"
        print(
            f"{m:<36} | {res['trades']:6d} | {res['wr']:5.1f} | {res['pf']:5.2f} | {res['net_usd']:+8.1f}$ | {dd_str:>15} | "
            f"{dsr_info['sr_ann']:8.2f} | {d[1]:8.3f} | {d[5]:8.3f}"
        )

    print("\n" + "=" * 105)
    print(f" DESGLOSE PURGED WALK-FORWARD EN 2022-2024 (6 BLOQUES DE ~4 MESES CON EMBARGO {EMBARGO_BARS}H)")
    print("=" * 105)
    usable = total_bars - 210
    fold_len = usable // 6
    for m in modes:
        fold_pnls = []
        pos_folds = 0
        for f in range(6):
            f_start = 210 + f * fold_len + (EMBARGO_BARS if f > 0 else 0)
            f_end = 210 + (f + 1) * fold_len
            r_f = run_minimal_backtest(datasets, m, f_start, f_end, risk_usd=5.0)
            fold_pnls.append(r_f["net_usd"])
            if r_f["net_usd"] > 0:
                pos_folds += 1
        folds_str = " | ".join(f"F{idx+1}:{val:+6.1f}$" for idx, val in enumerate(fold_pnls))
        print(f"  {m:<36} -> Positivos: {pos_folds}/6 | Total: {sum(fold_pnls):+7.1f}$ | [{folds_str}]")


if __name__ == "__main__":
    main()

