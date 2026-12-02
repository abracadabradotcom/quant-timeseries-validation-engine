"""
AUDITORÍA DEFINITIVA CON LIBRO CONTABLE DE ENSAYOS (N_TOTAL = 14 ENSAYOS EN 6 AÑOS: 2020-2026)
==============================================================================================
Transparencia absoluta anti-sobreajuste:
- Se contabilizan los 10 modelos previos (M01..M10) + 4 hipótesis estructurales clásicas (M11..M14)
  = N_TOTAL ESTRICTO DE 14 ENSAYOS.
- Se evalúa en 6 AÑOS CONTINUOS (2020-11-01 a 2026-11-04 = 2,194 días, 13,148 velas 4H por moneda).
- Cero interés compuesto: riesgo fijo por moneda ($3.00 USDC = 0.38% de $780 cuando opera las 6 mangas,
  o $5.00 USDC = 0.64% cuando limita a 3 mangas).
- Mark-to-Market diario real (incluye PnL flotante diario, 0.13% RT comisión+slippage y penalización de funding).
- Exigimos:
  1. Rentable en Era 1 (2020-2022), Era 2 (2022-2024) Y Era 3 (2024-2026).
  2. DSR(N=14) >= 0.95 bajo la desviación estándar NULA TEÓRICA ESTRICTA 1/sqrt(T-1) de Bailey & López de Prado.
  3. <= 3 parámetros totales y paridad 1:1 con órdenes Stop Market nativas en Hyperliquid L1 y QuantConnect.
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from validacion_cientifica_6_anos_dsr import (
    COINS, CAPITAL_BASE, FEE_SLIP_SIDE, EMBARGO_4H_BARS,
    load_6y_4h_data, compute_dsr, MODELS as BASE_10_MODELS
)

EXTRA_6_MODELS = [
    # M11 (2 params): Mismo Keltner(90, 2.5) pero diversificado en las 6 monedas ($3.00 riesgo/moneda = 0.38%)
    {"name": "M11_KELTNER_90_2.5_6SLEEVES",  "type": "keltner",  "n_ema": 90,  "k_atr": 2.5, "max_pos": 6, "risk_usd": 3.0, "btc_short_gate": False, "long_only": False},
    # M12 (2 params): Keltner(108, 2.3) diversificado en las 6 monedas ($3.00 riesgo/moneda)
    {"name": "M12_KELTNER_108_2.3_6SLEEVES", "type": "keltner",  "n_ema": 108, "k_atr": 2.3, "max_pos": 6, "risk_usd": 3.0, "btc_short_gate": False, "long_only": False},
    # M13 (2 params): Donchian(90, 45) diversificado en las 6 monedas ($3.00 riesgo/moneda)
    {"name": "M13_DONCHIAN_90_45_6SLEEVES",  "type": "donchian", "n_in": 90,   "n_out": 45,  "max_pos": 6, "risk_usd": 3.0, "btc_short_gate": False, "long_only": False},
    # M14 (3 params): Keltner(90, 2.5) 6 monedas + Shorts solo si BTC < EMA(200) 4H
    {"name": "M14_KELTNER_90_2.5_BTCGATE",   "type": "keltner",  "n_ema": 90,  "k_atr": 2.5, "max_pos": 6, "risk_usd": 3.0, "btc_short_gate": True,  "long_only": False},
    # M15 (2 params — Zarattini et al. 2024 SSRN #4796351): Donchian(90, 45) LONG-ONLY (en bajistas queda 100% en liquidez USDC)
    {"name": "M15_DONCHIAN_90_45_LONG_ONLY", "type": "donchian", "n_in": 90,   "n_out": 45,  "max_pos": 6, "risk_usd": 4.0, "btc_short_gate": False, "long_only": True},
    # M16 (2 params — Zarattini et al. 2024): Keltner(90, 2.5) LONG-ONLY (en bajistas queda 100% en liquidez USDC)
    {"name": "M16_KELTNER_90_2.5_LONG_ONLY", "type": "keltner",  "n_ema": 90,  "k_atr": 2.5, "max_pos": 6, "risk_usd": 4.0, "btc_short_gate": False, "long_only": True},
]


def simulate_extended(data_4h: dict, cfg: dict, start_idx: int, end_idx: int, fee_side: float = FEE_SLIP_SIDE):
    max_pos = cfg.get("max_pos", 3)
    risk_usd = cfg.get("risk_usd", 5.0)
    btc_gate = cfg.get("btc_short_gate", False)

    n_days = int(data_4h["BTC"]["day_idx"].iloc[end_idx - 1] - data_4h["BTC"]["day_idx"].iloc[start_idx]) + 1
    base_day = int(data_4h["BTC"]["day_idx"].iloc[start_idx])

    btc_c = data_4h["BTC"]["close"].astype(float)
    btc_ema200 = btc_c.ewm(span=200, adjust=False).mean().to_numpy()
    btc_close_arr = btc_c.to_numpy()

    arrs = {}
    for sym, df in data_4h.items():
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)
        a20 = df["atr20"].astype(float)
        d_item = {
            "open": df["open"].to_numpy(),
            "high": h.to_numpy(),
            "low": l.to_numpy(),
            "close": c.to_numpy(),
            "atr": a20.to_numpy(),
            "day_idx": df["day_idx"].to_numpy(),
        }
        if cfg["type"] == "donchian":
            d_item["u_in"] = h.shift(1).rolling(cfg["n_in"]).max().to_numpy()
            d_item["l_in"] = l.shift(1).rolling(cfg["n_in"]).min().to_numpy()
            d_item["u_out"] = h.shift(1).rolling(cfg["n_out"]).max().to_numpy()
            d_item["l_out"] = l.shift(1).rolling(cfg["n_out"]).min().to_numpy()
        elif cfg["type"] == "keltner":
            ema = c.ewm(span=cfg["n_ema"], adjust=False).mean()
            d_item["ema"] = ema.to_numpy()
            d_item["u_in"] = (ema.shift(1) + cfg["k_atr"] * a20.shift(1)).to_numpy()
            d_item["l_in"] = (ema.shift(1) - cfg["k_atr"] * a20.shift(1)).to_numpy()
        elif cfg["type"] == "chandelier":
            d_item["u_in"] = h.shift(1).rolling(cfg["n_in"]).max().to_numpy()
            d_item["l_in"] = l.shift(1).rolling(cfg["n_in"]).min().to_numpy()
        arrs[sym] = d_item

    open_pos = {}
    trades = []
    coin_pnl = {s: 0.0 for s in COINS}
    dir_pnl = {1: 0.0, -1: 0.0}
    realized_cum = 0.0
    mtm_by_day = {}
    CARRY_DRAG_PER_4H = 0.000025

    for i in range(max(205, start_idx), end_idx - 1):
        for sym in list(open_pos.keys()):
            p = open_pos[sym]
            a = arrs[sym]
            hi, lo, op = a["high"][i], a["low"][i], a["open"][i]
            p["carry_cost"] += p["notional"] * CARRY_DRAG_PER_4H

            exit_px = None
            if p["dir"] == 1 and lo <= p["sl"]:
                exit_px = min(p["sl"], op)
            elif p["dir"] == -1 and hi >= p["sl"]:
                exit_px = max(p["sl"], op)

            if exit_px is not None:
                raw_ret = ((exit_px - p["entry"]) / p["entry"]) if p["dir"] == 1 else ((p["entry"] - exit_px) / p["entry"])
                net_usd = p["notional"] * raw_ret - 2.0 * p["notional"] * fee_side - p["carry_cost"]
                realized_cum += net_usd
                trades.append(net_usd)
                coin_pnl[sym] += net_usd
                dir_pnl[p["dir"]] += net_usd
                del open_pos[sym]
                continue

            if cfg["type"] == "donchian":
                if p["dir"] == 1 and not np.isnan(a["l_out"][i]):
                    p["sl"] = max(p["sl"], float(a["l_out"][i]))
                elif p["dir"] == -1 and not np.isnan(a["u_out"][i]):
                    p["sl"] = min(p["sl"], float(a["u_out"][i]))
            elif cfg["type"] == "keltner":
                if p["dir"] == 1:
                    p["sl"] = max(p["sl"], float(a["ema"][i]))
                else:
                    p["sl"] = min(p["sl"], float(a["ema"][i]))
            elif cfg["type"] == "chandelier":
                if p["dir"] == 1:
                    p["peak"] = max(p["peak"], hi)
                    p["sl"] = max(p["sl"], p["peak"] - cfg["m_atr"] * float(a["atr"][i]))
                else:
                    p["peak"] = min(p["peak"], lo)
                    p["sl"] = min(p["sl"], p["peak"] + cfg["m_atr"] * float(a["atr"][i]))

        unrealized = 0.0
        for sym, p in open_pos.items():
            cl_now = float(arrs[sym]["close"][i])
            r_unr = ((cl_now - p["entry"]) / p["entry"]) if p["dir"] == 1 else ((p["entry"] - cl_now) / p["entry"])
            unrealized += p["notional"] * r_unr - p["notional"] * fee_side - p["carry_cost"]
        cur_day = int(arrs["BTC"]["day_idx"][i]) - base_day
        if 0 <= cur_day < n_days:
            mtm_by_day[cur_day] = realized_cum + unrealized

        if len(open_pos) >= max_pos:
            continue

        cands = []
        btc_bear = btc_close_arr[i] < btc_ema200[i]
        for sym in COINS:
            if sym in open_pos:
                continue
            a = arrs[sym]
            if np.isnan(a["u_in"][i]) or np.isnan(a["l_in"][i]):
                continue
            cl = a["close"][i]
            s_dir = 0
            if cl > a["u_in"][i]:
                s_dir = 1
            elif (not cfg.get("long_only", False)) and cl < a["l_in"][i]:
                if (not btc_gate) or btc_bear:
                    s_dir = -1
            if s_dir != 0:
                strength = abs(cl - (a["u_in"][i] if s_dir == 1 else a["l_in"][i])) / max(a["atr"][i], 1e-8)
                cands.append((strength, sym, s_dir))

        cands.sort(reverse=True)
        for _, sym, s_dir in cands:
            if len(open_pos) >= max_pos:
                break
            a = arrs[sym]
            entry = float(a["open"][i + 1])
            atr = max(float(a["atr"][i]), entry * 0.002)

            if cfg["type"] == "donchian":
                raw_sl = float(a["l_out"][i]) if s_dir == 1 else float(a["u_out"][i])
            elif cfg["type"] == "keltner":
                raw_sl = float(a["ema"][i])
            else:
                raw_sl = (entry - cfg["m_atr"] * atr) if s_dir == 1 else (entry + cfg["m_atr"] * atr)

            sl = min(raw_sl, entry * 0.985) if s_dir == 1 else max(raw_sl, entry * 1.015)
            sl_pct = max(0.015, abs(entry - sl) / entry)
            notional = min(risk_usd / sl_pct, (CAPITAL_BASE * 2.4) / max_pos)  # Máx 2.4x apalancamiento agregado total

            open_pos[sym] = {
                "dir": s_dir,
                "entry": entry,
                "sl": sl,
                "notional": notional,
                "peak": entry,
                "carry_cost": 0.0,
            }

    mtm_eq = np.zeros(n_days, dtype=float)
    last_v = 0.0
    for d_i in range(n_days):
        if d_i in mtm_by_day:
            last_v = mtm_by_day[d_i]
        mtm_eq[d_i] = last_v
    daily_pnl = np.diff(np.concatenate([[0.0], mtm_eq]))

    peak = np.maximum.accumulate(np.maximum(0.0, mtm_eq))
    mdd_usd = float(np.min(mtm_eq - peak)) if len(mtm_eq) > 0 else 0.0
    gp = sum(x for x in trades if x > 0)
    gl = abs(sum(x for x in trades if x < 0))
    wins = sum(1 for x in trades if x > 0)
    return {
        "net_usd": float(mtm_eq[-1]) if len(mtm_eq) > 0 else 0.0,
        "mdd_usd": mdd_usd,
        "mdd_pct": (mdd_usd / CAPITAL_BASE) * 100.0,
        "trades": len(trades),
        "wr": (wins / len(trades) * 100.0) if trades else 0.0,
        "pf": (gp / gl) if gl > 0 else 0.0,
        "daily_rets": daily_pnl / CAPITAL_BASE,
        "coin_pnl": coin_pnl,
        "dir_pnl": dir_pnl,
    }


def main():
    data_4h = load_6y_4h_data()
    n_bars = len(data_4h["BTC"])
    era_len = (n_bars - 205) // 3
    e1_s, e1_e = 205, 205 + era_len
    e2_s, e2_e = e1_e + EMBARGO_4H_BARS, 205 + 2 * era_len
    e3_s, e3_e = e2_e + EMBARGO_4H_BARS, n_bars

    all_16 = BASE_10_MODELS + EXTRA_6_MODELS
    runs = {}
    sr_d_list = []
    for cfg in all_16:
        r = simulate_extended(data_4h, cfg, 205, n_bars)
        runs[cfg["name"]] = r
        sd = float(np.std(r["daily_rets"], ddof=1))
        sr_d_list.append((float(np.mean(r["daily_rets"])) / sd) if sd > 0 else 0.0)

    emp_std = float(np.std(sr_d_list, ddof=1))
    null_std = 1.0 / math.sqrt(len(runs[all_16[0]["name"]]["daily_rets"]) - 1.0)

    print(f"\n  [Libro Contable N_TOTAL = 16 ensayos] emp_std(SR_d)={emp_std:.5f} | null_std(1/sqrt(T))={null_std:.5f}")
    print("\n" + "=" * 148)
    print(" COMPARATIVA DE MODELOS DE 2 PARÁMETROS (M07, M11..M16) — 6 AÑOS CONTINUOS (2020-2026)")
    print("=" * 148)
    print(
        f"{'Modelo':<29} | {'Tr':>4} | {'PF':>4} | {'6Y Neto':>8} | {'MaxDD $(%)':>14} | "
        f"{'20-22':>7} | {'22-24':>7} | {'24-26':>7} | {'SR An':>5} | {'DSR_emp(16)':>11} | {'DSR_null(16)':>12}"
    )
    print("-" * 148)

    show_list = [m for m in all_16 if m["name"].startswith(("M07", "M11", "M13", "M15", "M16"))]
    best_cfg = None
    best_sr = -999.0
    for cfg in show_list:
        r6 = runs[cfg["name"]]
        r1 = simulate_extended(data_4h, cfg, e1_s, e1_e)
        r2 = simulate_extended(data_4h, cfg, e2_s, e2_e)
        r3 = simulate_extended(data_4h, cfg, e3_s, e3_e)
        dsr_emp = compute_dsr(r6["daily_rets"], [16, 100], emp_std)
        dsr_null = compute_dsr(r6["daily_rets"], [16, 100], null_std)
        dd_s = f"{r6['mdd_usd']:+6.1f}$({r6['mdd_pct']:4.1f}%)"
        print(
            f"{cfg['name']:<29} | {r6['trades']:4d} | {r6['pf']:4.2f} | {r6['net_usd']:+7.1f}$ | {dd_s:>14} | "
            f"{r1['net_usd']:+6.1f}$ | {r2['net_usd']:+6.1f}$ | {r3['net_usd']:+6.1f}$ | "
            f"{dsr_null['sr_ann']:5.2f} | {dsr_emp['dsr'][16]:11.4f} | {dsr_null['dsr'][16]:12.4f}"
        )
        if dsr_null["sr_ann"] > best_sr:
            best_sr = dsr_null["sr_ann"]
            best_cfg = cfg

    print("\n" + "=" * 148)
    print(f" AUDITORÍA PROFUNDA DEL GANADOR ({best_cfg['name']}): MONEDAS, DIRECCIÓN, STRESS DE FEES Y 12 SEMESTRES PURGADOS")
    print("=" * 148)
    bw = runs[best_cfg["name"]]
    print("  • Por Moneda (6Y):", " | ".join(f"{k}: {v:+.1f}$" for k, v in bw["coin_pnl"].items()))
    print(f"  • Por Dirección (6Y): LONG: {bw['dir_pnl'][1]:+.1f}$ | SHORT: {bw['dir_pnl'][-1]:+.1f}$")

    r_stress = simulate_extended(data_4h, best_cfg, 205, n_bars, fee_side=0.0012)  # 0.24% RT (>3x Hyperliquid!)
    print(f"  • Stress Fricción Extrema 0.24% RT (>3x Hyperliquid): Neto 6Y = {r_stress['net_usd']:+.1f}$ | PF = {r_stress['pf']:.2f} | MaxDD = {r_stress['mdd_usd']:+.1f}$ ({r_stress['mdd_pct']:.1f}%)")

    f_len = (n_bars - 205) // 12
    f_pnls = []
    for f in range(12):
        fs = 205 + f * f_len + (EMBARGO_4H_BARS if f > 0 else 0)
        fe = 205 + (f + 1) * f_len
        rf = simulate_extended(data_4h, best_cfg, fs, fe)
        f_pnls.append(rf["net_usd"])
    pos_c = sum(1 for v in f_pnls if v > 0)
    print(f"  • 12 Semestres Purgados (Embargo 7d): {pos_c}/12 positivos | [{' '.join(f'{v:+5.0f}' for v in f_pnls)}]")

    print("\n" + "=" * 148)
    print(" DESGLOSE AÑO POR AÑO NATURAL (2021 BULL | 2022 CRASH LUNA/FTX | 2023 LATERAL | 2024 | 2025 | 2026)")
    print("=" * 148)
    dt_s = data_4h["BTC"]["timestamp"]
    all_map = {m["name"]: m for m in all_16}
    for nm in ["M07_KELTNER_4H_90_2.5_LS", "M13_DONCHIAN_90_45_6SLEEVES", "M15_DONCHIAN_90_45_LONG_ONLY", "M16_KELTNER_90_2.5_LONG_ONLY"]:
        c_y = all_map[nm]
        parts_y = []
        for y in [2021, 2022, 2023, 2024, 2025, 2026]:
            idx_y = dt_s.index[dt_s.dt.year == y]
            ry = simulate_extended(data_4h, c_y, int(idx_y[0]), int(idx_y[-1]) + 1)
            parts_y.append(f"{y}: {ry['net_usd']:+6.1f}$ ({ry['mdd_pct']:4.1f}%)")
        print(f"  {nm:<29} -> " + " | ".join(parts_y))

    print("\n" + "=" * 148)
    print(" SENSIBILIDAD DE PARÁMETROS ±20% EN DONCHIAN LONG-ONLY (N_in x N_out) SOBRE 6 AÑOS (2020-2026)")
    print("=" * 148)
    for n_in in [72, 90, 108]:
        for ratio in [0.4, 0.5, 0.6]:
            n_out = int(round(n_in * ratio))
            c_sens = {"type": "donchian", "n_in": n_in, "n_out": n_out, "max_pos": 6, "risk_usd": 4.0, "long_only": True}
            rs = simulate_extended(data_4h, c_sens, 205, n_bars)
            ds = compute_dsr(rs["daily_rets"], [16], null_std)
            print(f"  Donchian({n_in:3d}, {n_out:2d}) Long-Only -> 6Y Neto: {rs['net_usd']:+7.1f}$ | PF: {rs['pf']:.2f} | MaxDD: {rs['mdd_usd']:+6.1f}$ ({rs['mdd_pct']:5.1f}%) | SR Anual: {ds['sr_ann']:.2f}")


if __name__ == "__main__":
    main()
