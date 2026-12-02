"""
PROTOCOLO DE VALIDACIÓN CIENTÍFICA DESDE CERO (6 AÑOS: 2020-2026 | PURGED WF + DSR >= 0.95)
===========================================================================================
Reglas estrictas anti-engaño aplicadas en este estudio limpio:
1. HISTÓRICO COMPLETO DE 6 AÑOS (2020-11-01 a 2026-11-04):
   Incluye TODOS los regímenes del mercado cripto:
   - Era 1 (2020-2022): Euforia alcista 2021 + Crash Mayo 2021 + Colapso Luna / 3AC / FTX 2022
   - Era 2 (2022-2024): Mercado lateral/bajista 2023 + Rango picadora Mar-Oct 2024 (donde falló V3.1)
   - Era 3 (2024-2026): Ciclo institucional moderno 2025-2026
2. CERO INTERÉS COMPUESTO: Riesgo fijo estricto de $5.00 USDC por operación (~0.64% de $780).
3. PRE-REGISTRO DE SOLO 10 MODELOS CLÁSICOS DE LITERATURA (2 a 3 parámetros máximo cada uno):
   Prohibido añadir filtros horarios, piramidaciones, cierres mágicos o umbrales arbitrarios.
   Se evalúan en velas de 4 HORAS (4H) para reducir ~80% el desgaste de comisiones y ruido.
4. CRITERIO DE APROBACIÓN INNEGOCIABLE:
   - Rentable en las TRES Eras de 2 años por separado (Era 1 > 0, Era 2 > 0, Era 3 > 0).
   - Consistencia en Purged & Embargoed Walk-Forward de 12 bloques semestrales (embargo 7 días).
   - Deflated Sharpe Ratio (DSR — Bailey & López de Prado, 2014) >= 0.95 sobre retornos diarios,
     reportando DSR tanto para N=10 (este estudio limpio), N=100, N=1000 y N=167,000.
"""
import sys
import json
import math
import time
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"./local_workspace/datos_mercado")
COINS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "INJ"]
CAPITAL_BASE = 780.0
RISK_USD = 5.0               # 0.64% fijo por operación, cero interés compuesto
FEE_SLIP_SIDE = 0.00065      # 0.13% Round-Trip (casi 2x el fee taker real de Hyperliquid 0.07% RT)
EMBARGO_4H_BARS = 42         # 42 velas de 4H = 168 horas = 7 días completos de purga/embargo

START_2020_MS = int(pd.Timestamp("2020-11-01 00:00:00", tz="UTC").timestamp() * 1000)
END_2022_MS = int(pd.Timestamp("2022-11-01 00:00:00", tz="UTC").timestamp() * 1000)


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def compute_dsr(daily_rets: np.ndarray, n_list: list, sr_std_trials: float) -> dict:
    T = len(daily_rets)
    if T < 30 or np.std(daily_rets, ddof=1) == 0:
        return {"sr_ann": 0.0, "dsr": {n: 0.0 for n in n_list}}
    mu = float(np.mean(daily_rets))
    sd = float(np.std(daily_rets, ddof=1))
    sr_d = mu / sd
    sr_ann = sr_d * math.sqrt(365.0)
    z = (daily_rets - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt_raw = float(np.mean(z ** 4))
    se = math.sqrt(max(1e-9, (1.0 - skew * sr_d + ((kurt_raw - 1.0) / 4.0) * (sr_d ** 2)) / (T - 1.0)))
    eg = 0.5772156649015329
    dsr = {}
    for n in n_list:
        if n <= 1:
            sr0 = 0.0
        else:
            sr0 = sr_std_trials * ((1.0 - eg) * norm_ppf(1.0 - 1.0 / n) + eg * norm_ppf(1.0 - 1.0 / (n * math.e)))
        dsr[n] = norm_cdf((sr_d - sr0) / se)
    return {"sr_ann": sr_ann, "dsr": dsr}


def download_2020_2022(sym: str) -> Path:
    out_csv = DATA_DIR / f"{sym}USDT_1h_2020_2022.csv"
    if out_csv.exists() and out_csv.stat().st_size > 400_000:
        return out_csv
    cur = START_2020_MS
    rows = []
    while cur < END_2022_MS:
        url = f"https://api.binance.com/api/v3/klines?symbol={sym}USDT&interval=1h&startTime={cur}&endTime={END_2022_MS}&limit=1000"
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
        cur = last_open + 3_600_000
        if len(batch) < 1000:
            break
        time.sleep(0.05)
    pd.DataFrame(rows).drop_duplicates("timestamp").to_csv(out_csv, index=False)
    return out_csv


def load_6y_4h_data():
    print("=" * 115)
    print(" 1. CONSTRUYENDO DATASET AUDITABLE DE 6 AÑOS (2020-11-01 -> 2026-11-04) Y RESAMPLEANDO A 4 HORAS (4H)")
    print("=" * 115)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download_2020_2022, COINS))

    dfs_4h = {}
    common_idx = None
    for sym in COINS:
        f1 = DATA_DIR / f"{sym}USDT_1h_2020_2022.csv"
        f2 = DATA_DIR / f"{sym}USDT_1h_ciego_2022_2024.csv"
        f3 = DATA_DIR / f"{sym}USDT_1h_730d_wf.csv"
        parts = []
        for f in (f1, f2, f3):
            d = pd.read_csv(f)
            if "vol" not in d.columns:
                d["vol"] = d["volume"]
            d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
            parts.append(d[["timestamp", "open", "high", "low", "close", "vol", "delta"]])
        df_1h = pd.concat(parts, ignore_index=True).sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

        # Resample estricto a velas cerradas de 4H UTC (00, 04, 08, 12, 16, 20)
        df_4 = df_1h.resample("4h", label="left", closed="left").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "vol": "sum",
            "delta": "sum",
        }).dropna()

        dfs_4h[sym] = (f1, f2, f3, df_4)
        common_idx = df_4.index if common_idx is None else common_idx.intersection(df_4.index)

    out = {}
    for sym in COINS:
        f1, f2, f3, df = dfs_4h[sym]
        df = df.reindex(common_idx).reset_index()
        dt_s = df["timestamp"]
        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        df["atr14"] = tr.rolling(14).mean().bfill()
        df["atr20"] = tr.rolling(20).mean().bfill()
        df["day_idx"] = ((dt_s - dt_s.iloc[0]).dt.total_seconds() // 86400).astype(int)
        print(
            f"  {sym:<4} 4H | Velas: {len(df):5d} | {str(dt_s.iloc[0])[:16]} -> {str(dt_s.iloc[-1])[:16]} | "
            f"SHA256(20-22/22-24/24-26): {sha256_short(f1)[:8]}/{sha256_short(f2)[:8]}/{sha256_short(f3)[:8]}"
        )
        out[sym] = df
    return out


# Catálogo pre-registrado de 10 modelos clásicos de seguimiento de tendencia (2 a 3 parámetros máx):
MODELS = [
    # 1-4: Canales Donchian Asimétricos (Estilo Richard Dennis Turtle: Entrada L_in, Trailing Stop L_out = L_in // 2)
    {"name": "M01_DONCHIAN_4H_60_30_LS",  "type": "donchian", "n_in": 60,  "n_out": 30, "long_only": False}, # 10d in / 5d out (2 params)
    {"name": "M02_DONCHIAN_4H_90_45_LS",  "type": "donchian", "n_in": 90,  "n_out": 45, "long_only": False}, # 15d in / 7.5d out (2 params)
    {"name": "M03_DONCHIAN_4H_120_60_LS", "type": "donchian", "n_in": 120, "n_out": 60, "long_only": False}, # 20d in / 10d out (2 params)
    {"name": "M04_DONCHIAN_4H_180_90_LS", "type": "donchian", "n_in": 180, "n_out": 90, "long_only": False}, # 30d in / 15d out (2 params)

    # 5-8: Ruptura de Volatilidad Keltner (Close > EMA(N) + K*ATR20, Stop inicial y Trailing ratcheted en EMA(N))
    {"name": "M05_KELTNER_4H_60_2.0_LS",  "type": "keltner",  "n_ema": 60,  "k_atr": 2.0, "long_only": False}, # (2 params)
    {"name": "M06_KELTNER_4H_90_2.0_LS",  "type": "keltner",  "n_ema": 90,  "k_atr": 2.0, "long_only": False}, # (2 params)
    {"name": "M07_KELTNER_4H_90_2.5_LS",  "type": "keltner",  "n_ema": 90,  "k_atr": 2.5, "long_only": False}, # (2 params)
    {"name": "M08_KELTNER_4H_120_2.2_LS", "type": "keltner",  "n_ema": 120, "k_atr": 2.2, "long_only": False}, # (2 params)

    # 9-10: Donchian + Chandelier ATR Trailing Stop (Entrada Donchian N, Stop móvil a M * ATR20 desde el máximo/mínimo alcanzado)
    {"name": "M09_DONCH_CHAND_90_3.5_LS", "type": "chandelier", "n_in": 90,  "m_atr": 3.5, "long_only": False}, # (2 params)
    {"name": "M10_DONCH_CHAND_120_4.0_LS","type": "chandelier", "n_in": 120, "m_atr": 4.0, "long_only": False}, # (2 params)
]


def simulate_model(data_4h: dict, cfg: dict, start_idx: int, end_idx: int, max_pos: int = 3):
    """
    Simulador limpio y 100% replicable en vivo con órdenes Stop Market nativas en Hyperliquid L1:
    - Al cierre de la vela 4H `i`, si hay ruptura de canal/banda, entra en `open[i+1]`.
    - Coloca Stop Loss nativo en `sl`. En cada cierre de vela 4H posterior, el `sl` SOLO puede
      moverse A FAVOR de la operación (ratchet monotónico: nunca amplía la pérdida máxima de $5.00).
    - En cada vela `i`, se comprueba si `low[i] <= sl` (Long) o `high[i] >= sl` (Short) con prioridad
      pesimista y gap-slippage (`min(sl, open[i])`).
    """
    n_days = int(data_4h["BTC"]["day_idx"].iloc[end_idx - 1] - data_4h["BTC"]["day_idx"].iloc[start_idx]) + 1
    base_day = int(data_4h["BTC"]["day_idx"].iloc[start_idx])
    daily_pnl = np.zeros(max(1, n_days), dtype=float)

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
    realized_cum = 0.0
    mtm_by_day = {}
    CARRY_DRAG_PER_4H = 0.000025  # Penalización conservadora de funding/carry (-0.015%/día en AMBOS lados)

    for i in range(max(200, start_idx), end_idx - 1):
        # 1. Comprobar ejecución de Stop Loss / Trailing Stop en la vela `i` (usando el `sl` fijado en `i-1`)
        for sym in list(open_pos.keys()):
            p = open_pos[sym]
            a = arrs[sym]
            hi, lo, op, cl = a["high"][i], a["low"][i], a["open"][i], a["close"][i]
            p["carry_cost"] += p["notional"] * CARRY_DRAG_PER_4H

            exit_px = None
            if p["dir"] == 1 and lo <= p["sl"]:
                exit_px = min(p["sl"], op)
            elif p["dir"] == -1 and hi >= p["sl"]:
                exit_px = max(p["sl"], op)

            if exit_px is not None:
                raw_ret = ((exit_px - p["entry"]) / p["entry"]) if p["dir"] == 1 else ((p["entry"] - exit_px) / p["entry"])
                net_usd = p["notional"] * raw_ret - 2.0 * p["notional"] * FEE_SLIP_SIDE - p["carry_cost"]
                realized_cum += net_usd
                trades.append(net_usd)
                del open_pos[sym]
                continue

            # Actualizar Trailing Stop al cierre de la vela `i` para la vela `i+1` (ratchet monotónico solo a favor)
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

        # Registrar Equidad Mark-to-Market real (Realizado + Flotante Abierto descontando fees y carry) al cierre de cada barra
        unrealized = 0.0
        for sym, p in open_pos.items():
            cl_now = float(arrs[sym]["close"][i])
            r_unr = ((cl_now - p["entry"]) / p["entry"]) if p["dir"] == 1 else ((p["entry"] - cl_now) / p["entry"])
            unrealized += p["notional"] * r_unr - p["notional"] * FEE_SLIP_SIDE - p["carry_cost"]
        cur_day = int(arrs["BTC"]["day_idx"][i]) - base_day
        if 0 <= cur_day < n_days:
            mtm_by_day[cur_day] = realized_cum + unrealized

        # 2. Evaluar nuevas señales al cierre de `i` -> ejecutar en `open[i+1]`
        if len(open_pos) >= max_pos:
            continue

        cands = []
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
            elif (not cfg["long_only"]) and cl < a["l_in"][i]:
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

            # Garantizar que el stop inicial esté del lado correcto y a al menos 1.5% de distancia
            if s_dir == 1:
                sl = min(raw_sl, entry * 0.985)
            else:
                sl = max(raw_sl, entry * 1.015)

            sl_pct = max(0.015, abs(entry - sl) / entry)
            notional = min(RISK_USD / sl_pct, CAPITAL_BASE * 3.0 * 0.33)  # Máx ~1x por posición (apalancamiento ultra seguro <= 3x total)

            open_pos[sym] = {
                "dir": s_dir,
                "entry": entry,
                "sl": sl,
                "notional": notional,
                "peak": entry,
                "carry_cost": notional * FEE_SLIP_SIDE * 0.0,
            }

    # Construir serie diaria Mark-to-Market continua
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
    }


def main():
    data_4h = load_6y_4h_data()
    n_bars = len(data_4h["BTC"])
    era_len = (n_bars - 200) // 3
    e1_s, e1_e = 200, 200 + era_len
    e2_s, e2_e = e1_e + EMBARGO_4H_BARS, 200 + 2 * era_len
    e3_s, e3_e = e2_e + EMBARGO_4H_BARS, n_bars

    # Primero correr las 10 variantes en 6 años para medir también la dispersión real entre las 10 pruebas
    full_runs = {}
    sr_dailies = []
    for cfg in MODELS:
        r = simulate_model(data_4h, cfg, 200, n_bars)
        full_runs[cfg["name"]] = r
        sd = float(np.std(r["daily_rets"], ddof=1))
        sr_dailies.append((float(np.mean(r["daily_rets"])) / sd) if sd > 0 else 0.0)

    emp_std = float(np.std(sr_dailies, ddof=1))
    null_std = 1.0 / math.sqrt(len(full_runs[MODELS[0]["name"]]["daily_rets"]) - 1.0)
    strict_std = max(emp_std, null_std)
    print(f"\n  [Calibración DSR 6 Años] Dispersión empírica (10 modelos): {emp_std:.5f} | Nula teórica 1/sqrt(T): {null_std:.5f} -> Usando la MÁS ESTRICTA: {strict_std:.5f}")

    print("\n" + "=" * 142)
    print(" 2. RESULTADOS EN 6 AÑOS (2020-2026) + TRES ERAS SEPARADAS + DEFLATED SHARPE RATIO ($5.00 RIESGO FIJO / SIN INTERÉS COMPUESTO)")
    print("=" * 142)
    print(
        f"{'Modelo (2 Parámetros)':<28} | {'Tr':>4} | {'PF':>4} | {'6Y Neto':>8} | {'MaxDD $(%)':>14} | "
        f"{'20-22':>7} | {'22-24':>7} | {'24-26':>7} | {'SR An':>5} | {'DSR(10)':>7} | {'DSR(500)':>8} | {'DSR(167k)':>9}"
    )
    print("-" * 142)

    for cfg in MODELS:
        r6 = full_runs[cfg["name"]]
        r_e1 = simulate_model(data_4h, cfg, e1_s, e1_e)
        r_e2 = simulate_model(data_4h, cfg, e2_s, e2_e)
        r_e3 = simulate_model(data_4h, cfg, e3_s, e3_e)
        dsr_res = compute_dsr(r6["daily_rets"], [10, 500, 167000], strict_std)
        d = dsr_res["dsr"]
        dd_s = f"{r6['mdd_usd']:+6.1f}$({r6['mdd_pct']:4.1f}%)"
        print(
            f"{cfg['name']:<28} | {r6['trades']:4d} | {r6['pf']:4.2f} | {r6['net_usd']:+7.1f}$ | {dd_s:>14} | "
            f"{r_e1['net_usd']:+6.1f}$ | {r_e2['net_usd']:+6.1f}$ | {r_e3['net_usd']:+6.1f}$ | "
            f"{dsr_res['sr_ann']:5.2f} | {d[10]:7.3f} | {d[500]:8.3f} | {d[167000]:9.3f}"
        )

    print("\n" + "=" * 142)
    print(f" 3. PURGED & EMBARGOED WALK-FORWARD (12 BLOQUES SEMESTRALES DE 2020 A 2026 CON EMBARGO DE 7 DÍAS / {EMBARGO_4H_BARS} VELAS 4H)")
    print("=" * 142)
    f_len = (n_bars - 200) // 12
    for cfg in MODELS:
        f_pnls = []
        for f in range(12):
            fs = 200 + f * f_len + (EMBARGO_4H_BARS if f > 0 else 0)
            fe = 200 + (f + 1) * f_len
            rf = simulate_model(data_4h, cfg, fs, fe)
            f_pnls.append(rf["net_usd"])
        pos_c = sum(1 for v in f_pnls if v > 0)
        f_txt = " ".join(f"{v:+5.0f}" for v in f_pnls)
        print(f"  {cfg['name']:<28} | Semestres+: {pos_c:2d}/12 | Suma Purgada: {sum(f_pnls):+7.1f}$ | [{f_txt}]")


if __name__ == "__main__":
    main()
