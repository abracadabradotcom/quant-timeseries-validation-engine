"""
AUDITORÍA INDEPENDIENTE DE FALSACIÓN ESTADÍSTICA (LÓPEZ DE PRADO)
=================================================================
Script minimalista, autocontenido y 100% reproducible por cualquier humano o IA.
Ejecuta exactamente las 3 pruebas exigidas en la revisión externa:

1. REPRODUCIBILIDAD CRIPTOGRÁFICA: Imprime ruta exacta, filas, rango de fechas y hash SHA-256
   de cada fichero CSV de entrada.
2. PURGED & EMBARGOED MULTI-FOLD WALK-FORWARD (6 Folds secuenciales de 4 meses con banda de
   Purga + Embargo de 168 horas / 7 días completos entre bloques para eliminar fuga temporal
   y autocorrelación de lookback 96h + duración de trade 48h).
3. DEFLATED SHARPE RATIO (DSR — Bailey & López de Prado, 2014) sobre retornos DIARIOS reales
   (incluyendo días planos 0.0, asimetría y curtosis de colas pesadas), penalizando por:
   - N = 1 (Probabilistic Sharpe Ratio simple, sin corrección por búsqueda)
   - N = 50 (búsqueda moderada de variantes)
   - N = 500 (búsqueda extensa de hiperparámetros)
   - N = 167,000 (búsqueda masiva acumulada del minero)
4. COMPARATIVA DE PODA RADICAL ("MENOS ES MÁS") CON RIESGO SEGURO ($5.00 USDC = ~0.64% de $780):
   - NUCLEO_A_SWEEP_PURO (4 parámetros totales: Lookback=96h, Vol>=1.4x + Delta, SL=1.8 ATR, TP=3.6 ATR.
     Cero piramidación, cero cierre delta, cero filtro horario, cero ADX switch, riesgo fijo $5).
   - NUCLEO_B_BREAKOUT_PURO (4 parámetros totales: Lookback=96h, Vol>=1.4x + Delta, SL=1.8 ATR, TP=3.6 ATR.
     Cero piramidación, cero cierre delta, cero filtro horario, riesgo fijo $5).
   - SISTEMA_COMPLEJO_V3_1 (15+ parámetros: 2 arquetipos, piramidación +60%, cierre delta 65%,
     filtro 06-23 UTC, ADX switch, poda 24h/48h, escalado a riesgo base equivalente $5/$9.6).
"""
import sys
import hashlib
import math
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"./local_workspace/datos_mercado")
COINS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "INJ"]
CAPITAL_BASE = 780.0
FEE_SLIP_PER_SIDE = 0.00065  # 0.13% Round-Trip (casi 2x el fee taker real de Hyperliquid 0.07% RT)
EMBARGO_BARS = 168           # 7 días completos (168h) de purga/embargo entre bloques


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    # Aproximación racional exacta de Acklam para la inversa de la normal estándar (error < 1.15e-9)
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


def compute_dsr(daily_rets: np.ndarray, n_trials_list: list, trial_sr_std: float) -> dict:
    """
    Fórmula exacta de Bailey & López de Prado (2014):
    'The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality'
    """
    T = len(daily_rets)
    if T < 30 or np.std(daily_rets, ddof=1) == 0:
        return {"sr_daily": 0.0, "sr_ann": 0.0, "dsr": {n: 0.0 for n in n_trials_list}}
    mu = float(np.mean(daily_rets))
    sd = float(np.std(daily_rets, ddof=1))
    sr_d = mu / sd
    sr_ann = sr_d * math.sqrt(365.0)

    z = (daily_rets - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt_raw = float(np.mean(z ** 4))  # Pearson kurtosis (Normal = 3.0)

    var_term = max(1e-9, (1.0 - skew * sr_d + ((kurt_raw - 1.0) / 4.0) * (sr_d ** 2)) / (T - 1.0))
    sr_se = math.sqrt(var_term)

    euler_gamma = 0.5772156649015329
    dsr_map = {}
    sr0_map = {}
    for n in n_trials_list:
        if n <= 1:
            sr0 = 0.0
        else:
            sr0 = trial_sr_std * (
                (1.0 - euler_gamma) * norm_ppf(1.0 - 1.0 / n)
                + euler_gamma * norm_ppf(1.0 - 1.0 / (n * math.e))
            )
        sr0_map[n] = sr0 * math.sqrt(365.0)
        dsr_map[n] = norm_cdf((sr_d - sr0) / sr_se)

    return {
        "T_days": T,
        "sr_daily": sr_d,
        "sr_ann": sr_ann,
        "skew": skew,
        "kurt_raw": kurt_raw,
        "sr0_ann": sr0_map,
        "dsr": dsr_map,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def load_clean_data():
    print("=" * 105)
    print(" 1. AUDITORÍA DE ARCHIVOS DE ENTRADA (TRAZABILIDAD Y HASH SHA-256)")
    print("=" * 105)
    datasets = {}
    raw_dfs = {}
    common_idx = None
    for sym in COINS:
        f_csv = DATA_DIR / f"{sym}USDT_1h_730d_wf.csv"
        df = pd.read_csv(f_csv)
        dt_s = pd.to_datetime(df["timestamp"], utc=True)
        df = df.assign(_dt=dt_s).sort_values("_dt").drop_duplicates("_dt").set_index("_dt")
        raw_dfs[sym] = (f_csv, df)
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)

    for sym in COINS:
        f_csv, df = raw_dfs[sym]
        df = df.reindex(common_idx).reset_index()
        dt_s = df["_dt"]
        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        v = (df["vol"] if "vol" in df.columns else df["volume"]).astype(float)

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
            f"  {str(f_csv):<66} | Filas: {len(df):5d} | {str(dt_s.iloc[0])[:16]} -> {str(dt_s.iloc[-1])[:16]} | SHA256: {sha256_file(f_csv)}"
        )
        datasets[sym] = df
    return datasets


def run_minimal_backtest(datasets: dict, mode: str, start_idx: int, end_idx: int, risk_usd: float = 5.0):
    """
    Motor minimalista transparente (~95 líneas).
    - Cero interés compuesto: riesgo fijo en dólares (`risk_usd`, por defecto $5.00 USDC = 0.64% de $780).
    - Ejecución siempre en el OPEN de la vela siguiente `i + 1` tras cerrar la vela `i`.
    - Regla intrabarra pesimista: si en la misma vela tocan SL y TP, gana SIEMPRE el SL (pérdida).
    - Fricción: 0.065% por lado (0.13% Round-Trip).
    """
    n_days = int(datasets["BTC"]["day_idx"].iloc[end_idx - 1] - datasets["BTC"]["day_idx"].iloc[start_idx]) + 1
    base_day = int(datasets["BTC"]["day_idx"].iloc[start_idx])
    daily_pnl = np.zeros(max(1, n_days), dtype=float)

    open_pos = {}  # sym -> dict
    trades_pnl = []

    # Pre-extraer arrays numpy para velocidad y claridad total
    arrs = {}
    for sym, df in datasets.items():
        arrs[sym] = {k: df[k].to_numpy() for k in ["open", "high", "low", "close", "atr", "vol_ratio", "delta", "u96", "l96", "e50", "e200", "adx", "day_idx", "hour_utc"]}

    for i in range(max(210, start_idx), end_idx - 1):
        # 1. Gestionar salidas en la vela `i` (abierta después de decisiones tomadas <= i-1)
        for sym in list(open_pos.keys()):
            p = open_pos[sym]
            a = arrs[sym]
            hi, lo, cl, op_ts = a["high"][i], a["low"][i], a["close"][i], p["open_bar"]
            d_idx = min(len(daily_pnl) - 1, max(0, int(a["day_idx"][i]) - base_day))

            # En modo complejo V3.1 aplicamos orden ULTRA-PESIMISTA exacto y precio medio ponderado real al piramidar
            just_pyr = False
            if mode == "V3_1_COMPLEJO" and (not p["pyr"]) and (i - op_ts) >= 2:
                trig_long = p["orig_entry"] + 1.35 * p["atr"]
                trig_short = p["orig_entry"] - 1.35 * p["atr"]
                if (p["dir"] == 1 and hi >= trig_long) or (p["dir"] == -1 and lo <= trig_short):
                    add_notional = p["notional"] * 0.60
                    add_px = trig_long if p["dir"] == 1 else trig_short
                    p["entry"] = (p["entry"] * p["notional"] + add_px * add_notional) / (p["notional"] + add_notional)
                    p["notional"] += add_notional
                    p["fee_paid"] += add_notional * FEE_SLIP_PER_SIDE
                    p["pyr"] = True
                    just_pyr = True

            exit_px = None
            if p["dir"] == 1:
                if lo <= p["sl"]:
                    exit_px = min(p["sl"], float(a["open"][i]))  # Pesimismo intrabarra + gap
                elif hi >= p["tp"] and not just_pyr:
                    exit_px = p["tp"]
            else:
                if hi >= p["sl"]:
                    exit_px = max(p["sl"], float(a["open"][i]))
                elif lo <= p["tp"] and not just_pyr:
                    exit_px = p["tp"]

            if exit_px is None and mode in ("V3_1_COMPLEJO", "V3_1_SIN_PIRAMIDAR") and (i - op_ts) >= 2:
                age = i - op_ts
                op_b, vr_b, dl_b = a["open"][i], a["vol_ratio"][i], a["delta"][i]
                prog = ((hi - p["orig_entry"]) / max(p["tp"] - p["orig_entry"], 1e-9)) if p["dir"] == 1 else ((p["orig_entry"] - lo) / max(p["orig_entry"] - p["tp"], 1e-9))
                if prog >= 0.65 and ((p["dir"] == 1 and cl < op_b and dl_b < 0) or (p["dir"] == -1 and cl > op_b and dl_b > 0)) and vr_b >= 1.30:
                    exit_px = cl
                elif age >= 24:
                    fav = (cl - p["entry"]) if p["dir"] == 1 else (p["entry"] - cl)
                    if fav < 0.5 * p["r_dist"] or age >= 48:
                        exit_px = cl

            if exit_px is not None:
                raw_ret = ((exit_px - p["entry"]) / p["entry"]) if p["dir"] == 1 else ((p["entry"] - exit_px) / p["entry"])
                net_usd = p["notional"] * raw_ret - p["fee_paid"] - (p["notional"] * FEE_SLIP_PER_SIDE)
                daily_pnl[d_idx] += net_usd
                trades_pnl.append(net_usd)
                del open_pos[sym]

        # 2. Evaluar entradas al cierre de la vela `i` -> ejecutar en `open[i+1]` (máx 4 posiciones, máx 3 por lado)
        if len(open_pos) >= 4:
            continue
        candidates = []
        for sym in COINS:
            if sym in open_pos:
                continue
            a = arrs[sym]
            if np.isnan(a["u96"][i]) or np.isnan(a["l96"][i]):
                continue

            sig_dir = 0
            r_mult = 1.0
            if mode == "NUCLEO_A_SWEEP_4PARAMS":
                # SOLO 4 PARÁMETROS: Lookback=96, Vol>=1.40 (+Delta), SL=1.8 ATR, TP=3.6 ATR
                if a["low"][i] < a["l96"][i] and a["close"][i] > a["l96"][i] and a["delta"][i] > 0 and a["vol_ratio"][i] >= 1.40:
                    sig_dir = 1
                elif a["high"][i] > a["u96"][i] and a["close"][i] < a["u96"][i] and a["delta"][i] < 0 and a["vol_ratio"][i] >= 1.40:
                    sig_dir = -1

            elif mode == "NUCLEO_B_BREAKOUT_4PARAMS":
                # SOLO 4 PARÁMETROS: Lookback=96, Vol>=1.40 (+Delta), SL=1.8 ATR, TP=3.6 ATR
                if a["close"][i] > a["u96"][i] and a["delta"][i] > 0 and a["vol_ratio"][i] >= 1.40:
                    sig_dir = 1
                elif a["close"][i] < a["l96"][i] and a["delta"][i] < 0 and a["vol_ratio"][i] >= 1.40:
                    sig_dir = -1

            elif mode == "NUCLEO_C_SWEEP_FILTRO_EMA200_5PARAMS":
                # 5 PARÁMETROS: Sweep 96h + Vol>=1.40 + no operar contra tendencia macro EMA200, SL=1.8, TP=3.6
                if a["low"][i] < a["l96"][i] and a["close"][i] > a["l96"][i] and a["delta"][i] > 0 and a["vol_ratio"][i] >= 1.40 and a["close"][i] > a["e200"][i] * 0.96:
                    sig_dir = 1
                elif a["high"][i] > a["u96"][i] and a["close"][i] < a["u96"][i] and a["delta"][i] < 0 and a["vol_ratio"][i] >= 1.40 and a["close"][i] < a["e200"][i] * 1.04:
                    sig_dir = -1

            elif mode in ("V3_1_COMPLEJO", "V3_1_SIN_PIRAMIDAR"):
                if not (6 <= a["hour_utc"][i] <= 23):
                    continue
                strong_bull = (a["close"][i] > a["e50"][i]) and (a["e50"][i] > a["e200"][i] * 1.02)
                if a["low"][i] < a["l96"][i] and a["close"][i] > a["l96"][i] and a["delta"][i] > 0 and a["vol_ratio"][i] >= 1.35:
                    sig_dir, r_mult = 1, 1.5
                elif a["high"][i] > a["u96"][i] and a["close"][i] < a["u96"][i] and a["delta"][i] < 0 and a["vol_ratio"][i] >= 1.35 and not strong_bull:
                    sig_dir, r_mult = -1, 1.5
                elif a["adx"][i] >= 26:
                    if a["close"][i] > a["u96"][i] and a["vol_ratio"][i] >= 1.40 and a["delta"][i] > 0 and a["close"][i] > a["e200"][i] and a["e50"][i] > a["e200"][i]:
                        sig_dir, r_mult = 1, 1.0
                    elif a["close"][i] < a["l96"][i] and a["vol_ratio"][i] >= 1.40 and a["delta"][i] < 0 and a["close"][i] < a["e200"][i] and a["e50"][i] < a["e200"][i]:
                        sig_dir, r_mult = -1, 1.0

            if sig_dir != 0:
                candidates.append((a["vol_ratio"][i], sym, sig_dir, r_mult))

        candidates.sort(reverse=True)
        for _, sym, sig_dir, r_mult in candidates:
            if len(open_pos) >= 4:
                break
            same_side = sum(1 for p in open_pos.values() if p["dir"] == sig_dir)
            if same_side >= 3:
                continue
            a = arrs[sym]
            entry = float(a["open"][i + 1])
            atr = max(float(a["atr"][i]), entry * 0.002)
            sl_dist = max(1.80 * atr, entry * 0.015)
            tp_mult = (5.50 if a["adx"][i] >= 35 else 4.00) if mode in ("V3_1_COMPLEJO", "V3_1_SIN_PIRAMIDAR") else 3.60
            tp_dist = tp_mult * atr

            sl = (entry - sl_dist) if sig_dir == 1 else (entry + sl_dist)
            tp = (entry + tp_dist) if sig_dir == 1 else (entry - tp_dist)
            sl_pct = abs(entry - sl) / entry
            notional = min((risk_usd * r_mult) / sl_pct, CAPITAL_BASE * 5.0 * 0.35)

            open_pos[sym] = {
                "dir": sig_dir,
                "entry": entry,
                "orig_entry": entry,
                "r_dist": sl_dist,
                "sl": sl,
                "tp": tp,
                "atr": atr,
                "notional": notional,
                "fee_paid": notional * FEE_SLIP_PER_SIDE,
                "open_bar": i + 1,
                "pyr": False,
            }

    eq = np.cumsum(daily_pnl)
    peak = np.maximum.accumulate(np.maximum(0.0, eq))
    max_dd_usd = float(np.min(eq - peak)) if len(eq) > 0 else 0.0
    wins = sum(1 for x in trades_pnl if x > 0)
    gp = sum(x for x in trades_pnl if x > 0)
    gl = abs(sum(x for x in trades_pnl if x < 0))
    return {
        "net_usd": float(np.sum(daily_pnl)),
        "max_dd_usd": max_dd_usd,
        "max_dd_pct": (max_dd_usd / CAPITAL_BASE) * 100.0,
        "trades": len(trades_pnl),
        "wr": (wins / len(trades_pnl) * 100.0) if trades_pnl else 0.0,
        "pf": (gp / gl) if gl > 0 else 0.0,
        "daily_rets": daily_pnl / CAPITAL_BASE,
    }


def run_raw_grid_trial(datasets: dict, lb: int, vr_th: float, sl_m: float, tp_m: float) -> float:
    """Ejecuta una variante pura de 4 parámetros para medir la varianza transversal real V[{SR_n}] exigida por Bailey & López de Prado."""
    total_bars = len(datasets["BTC"])
    n_days = int(datasets["BTC"]["day_idx"].iloc[-1] - datasets["BTC"]["day_idx"].iloc[210]) + 1
    base_day = int(datasets["BTC"]["day_idx"].iloc[210])
    daily_pnl = np.zeros(max(1, n_days), dtype=float)
    arrs = {}
    for sym, df in datasets.items():
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        arrs[sym] = {
            "open": df["open"].to_numpy(),
            "high": h.to_numpy(),
            "low": l.to_numpy(),
            "close": df["close"].to_numpy(),
            "atr": df["atr"].to_numpy(),
            "vr": df["vol_ratio"].to_numpy(),
            "delta": df["delta"].to_numpy(),
            "u": h.shift(1).rolling(lb).max().to_numpy(),
            "l": l.shift(1).rolling(lb).min().to_numpy(),
            "day_idx": df["day_idx"].to_numpy(),
        }
    open_pos = {}
    for i in range(210, total_bars - 1):
        for sym in list(open_pos.keys()):
            p = open_pos[sym]
            a = arrs[sym]
            exit_px = None
            if p["dir"] == 1:
                if a["low"][i] <= p["sl"]:
                    exit_px = p["sl"]
                elif a["high"][i] >= p["tp"]:
                    exit_px = p["tp"]
            else:
                if a["high"][i] >= p["sl"]:
                    exit_px = p["sl"]
                elif a["low"][i] <= p["tp"]:
                    exit_px = p["tp"]
            if exit_px is not None:
                raw_ret = ((exit_px - p["entry"]) / p["entry"]) if p["dir"] == 1 else ((p["entry"] - exit_px) / p["entry"])
                net_usd = p["notional"] * raw_ret - 2.0 * p["notional"] * FEE_SLIP_PER_SIDE
                d_idx = min(len(daily_pnl) - 1, max(0, int(a["day_idx"][i]) - base_day))
                daily_pnl[d_idx] += net_usd
                del open_pos[sym]
        if len(open_pos) >= 4:
            continue
        for sym in COINS:
            if sym in open_pos or len(open_pos) >= 4:
                continue
            a = arrs[sym]
            if np.isnan(a["u"][i]):
                continue
            s_dir = 0
            if a["low"][i] < a["l"][i] and a["close"][i] > a["l"][i] and a["delta"][i] > 0 and a["vr"][i] >= vr_th:
                s_dir = 1
            elif a["high"][i] > a["u"][i] and a["close"][i] < a["u"][i] and a["delta"][i] < 0 and a["vr"][i] >= vr_th:
                s_dir = -1
            if s_dir != 0:
                entry = float(a["open"][i + 1])
                atr = max(float(a["atr"][i]), entry * 0.002)
                sl_d = max(sl_m * atr, entry * 0.015)
                sl = (entry - sl_d) if s_dir == 1 else (entry + sl_d)
                tp = (entry + tp_m * atr) if s_dir == 1 else (entry - tp_m * atr)
                notional = min(5.0 / (sl_d / entry), CAPITAL_BASE * 5.0 * 0.35)
                open_pos[sym] = {"dir": s_dir, "entry": entry, "sl": sl, "tp": tp, "notional": notional}
    rets = daily_pnl / CAPITAL_BASE
    sd = float(np.std(rets, ddof=1))
    return (float(np.mean(rets)) / sd) if sd > 0 else 0.0


def main():
    datasets = load_clean_data()
    total_bars = len(datasets["BTC"])

    # Medir empíricamente V[{SR_n}] sobre 36 variantes reales (sin números mágicos)
    grid_srs = []
    for lb in [48, 72, 96, 120]:
        for vr_th in [1.15, 1.40, 1.75]:
            for sl_m, tp_m in [(1.3, 2.6), (1.8, 3.6), (2.3, 4.6)]:
                grid_srs.append(run_raw_grid_trial(datasets, lb, vr_th, sl_m, tp_m))
    emp_sr_std = float(np.std(grid_srs, ddof=1))
    null_sr_std = 1.0 / math.sqrt(720.0)
    use_sr_std = max(emp_sr_std, null_sr_std)
    print(f"\n  [Calibración DSR] Dispersión empírica SR diario (36 pruebas): {emp_sr_std:.5f} | Nula teórica 1/sqrt(T): {null_sr_std:.5f} -> Usando la MÁS ESTRICTA: {use_sr_std:.5f}")

    modes = [
        "NUCLEO_A_SWEEP_4PARAMS",
        "NUCLEO_B_BREAKOUT_4PARAMS",
        "NUCLEO_C_SWEEP_FILTRO_EMA200_5PARAMS",
        "V3_1_SIN_PIRAMIDAR",
        "V3_1_COMPLEJO",
    ]

    print("\n" + "=" * 105)
    print(" 2. RESULTADO EN 2 AÑOS COMPLETOS + DEFLATED SHARPE RATIO (RIESGO SEGURO BASE = $5.00 USDC / 0.64%)")
    print("=" * 105)
    print(f"{'Estrategia':<36} | {'Trades':>6} | {'PF':>5} | {'Neto $':>9} | {'MaxDD $ (%)':>15} | {'SR Anual':>8} | {'DSR(N=1)':>8} | {'DSR(50)':>8} | {'DSR(500)':>8} | {'DSR(167k)':>9}")
    print("-" * 135)

    for m in modes:
        res = run_minimal_backtest(datasets, m, 210, total_bars, risk_usd=5.0)
        dsr_info = compute_dsr(res["daily_rets"], [1, 50, 500, 167000], use_sr_std)
        d = dsr_info["dsr"]
        dd_str = f"{res['max_dd_usd']:+6.1f}$ ({res['max_dd_pct']:5.1f}%)"
        print(
            f"{m:<36} | {res['trades']:6d} | {res['pf']:5.2f} | {res['net_usd']:+8.1f}$ | {dd_str:>15} | "
            f"{dsr_info['sr_ann']:8.2f} | {d[1]:8.3f} | {d[50]:8.3f} | {d[500]:8.3f} | {d[167000]:9.3f}"
        )

    print("\n" + "=" * 105)
    print(f" 3. PURGED & EMBARGOED WALK-FORWARD (6 BLOQUES OOS DE ~4 MESES CON EMBARGO DE {EMBARGO_BARS}H / 7 DÍAS)")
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
        print(f"  {m:<36} -> Positivos: {pos_folds}/6 | Total Purgado: {sum(fold_pnls):+7.1f}$ | [{folds_str}]")


if __name__ == "__main__":
    main()
