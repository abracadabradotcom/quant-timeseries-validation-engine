"""
BUSCADOR Y VALIDADOR REALISTA DE ESTRATEGIAS 24/7 (SIN AUTO-ENGAÑO NI OVERFITTING)
================================================================================
Este script sustituye por completo al antiguo minero (`minero_continuo_24_7.py`),
que buscaba sobre 160 velas sin OOS ni penalización estadística y enviaba código al
bot en vivo. Aquí aplicamos rigor cuantitativo real de principio a fin:

QUÉ HACE ESTE SCRIPT Y POR QUÉ CADA PIEZA IMPORTA (EXPLICACIÓN CLARA):
----------------------------------------------------------------------
1. DATOS PERPETUOS REALES + FUNDING RATE HISTÓRICO REAL (NO SINTÉTICO):
   - Descarga velas 1H reales de contratos perpetuos de Binance Futures (`fapi`)
     desde el `2020-11-01` (o fecha real de listado del futuro, p.ej. INJUSDT
     desde `2022-08-16`) hasta la ÚLTIMA VELA CERRADA DE HOY, actualizándose
     de forma incremental en cada ciclo.
   - Descarga los `Funding Rates` reales cada 8 horas (`00:00, 08:00, 16:00 UTC`).
     En el cripto real, estar Long en mercado alcista cuesta caro (~+0.03% a +0.15%
     cada 8h); usar una resta plana inventada ocultaba ese coste y ocultaba
     estrategias Short/Contrarian que COBRAN funding.

2. MOTOR DE SIMULACIÓN BARRA A BARRA "PESIMISTA" (CERO LOOK-AHEAD):
   - La señal se evalúa exclusivamente al CIERRE de la vela `t-1` y se ejecuta en
     la APERTURA de la vela siguiente (`open[t]`).
   - Orden intrabar conservador: si Stop Loss y Take Profit / Trailing caen dentro
     de la misma vela `[low[t], high[t]]`, SIEMPRE salta el Stop Loss primero.
   - Gap de apertura: si `open[t]` ya abre más allá del Stop Loss, se sale al peor
     precio (`open[t]`), no al precio limpio del stop.
   - Riesgo fijo de supervivencia en dólares (`$4.50 USDC` sobre cuenta base de
     `$780`, cero interés compuesto artificial) y tope simultáneo real de cartera
     (`max 6` posiciones y nocional total <= `$780 * 3 = $2,340`).
   - Coste base realista: `0.065%` por lado (`0.13%` ida y vuelta: comisión taker +
     spread/slippage). Además exige sobrevivir en estrés extremo a `0.24%` RT.

3. BATERÍA REAL DE TESTS ANTI-SOBREAJUSTE ("LOS TESTS DE VERDAD"):
   - (A) **Registro Acumulativo Persistente (`N_acumulado`):** Cada ensayo nuevo
     se guarda en `registro_busqueda_real.json`. Nunca se reinicia `N=1` al
     volver a lanzar el script: probar más veces penaliza el umbral exigido.
   - (B) **Aislamiento Cronológico + Embargo de 7 días (168h):**
     * In-Sample (Descubrimiento): `2020-11-01` -> `2024-11-01`
     * Banda muerta de Embargo:   `2024-11-01` -> `2024-11-08` (7 días purgados)
     * Holdout OOS Virgen:        `2024-11-08` -> `HOY` (2+ años reales recientes)
     Una estrategia jamás puede ajustarse mirando el OOS.
   - (C) **Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014) + Lo (2002):**
     Calculado sobre retornos diarios **Mark-to-Market** (contando días planos y
     caídas intermedias), ajustando el número de días efectivos `T_eff` por
     autocorrelación (Newey-West / Lo 2002) y comparando contra `N_acumulado`
     ensayos históricos totales (`DSR >= 0.95` requerido).
   - (D) **Walk-Forward Purgado en 12 Semestres + 3 Eras Positivas:**
     Debe ganar en >= 8/12 semestres purgados (con 7 días de embargo entre
     bloques), ganar en las 3 Eras de 2 años (`20-22`, `22-24`, `24-26`) de forma
     independiente y en >= 60% de las monedas del universo sin concentrar >55% del
     beneficio en una sola moneda.
   - (E) **Stationary Block Bootstrap (Politis & Romano 1994, 800 bloques):**
     Remuestrea bloques de longitud media 10 días (preservando la autocorrelación)
     para exigir `p_boot < 0.05` (no depender de un par de días de suerte).
   - (F) **Meseta de Parámetros (`±15%`), Estrés `0.24% RT` y Placebo Anti-Beta:**
     Sus vecinos cercanos (`±15%`) deben ser rentables (>= 60% vecinos > 0) para
     descartar picos aislados, debe sobrevivir a comisiones extremas (`0.24% RT`),
     y debe superar al **>= 80% de entradas aleatorias (Placebo)** de igual
     exposición/dirección para probar que no es solo "haber tenido suerte por
     estar Long mientras Bitcoin subía".

4. SEGURIDAD TOTAL EN VIVO:
   - NUNCA modifica `bot_maestro_24_7.py` ni abre órdenes reales en Hyperliquid.
   - Solo escribe resultados auditados en `ESTRATEGIAS_VALIDADAS_REALES.md` y
     `estrategias_validadas_reales.json` para revisión humana.

MODOS DE USO:
  python -u buscador_estrategias_real_24_7.py --once
  python -u buscador_estrategias_real_24_7.py --daemon --interval-minutes 240
  python -u buscador_estrategias_real_24_7.py --report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ==============================================================================
# CONFIGURACIÓN GLOBAL DE RUTAS, CAPITAL Y UMBRALES ESTADÍSTICOS ESTRICTOS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

# Cargar variables .env opcionales (solo si se activa --notify-tg o MARKET_DATA_DIR personalizado)
if ENV_FILE.exists():
    for _line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

DATA_ROOT = Path(os.getenv("MARKET_DATA_DIR", str(BASE_DIR / "data"))) / "reales_perps_24_7"
LEDGER_FILE = BASE_DIR / "registro_busqueda_real.json"
VALIDATED_JSON = BASE_DIR / "estrategias_validadas_reales.json"
VALIDATED_MD = BASE_DIR / "ESTRATEGIAS_VALIDADAS_REALES.md"

# Universos de contratos perpetuos reales (Binance Futures fapi)
CORE_6 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "INJUSDT"]
LIQUID_9_FULL6Y = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "BNBUSDT", "AVAXUSDT", "LINKUSDT",
]
ALL_SYMBOLS = sorted(list(set(CORE_6 + LIQUID_9_FULL6Y)))

# Fechas de corte cronológico estricto (NUNCA tocar OOS para optimizar)
START_DATE_STR = "2020-11-01 00:00:00"
IS_END_STR = "2024-11-01 00:00:00"
EMBARGO_HOURS = 168  # 7 días exactos de banda muerta entre IS y OOS
OOS_START_STR = "2024-11-08 00:00:00"

START_MS = int(datetime(2020, 11, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
IS_END_MS = int(datetime(2024, 11, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
OOS_START_MS = int(datetime(2024, 11, 8, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

# Parámetros de riesgo reales (idénticos al bot de supervivencia)
CAPITAL_BASE_USD = 780.0
RISK_USD_FIXED = 4.50         # Riesgo fijo $4.50 USDC (~0.58%), SIN interés compuesto
MAX_NOTIONAL_COIN = 250.0     # Tope por activo
MAX_LEVERAGE_PORT = 3.0       # Exposición total máx = $2,340 USDC
MAX_CONCURRENT_POS = 6
MIN_NOTIONAL_HL = 12.0

# Costes de ejecución realistas
FEE_SLIP_BASE_SIDE = 0.00065    # 0.065% por lado = 0.13% RT (taker + spread/slippage real)
FEE_SLIP_STRESS_SIDE = 0.00120  # 0.120% por lado = 0.24% RT (estrés extremo > 3x Hyperliquid)

# Criterios duros para validar ("Tests de Verdad")
MIN_DSR = 0.95
MAX_BOOT_P = 0.05
MIN_OOS_TRADES = 25
MIN_OOS_PF = 1.25
MIN_GLOBAL_PF = 1.30
MAX_DD_PCT = -18.0
MIN_PURGED_SEMESTERS_RATIO = 0.65
MIN_COIN_WIN_RATIO = 0.55
MAX_SINGLE_COIN_CONTRIB = 0.55
MIN_PLATEAU_PASS_RATIO = 0.60
MIN_PLACEBO_PCT = 80.0


def _write_json_atomic(path: Path, data) -> None:
    """Escritura atómica para no corromper el registro si el proceso se detiene."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


# ==============================================================================
# 1. DESCARGA E ACTUALIZACIÓN INCREMENTAL DE VELAS PERP 1H + FUNDING 8H REAL
# ==============================================================================
def _http_get_json(url: str, retries: int = 4):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            wait_s = 0.5 * (2 ** attempt)
            if attempt == retries - 1:
                raise RuntimeError(f"Error HTTP en {url}: {e}")
            time.sleep(wait_s)


def _latest_closed_1h_ms() -> int:
    now_s = int(datetime.now(timezone.utc).timestamp())
    cur_hour_s = (now_s // 3600) * 3600
    return (cur_hour_s - 3600) * 1000


def sync_symbol_futures_data(symbol: str) -> Dict:
    """
    Sincroniza velas 1H perpetuas de Binance (`fapi/v1/klines`) y funding 8H real
    (`fapi/v1/fundingRate`) de forma incremental hasta la última vela cerrada.
    """
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    k_path = DATA_ROOT / f"{symbol}_1h_perp.csv"
    f_path = DATA_ROOT / f"{symbol}_funding_8h.csv"
    end_1h_ms = _latest_closed_1h_ms()

    # A. Velas 1H Perpetuas
    existing_k = pd.DataFrame()
    next_start_ms = START_MS
    if k_path.exists():
        try:
            existing_k = pd.read_csv(k_path)
            if len(existing_k) > 0:
                next_start_ms = int(existing_k["timestamp_ms"].max()) + 3600 * 1000
        except Exception:
            existing_k = pd.DataFrame()
            next_start_ms = START_MS

    new_k_rows = []
    cur_ms = next_start_ms
    while cur_ms <= end_1h_ms:
        url = (
            f"https://fapi.binance.com/fapi/v1/klines?"
            f"symbol={symbol}&interval=1h&startTime={cur_ms}&endTime={end_1h_ms}&limit=1500"
        )
        raw = _http_get_json(url)
        if not raw:
            break
        for k in raw:
            ot = int(k[0])
            if ot <= end_1h_ms:
                new_k_rows.append({
                    "timestamp_ms": ot,
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                })
        last_ot = int(raw[-1][0])
        if last_ot < cur_ms:
            break
        cur_ms = last_ot + 3600 * 1000
        if len(raw) < 1500:
            break

    if new_k_rows:
        df_new = pd.DataFrame(new_k_rows)
        df_k = pd.concat([existing_k, df_new], ignore_index=True) if len(existing_k) else df_new
        df_k = df_k.drop_duplicates(subset=["timestamp_ms"]).sort_values("timestamp_ms").reset_index(drop=True)
        df_k.to_csv(k_path, index=False)
    else:
        df_k = existing_k

    # B. Funding Rates Reales cada 8H (00:00, 08:00, 16:00 UTC)
    existing_f = pd.DataFrame()
    next_f_ms = START_MS
    if f_path.exists():
        try:
            existing_f = pd.read_csv(f_path)
            if len(existing_f) > 0:
                next_f_ms = int(existing_f["funding_time_ms"].max()) + 1000
        except Exception:
            existing_f = pd.DataFrame()
            next_f_ms = START_MS

    end_f_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    new_f_rows = []
    cur_f = next_f_ms
    while cur_f <= end_f_ms:
        url = (
            f"https://fapi.binance.com/fapi/v1/fundingRate?"
            f"symbol={symbol}&startTime={cur_f}&endTime={end_f_ms}&limit=1000"
        )
        raw_f = _http_get_json(url)
        if not raw_f:
            break
        for r in raw_f:
            ft = int(r["fundingTime"])
            new_f_rows.append({
                "funding_time_ms": ft,
                "funding_rate": float(r["fundingRate"]),
            })
        last_ft = int(raw_f[-1]["fundingTime"])
        if last_ft < cur_f:
            break
        cur_f = last_ft + 1000
        if len(raw_f) < 1000:
            break

    if new_f_rows:
        df_fn = pd.DataFrame(new_f_rows)
        df_f = pd.concat([existing_f, df_fn], ignore_index=True) if len(existing_f) else df_fn
        df_f = df_f.drop_duplicates(subset=["funding_time_ms"]).sort_values("funding_time_ms").reset_index(drop=True)
        df_f.to_csv(f_path, index=False)
    else:
        df_f = existing_f

    first_dt = datetime.fromtimestamp(int(df_k["timestamp_ms"].iloc[0]) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if len(df_k) else "?"
    last_dt = datetime.fromtimestamp(int(df_k["timestamp_ms"].iloc[-1]) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if len(df_k) else "?"
    return {
        "symbol": symbol,
        "bars_1h": len(df_k),
        "added_1h": len(new_k_rows),
        "funding_events": len(df_f),
        "added_funding": len(new_f_rows),
        "range_utc": f"{first_dt} -> {last_dt}",
        "sha256_k": _sha256_file(k_path) if k_path.exists() else "",
    }


def sync_all_market_data(symbols: List[str]) -> Dict[str, Dict]:
    print(f"📡 Sincronizando datos reales Binance Futures (1H OHLCV + Funding 8H) para {len(symbols)} monedas...")
    results = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for sym, info in zip(symbols, pool.map(sync_symbol_futures_data, symbols)):
            results[sym] = info
            print(
                f"   • {sym:8s}: {info['bars_1h']:>6d} velas 1H (+{info['added_1h']:>3d}) | "
                f"{info['funding_events']:>5d} fundings (+{info['added_funding']:>2d}) | "
                f"{info['range_utc']} | sha:{info['sha256_k']}"
            )
    return results


# ==============================================================================
# 2. CARGA ALINEADA MULTIMONEDA POR TIMEFRAME Y FUNDING EXACTO
# ==============================================================================
class TimeframeMarketGrid:
    """
    Rejilla sincronizada de matrices NumPy `(T, C)` para un timeframe dado
    (`4H`, `8H`, `12H`, `1D`) y un universo de monedas, con suma EXACTA de los
    eventos de funding real ocurridos dentro de cada vela.
    """

    def __init__(self, symbols: List[str], tf_hours: int):
        self.symbols = list(symbols)
        self.tf_hours = int(tf_hours)
        self.tf_ms = self.tf_hours * 3600 * 1000

        dfs: Dict[str, pd.DataFrame] = {}
        all_ts = set()
        for sym in self.symbols:
            df_tf = self._load_symbol_tf(sym)
            dfs[sym] = df_tf
            all_ts.update(df_tf["timestamp_ms"].tolist())

        master_list = sorted(all_ts)
        self.ts_ms = np.array(master_list, dtype=np.int64)
        self.T = len(self.ts_ms)
        self.C = len(self.symbols)

        dt_idx = pd.to_datetime(self.ts_ms, unit="ms", utc=True)
        self.day_ordinals = np.array([d.toordinal() for d in dt_idx.date], dtype=np.int64)
        self.unique_days, self.bar_to_day = np.unique(self.day_ordinals, return_inverse=True)
        self.n_days = len(self.unique_days)

        self.open = np.full((self.T, self.C), np.nan, dtype=np.float64)
        self.high = np.full((self.T, self.C), np.nan, dtype=np.float64)
        self.low = np.full((self.T, self.C), np.nan, dtype=np.float64)
        self.close = np.full((self.T, self.C), np.nan, dtype=np.float64)
        self.volume = np.full((self.T, self.C), np.nan, dtype=np.float64)
        self.funding = np.zeros((self.T, self.C), dtype=np.float64)
        self.valid = np.zeros((self.T, self.C), dtype=bool)
        self.df_by_sym: Dict[str, pd.DataFrame] = {}

        ts_to_row = {int(t): idx for idx, t in enumerate(self.ts_ms)}
        for c, sym in enumerate(self.symbols):
            d = dfs[sym].copy()
            rows = [ts_to_row[int(t)] for t in d["timestamp_ms"].tolist()]
            self.open[rows, c] = d["open"].to_numpy(dtype=np.float64)
            self.high[rows, c] = d["high"].to_numpy(dtype=np.float64)
            self.low[rows, c] = d["low"].to_numpy(dtype=np.float64)
            self.close[rows, c] = d["close"].to_numpy(dtype=np.float64)
            self.volume[rows, c] = d["volume"].to_numpy(dtype=np.float64)
            self.funding[rows, c] = d["funding_sum"].to_numpy(dtype=np.float64)
            self.valid[rows, c] = True
            d["grid_row"] = rows
            self.df_by_sym[sym] = d

    def _load_symbol_tf(self, symbol: str) -> pd.DataFrame:
        k_path = DATA_ROOT / f"{symbol}_1h_perp.csv"
        f_path = DATA_ROOT / f"{symbol}_funding_8h.csv"
        df_k = pd.read_csv(k_path)
        df_f = pd.read_csv(f_path) if f_path.exists() else pd.DataFrame(columns=["funding_time_ms", "funding_rate"])

        # Solo barras completas del bloque TF (evitar velas parciales al borde final/inicial)
        df_k["bucket_ms"] = (df_k["timestamp_ms"] // self.tf_ms) * self.tf_ms
        agg = df_k.groupby("bucket_ms", as_index=False).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            cnt=("close", "count"),
        )
        # Requerir vela completa (`cnt == tf_hours`)
        agg = agg[agg["cnt"] == self.tf_hours].rename(columns={"bucket_ms": "timestamp_ms"}).reset_index(drop=True)

        # Asignar cada settlement de funding real `ft` al bloque `[open, open + tf_ms)` que lo contiene
        # (Un funding en Binance a las 08:00:00.xxx UTC redondea al múltiplo exacto de 8h; usamos `(ft - 1) // tf_ms * tf_ms`
        # para imputarlo a la vela que cerraba en ese instante de liquidación 00:00, 08:00, 16:00).
        if len(df_f) > 0:
            # Redondeo de milisegundos de firma Binance (+1..15ms) hacia su hora exacta de settlement
            ft_round = ((df_f["funding_time_ms"] + 60_000) // 3_600_000) * 3_600_000
            # Atribuir el settlement a la vela `(open_ms, open_ms + tf_ms]` cuya frontera de cierre lo cruza
            f_bucket = ((ft_round - 1) // self.tf_ms) * self.tf_ms
            f_map = pd.DataFrame({"timestamp_ms": f_bucket, "rate": df_f["funding_rate"]}).groupby(
                "timestamp_ms", as_index=False
            )["rate"].sum().rename(columns={"rate": "funding_sum"})
            agg = agg.merge(f_map, on="timestamp_ms", how="left")
            agg["funding_sum"] = agg["funding_sum"].fillna(0.0)
        else:
            agg["funding_sum"] = 0.0

        return agg


# ==============================================================================
# 3. BIBLIOTECA MODULAR DE SEÑALES (<= 3 PARÁMETROS, CERO LOOK-AHEAD)
# ==============================================================================
def _compute_atr_ema(df: pd.DataFrame, period: int = 20) -> Tuple[pd.Series, pd.Series]:
    prev_c = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_c).abs(),
        (df["low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr, tr


def generate_strategy_arrays(
    grid: TimeframeMarketGrid,
    spec: Dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Dada una especificación `spec` de <= 3 parámetros, devuelve 6 matrices `(T, C)`
    calculadas ESTRICTAMENTE con datos conocidos antes de actuar:
      - `entry_dir[t, c]`   : `0` (nada), `+1` (abrir Long en `open[t]`), `-1` (abrir Short)
      - `init_sl[t, c]`     : Precio de Stop Loss inicial conocido al cierre `t-1`
      - `init_tp[t, c]`     : Precio Take Profit fijo (`np.nan` = sin techo, trailing libre)
      - `trail_long[t, c]`  : Nivel de trailing stop Long actualizado al cierre `t` (protege desde `t+1`)
      - `trail_short[t, c]` : Nivel de trailing stop Short actualizado al cierre `t` (protege desde `t+1`)
      - `exit_mask[t, c]`   : Bitmask de cierre en `open[t]` por señal de `t-1` (1=Long, 2=Short, 3=Ambos)
    """
    T, C = grid.T, grid.C
    entry_dir = np.zeros((T, C), dtype=np.int8)
    init_sl = np.full((T, C), np.nan, dtype=np.float64)
    init_tp = np.full((T, C), np.nan, dtype=np.float64)
    trail_long = np.full((T, C), np.nan, dtype=np.float64)
    trail_short = np.full((T, C), np.nan, dtype=np.float64)
    exit_mask = np.zeros((T, C), dtype=np.int8)

    fam = spec["family"]
    p = spec["params"]
    tf_h = grid.tf_hours

    # Pre-cálculo para estrategias cross-sectional o con filtro macro de BTC
    btc_idx = 0 if "BTCUSDT" in grid.symbols else None
    btc_above_ema200 = None
    if fam == "TSMOM_VOLTARGET" and p.get("btc_filter", False) and btc_idx is not None:
        df_b = grid.df_by_sym["BTCUSDT"]
        ema200 = df_b["close"].ewm(span=max(50, int(200 * 4 / tf_h)), adjust=False).mean().shift(1)
        b_ok = np.zeros(T, dtype=bool)
        rows_b = df_b["grid_row"].to_numpy()
        b_ok[rows_b] = (df_b["close"].shift(1) > ema200).fillna(False).to_numpy()
        btc_above_ema200 = b_ok

    if fam == "CROSS_SECTIONAL_MOMENTUM":
        # Estrategia relativa entre monedas: rankea por retorno / volatilidad al cierre t-1
        lookback = int(p["lookback"])
        top_k = int(p["top_k"])
        mode = p["mode"]  # "LONG_TOP" o "LONG_SHORT"
        rebal_bars = int(p.get("rebal_bars", max(1, 24 // tf_h)))
        sl_pct = float(p.get("sl_pct", 0.04))

        score_mat = np.full((T, C), np.nan, dtype=np.float64)
        prev_close_mat = np.full((T, C), np.nan, dtype=np.float64)
        for c, sym in enumerate(grid.symbols):
            df = grid.df_by_sym[sym]
            rows = df["grid_row"].to_numpy()
            ret_l = (df["close"] / df["close"].shift(lookback) - 1.0).shift(1)
            vol_l = df["close"].pct_change().rolling(lookback).std().shift(1) * math.sqrt(max(lookback, 1))
            # Penalizar funding acumulado reciente en Longs
            bars_3d = max(3, 72 // tf_h)
            fund_3d = df["funding_sum"].rolling(bars_3d).sum().shift(1)
            sc = (ret_l / vol_l.clip(lower=0.01)) - fund_3d * 10.0
            score_mat[rows, c] = sc.to_numpy(dtype=np.float64)
            prev_close_mat[rows, c] = df["close"].shift(1).to_numpy(dtype=np.float64)

        warmup = lookback + 5
        for t in range(warmup, T):
            if (t % rebal_bars) != 0:
                continue
            row_scores = score_mat[t]
            valid_c = np.where(grid.valid[t] & np.isfinite(row_scores) & np.isfinite(prev_close_mat[t]))[0]
            if len(valid_c) < max(4, top_k * 2):
                continue
            order = valid_c[np.argsort(row_scores[valid_c])]
            long_cs = order[-top_k:]
            short_cs = order[:top_k] if mode == "LONG_SHORT" else np.array([], dtype=int)

            exit_mask[t, valid_c] = 3  # Cierra posiciones previas al rebalancear
            for c in long_cs:
                if row_scores[c] > 0 or mode == "LONG_SHORT":
                    entry_dir[t, c] = 1
                    init_sl[t, c] = grid.open[t, c] * (1.0 - sl_pct)
            for c in short_cs:
                entry_dir[t, c] = -1
                init_sl[t, c] = grid.open[t, c] * (1.0 + sl_pct)

        return entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask

    # Familias por moneda individual (vectorizadas sin look-ahead)
    for c, sym in enumerate(grid.symbols):
        df = grid.df_by_sym[sym]
        rows = df["grid_row"].to_numpy()
        c_s = df["close"]
        h_s = df["high"]
        l_s = df["low"]
        f_s = df["funding_sum"]
        atr20, _ = _compute_atr_ema(df, 20)

        # Shift(1) estricto: todo lo observado ocurrió al cierre de `t-1` para ejecutar en `open[t]`
        c_prev = c_s.shift(1)
        atr_prev = atr20.shift(1)
        open_cur = df["open"]

        if fam in ("DONCHIAN_TREND", "DONCHIAN_FUNDING_FILTER"):
            n_in = int(p["n_in"])
            n_out = int(p["n_out"])
            allow_short = bool(p.get("allow_short", False))
            max_fund_8h = float(p.get("max_fund_8h", 1.0))

            u_in = h_s.shift(2).rolling(n_in).max()
            l_in = l_s.shift(2).rolling(n_in).min()
            l_out_prev = l_s.shift(1).rolling(n_out).min()
            h_out_prev = h_s.shift(1).rolling(n_out).max()
            l_out_eod = l_s.rolling(n_out).min()
            h_out_eod = h_s.rolling(n_out).max()

            bars_3d = max(1, 72 // tf_h)
            fund_8h_avg = (f_s.rolling(bars_3d).mean() * (8.0 / tf_h)).shift(1).fillna(0.0)

            long_sig = (c_prev > u_in) & (fund_8h_avg <= max_fund_8h)
            short_sig = (c_prev < l_in) & (fund_8h_avg >= -max_fund_8h) if allow_short else pd.Series(False, index=df.index)

            dir_arr = np.where(long_sig.fillna(False), 1, np.where(short_sig.fillna(False), -1, 0))
            sl_init_arr = np.where(dir_arr == 1, l_out_prev.to_numpy(), np.where(dir_arr == -1, h_out_prev.to_numpy(), np.nan))

            entry_dir[rows, c] = dir_arr
            init_sl[rows, c] = sl_init_arr
            trail_long[rows, c] = l_out_eod.to_numpy()
            if allow_short:
                trail_short[rows, c] = h_out_eod.to_numpy()

        elif fam == "KELTNER_VOL_TREND":
            ema_n = int(p["ema_n"])
            mult_in = float(p["mult_in"])
            atr_stop = float(p["atr_stop"])

            ema = c_s.ewm(span=ema_n, adjust=False, min_periods=ema_n).mean().shift(1)
            upper = ema + mult_in * atr_prev
            long_sig = (c_prev > upper)
            chand_stop_eod = h_s.rolling(max(10, ema_n // 2)).max() - atr_stop * atr20

            entry_dir[rows, c] = np.where(long_sig.fillna(False), 1, 0)
            init_sl[rows, c] = (open_cur - atr_stop * atr_prev).to_numpy()
            trail_long[rows, c] = chand_stop_eod.to_numpy()

        elif fam == "TSMOM_VOLTARGET":
            lb = int(p["lookback"])
            atr_stop = float(p["atr_stop"])
            allow_short = bool(p.get("allow_short", False))

            ret_lb = (c_s / c_s.shift(lb) - 1.0).shift(1)
            vol_lb = (c_s.pct_change().rolling(lb).std() * math.sqrt(max(lb, 1))).shift(1)
            z_mom = ret_lb / vol_lb.clip(lower=0.02)

            long_sig = z_mom > float(p.get("z_thr", 0.5))
            if btc_above_ema200 is not None:
                long_ok_grid = btc_above_ema200[rows]
                long_sig = long_sig & pd.Series(long_ok_grid, index=df.index)

            short_sig = (z_mom < -float(p.get("z_thr", 0.5))) if allow_short else pd.Series(False, index=df.index)
            dir_arr = np.where(long_sig.fillna(False), 1, np.where(short_sig.fillna(False), -1, 0))
            entry_dir[rows, c] = dir_arr
            init_sl[rows, c] = np.where(
                dir_arr == 1, (open_cur - atr_stop * atr_prev).to_numpy(),
                np.where(dir_arr == -1, (open_cur + atr_stop * atr_prev).to_numpy(), np.nan),
            )
            trail_long[rows, c] = (h_s.rolling(20).max() - atr_stop * atr20).to_numpy()
            if allow_short:
                trail_short[rows, c] = (l_s.rolling(20).min() + atr_stop * atr20).to_numpy()
                m_exit = np.where(z_mom.fillna(0.0) < -0.05, 1, np.where(z_mom.fillna(0.0) > 0.05, 2, 0))
                exit_mask[rows, c] = m_exit.astype(np.int8)

        elif fam == "FUNDING_CONTRARIAN_REV":
            z_thr = float(p["z_thr"])
            sl_atr = float(p["sl_atr"])
            tp_atr = float(p["tp_atr"])

            bars_24h = max(1, 24 // tf_h)
            bars_30d = max(10, 720 // tf_h)
            f_24h = (f_s.rolling(bars_24h).mean() * (8.0 / tf_h)).shift(1)
            f_mean = f_24h.rolling(bars_30d).mean()
            f_std = f_24h.rolling(bars_30d).std().clip(lower=0.00005)
            f_z = (f_24h - f_mean) / f_std

            ema_fast = c_s.ewm(span=max(6, 24 // tf_h), adjust=False).mean().shift(1)
            bull_turn = c_prev > df["open"].shift(1)
            bear_turn = c_prev < df["open"].shift(1)

            long_sig = (f_z < -z_thr) & (f_24h < -0.00008) & bull_turn & (c_prev < ema_fast)
            short_sig = (f_z > z_thr) & (f_24h > 0.00025) & bear_turn & (c_prev > ema_fast)

            dir_arr = np.where(long_sig.fillna(False), 1, np.where(short_sig.fillna(False), -1, 0))
            entry_dir[rows, c] = dir_arr
            init_sl[rows, c] = np.where(
                dir_arr == 1, (open_cur - sl_atr * atr_prev).to_numpy(),
                np.where(dir_arr == -1, (open_cur + sl_atr * atr_prev).to_numpy(), np.nan),
            )
            init_tp[rows, c] = np.where(
                dir_arr == 1, (open_cur + tp_atr * atr_prev).to_numpy(),
                np.where(dir_arr == -1, (open_cur - tp_atr * atr_prev).to_numpy(), np.nan),
            )

        elif fam == "OVERSOLD_PANIC_BOUNCE":
            drop_atr = float(p["drop_atr"])
            sl_atr = float(p["sl_atr"])
            ema_exit_n = int(p.get("ema_n", 20))

            ema_n = c_s.ewm(span=ema_exit_n, adjust=False, min_periods=ema_exit_n).mean().shift(1)
            dist_atr = (ema_n - c_prev) / atr_prev.clip(lower=1e-8)
            confirm_up = c_prev > df["open"].shift(1)
            long_sig = (dist_atr >= drop_atr) & confirm_up & (f_s.shift(1) <= 0.0002)

            entry_dir[rows, c] = np.where(long_sig.fillna(False), 1, 0)
            init_sl[rows, c] = (open_cur - sl_atr * atr_prev).to_numpy()
            init_tp[rows, c] = ema_n.to_numpy()

        elif fam == "VOL_SQUEEZE_BREAKOUT":
            n_in = int(p["n_in"])
            n_out = int(p["n_out"])
            comp_ratio = float(p["comp_ratio"])
            allow_short = bool(p.get("allow_short", True))

            atr_pct = (atr20 / c_s.clip(lower=1e-8)).shift(1)
            bars_60d = max(30, int(1440 / tf_h))
            med_vol = atr_pct.rolling(bars_60d, min_periods=20).median()
            is_compressed = atr_pct <= (comp_ratio * med_vol)

            u_in = h_s.shift(2).rolling(n_in).max()
            l_in = l_s.shift(2).rolling(n_in).min()
            l_out_prev = l_s.shift(1).rolling(n_out).min()
            h_out_prev = h_s.shift(1).rolling(n_out).max()

            long_sig = (c_prev > u_in) & is_compressed
            short_sig = ((c_prev < l_in) & is_compressed) if allow_short else pd.Series(False, index=df.index)
            dir_arr = np.where(long_sig.fillna(False), 1, np.where(short_sig.fillna(False), -1, 0))

            entry_dir[rows, c] = dir_arr
            init_sl[rows, c] = np.where(dir_arr == 1, l_out_prev.to_numpy(), np.where(dir_arr == -1, h_out_prev.to_numpy(), np.nan))
            trail_long[rows, c] = l_s.rolling(n_out).min().to_numpy()
            if allow_short:
                trail_short[rows, c] = h_s.rolling(n_out).max().to_numpy()

        elif fam == "SHORT_CROWDED_LAGGARD":
            n_in = int(p["n_in"])
            n_out = int(p["n_out"])
            min_f_8h = float(p["min_f_8h"])

            l_in = l_s.shift(2).rolling(n_in).min()
            h_out_prev = h_s.shift(1).rolling(n_out).max()
            bars_24h = max(1, 24 // tf_h)
            fund_8h_avg = (f_s.rolling(bars_24h).mean() * (8.0 / tf_h)).shift(1).fillna(0.0)

            short_sig = (c_prev < l_in) & (fund_8h_avg >= min_f_8h)
            entry_dir[rows, c] = np.where(short_sig.fillna(False), -1, 0)
            init_sl[rows, c] = np.where(short_sig.fillna(False), h_out_prev.to_numpy(), np.nan)
            trail_short[rows, c] = h_s.rolling(n_out).max().to_numpy()

        elif fam == "TREND_PLUS_PANIC_ORTHOGONAL":
            # Manga A: Tendencia Donchian L/S con freno de funding extremo
            n_in = int(p["n_in"])
            n_out = int(p["n_out"])
            drop_atr = float(p["drop_atr"])

            u_in = h_s.shift(2).rolling(n_in).max()
            l_in = l_s.shift(2).rolling(n_in).min()
            l_out_prev = l_s.shift(1).rolling(n_out).min()
            h_out_prev = h_s.shift(1).rolling(n_out).max()
            bars_3d = max(1, 72 // tf_h)
            fund_8h_avg = (f_s.rolling(bars_3d).mean() * (8.0 / tf_h)).shift(1).fillna(0.0)

            t_long = (c_prev > u_in) & (fund_8h_avg <= 0.00025)
            t_short = (c_prev < l_in) & (fund_8h_avg >= -0.00025)

            # Manga B (ortogonal): Rebote en capitulación violenta hacia EMA20
            ema20 = c_s.ewm(span=20, adjust=False, min_periods=20).mean().shift(1)
            dist_atr = (ema20 - c_prev) / atr_prev.clip(lower=1e-8)
            panic_long = (dist_atr >= drop_atr) & (c_prev > df["open"].shift(1)) & (~t_short) & (~t_long)

            dir_arr = np.where(t_long.fillna(False), 1, np.where(t_short.fillna(False), -1, np.where(panic_long.fillna(False), 1, 0)))
            sl_arr = np.where(
                t_long.fillna(False), l_out_prev.to_numpy(),
                np.where(t_short.fillna(False), h_out_prev.to_numpy(),
                         np.where(panic_long.fillna(False), (open_cur - 1.8 * atr_prev).to_numpy(), np.nan)),
            )
            tp_arr = np.where(panic_long.fillna(False), ema20.to_numpy(), np.nan)

            entry_dir[rows, c] = dir_arr
            init_sl[rows, c] = sl_arr
            init_tp[rows, c] = tp_arr
            trail_long[rows, c] = l_s.rolling(n_out).min().to_numpy()
            trail_short[rows, c] = h_s.rolling(n_out).max().to_numpy()

    return entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask


# ==============================================================================
# 4. SIMULADOR DE CARTERA SINCRONIZADO, MTM DIARIO Y ZERO-COMPPOUNDING
# ==============================================================================
def simulate_portfolio_window(
    grid: TimeframeMarketGrid,
    entry_dir: np.ndarray,
    init_sl: np.ndarray,
    init_tp: np.ndarray,
    trail_long: np.ndarray,
    trail_short: np.ndarray,
    exit_mask: np.ndarray,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    fee_side: float = FEE_SLIP_BASE_SIDE,
    max_hold_bars: Optional[int] = None,
) -> Dict:
    """
    Simulador realista barra a barra:
      - Si `start_ms` / `end_ms` están definidos, purga cualquier entrada fuera de ese
        rango y cierra cualquier posición abierta al llegar a `end_ms` (aislamiento estricto).
      - Registra retornos **Mark-to-Market diarios** sobre `CAPITAL_BASE_USD = $780`
        para calcular Sharpe, MaxDD, Lo-DSR y Block Bootstrap sin ocultar drawdowns.
    """
    ts = grid.ts_ms
    t0 = int(np.searchsorted(ts, start_ms, side="left")) if start_ms is not None else 0
    t1 = int(np.searchsorted(ts, end_ms, side="left")) if end_ms is not None else grid.T
    if t1 <= t0 + 5:
        return {"ok": False, "n_trades": 0, "net_pnl": 0.0, "daily_ret": np.zeros(0)}

    C = grid.C
    pos_dir = np.zeros(C, dtype=np.int8)
    pos_qty = np.zeros(C, dtype=np.float64)
    pos_entry = np.zeros(C, dtype=np.float64)
    pos_sl = np.zeros(C, dtype=np.float64)
    pos_tp = np.full(C, np.nan, dtype=np.float64)
    pos_open_bar = np.zeros(C, dtype=np.int64)
    pos_fund_acc = np.zeros(C, dtype=np.float64)
    pos_fee_in = np.zeros(C, dtype=np.float64)

    realized_cum = 0.0
    trades_pnl: List[float] = []
    coin_pnl = np.zeros(C, dtype=np.float64)
    coin_trades = np.zeros(C, dtype=np.int64)
    total_funding_pnl = 0.0
    total_fees_pnl = 0.0
    long_trades = 0
    short_trades = 0
    hold_bars_list: List[int] = []

    day_slice = grid.day_ordinals[t0:t1]
    u_days, day_inv = np.unique(day_slice, return_inverse=True)
    n_days = len(u_days)
    equity_day_end = np.full(n_days, CAPITAL_BASE_USD, dtype=np.float64)

    max_port_notional = CAPITAL_BASE_USD * MAX_LEVERAGE_PORT

    def _close_pos(c_idx: int, exit_px: float, reason_force: bool = False) -> None:
        nonlocal realized_cum, total_funding_pnl, total_fees_pnl
        d = int(pos_dir[c_idx])
        qty = float(pos_qty[c_idx])
        epx = float(pos_entry[c_idx])
        gross = d * qty * (exit_px - epx)
        fee_out = qty * exit_px * fee_side
        f_net = float(pos_fund_acc[c_idx])
        f_in = float(pos_fee_in[c_idx])
        net = gross - f_in - fee_out + f_net

        realized_cum += net
        trades_pnl.append(net)
        coin_pnl[c_idx] += net
        coin_trades[c_idx] += 1
        total_funding_pnl += f_net
        total_fees_pnl += (f_in + fee_out)

        pos_dir[c_idx] = 0
        pos_qty[c_idx] = 0.0
        pos_entry[c_idx] = 0.0
        pos_sl[c_idx] = 0.0
        pos_tp[c_idx] = np.nan
        pos_fund_acc[c_idx] = 0.0
        pos_fee_in[c_idx] = 0.0

    for t in range(t0, t1):
        # 1. Gestión de posiciones YA abiertas en la barra t (prioridad pesimista SL -> TP -> Señal/Tiempo)
        for c in range(C):
            if pos_dir[c] == 0 or not grid.valid[t, c]:
                continue
            d = int(pos_dir[c])
            o_px = grid.open[t, c]
            h_px = grid.high[t, c]
            l_px = grid.low[t, c]
            sl = pos_sl[c]
            tp = pos_tp[c]

            closed_here = False
            # Gap de apertura o salida por señal en open[t]
            if d == 1 and o_px <= sl:
                _close_pos(c, o_px)
                closed_here = True
            elif d == -1 and o_px >= sl:
                _close_pos(c, o_px)
                closed_here = True
            elif (exit_mask[t, c] & (1 if d == 1 else 2)) != 0:
                _close_pos(c, o_px)
                closed_here = True
            elif max_hold_bars is not None and (t - pos_open_bar[c]) >= max_hold_bars:
                _close_pos(c, o_px)
                closed_here = True
            else:
                # Chequeo intrabar SL PRIMERO (si SL y TP tocan en misma vela, gana SL)
                if d == 1:
                    if l_px <= sl:
                        _close_pos(c, sl)
                        closed_here = True
                    elif np.isfinite(tp) and h_px >= tp:
                        _close_pos(c, tp)
                        closed_here = True
                else:
                    if h_px >= sl:
                        _close_pos(c, sl)
                        closed_here = True
                    elif np.isfinite(tp) and l_px <= tp:
                        _close_pos(c, tp)
                        closed_here = True

            if not closed_here:
                # Posición sigue viva al cierre de `t`: aplicar funding real y actualizar trailing solo en mangas sin TP fijo
                notional_mtm = pos_qty[c] * grid.close[t, c]
                f_rate = grid.funding[t, c]
                # Long (+1) paga si f_rate > 0; Short (-1) cobra si f_rate > 0
                pos_fund_acc[c] += (-d * notional_mtm * f_rate)

                if not np.isfinite(pos_tp[c]):
                    cand_sl = trail_long[t, c] if d == 1 else trail_short[t, c]
                    if np.isfinite(cand_sl):
                        if d == 1 and cand_sl > pos_sl[c] and cand_sl < grid.close[t, c] * 0.997:
                            pos_sl[c] = cand_sl
                        elif d == -1 and cand_sl < pos_sl[c] and cand_sl > grid.close[t, c] * 1.003:
                            pos_sl[c] = cand_sl

        # 2. Nuevas entradas en `open[t]` (salvo en la última barra de corte t1-1 para purga limpia)
        if t < t1 - 1:
            open_cnt = int(np.count_nonzero(pos_dir))
            cur_notional = float(np.sum(pos_qty * np.where(np.isfinite(grid.open[t]), grid.open[t], pos_entry)))
            for c in range(C):
                sig_d = int(entry_dir[t, c])
                if sig_d == 0 or pos_dir[c] != 0 or not grid.valid[t, c]:
                    continue
                if open_cnt >= MAX_CONCURRENT_POS:
                    break
                epx = grid.open[t, c]
                raw_sl = init_sl[t, c]
                if not (np.isfinite(epx) and epx > 0 and np.isfinite(raw_sl) and raw_sl > 0):
                    continue

                if sig_d == 1:
                    sl_px = min(raw_sl, epx * 0.985)
                    sl_pct = max(0.015, (epx - sl_px) / epx)
                else:
                    sl_px = max(raw_sl, epx * 1.015)
                    sl_pct = max(0.015, (sl_px - epx) / epx)

                notional = min(RISK_USD_FIXED / sl_pct, MAX_NOTIONAL_COIN)
                if notional < MIN_NOTIONAL_HL or (cur_notional + notional) > max_port_notional:
                    continue

                qty = notional / epx
                tp_px = init_tp[t, c] if np.isfinite(init_tp[t, c]) else np.nan
                if np.isfinite(tp_px):
                    if sig_d == 1 and tp_px <= epx * 1.005:
                        continue
                    if sig_d == -1 and tp_px >= epx * 0.995:
                        continue

                fee_in = notional * fee_side
                open_cnt += 1
                cur_notional += notional
                if sig_d == 1:
                    long_trades += 1
                else:
                    short_trades += 1
                hold_bars_list.append(t)

                # Chequeo inmediato de la vela de entrada `t` (orden SL -> TP)
                h_px, l_px = grid.high[t, c], grid.low[t, c]
                exit_immediate = None
                if sig_d == 1:
                    if l_px <= sl_px:
                        exit_immediate = sl_px
                    elif np.isfinite(tp_px) and h_px >= tp_px:
                        exit_immediate = tp_px
                else:
                    if h_px >= sl_px:
                        exit_immediate = sl_px
                    elif np.isfinite(tp_px) and l_px <= tp_px:
                        exit_immediate = tp_px

                if exit_immediate is not None:
                    gross = sig_d * qty * (exit_immediate - epx)
                    fee_out = qty * exit_immediate * fee_side
                    net = gross - fee_in - fee_out
                    realized_cum += net
                    trades_pnl.append(net)
                    coin_pnl[c] += net
                    coin_trades[c] += 1
                    total_fees_pnl += (fee_in + fee_out)
                    open_cnt -= 1
                    cur_notional -= notional
                else:
                    pos_dir[c] = sig_d
                    pos_qty[c] = qty
                    pos_entry[c] = epx
                    pos_sl[c] = sl_px
                    pos_tp[c] = tp_px
                    pos_open_bar[c] = t
                    pos_fee_in[c] = fee_in
                    pos_fund_acc[c] = (-sig_d * qty * grid.close[t, c] * grid.funding[t, c])

        # 3. Cierre forzoso al límite de ventana `t1 - 1` (purga estricta de fronteras IS/OOS/Semestres)
        if t == t1 - 1:
            for c in range(C):
                if pos_dir[c] != 0 and np.isfinite(grid.close[t, c]):
                    _close_pos(c, grid.close[t, c], reason_force=True)

        # 4. Equidad Mark-to-Market al cierre de la barra `t` (actualiza valor del día UTC)
        unrealized = 0.0
        for c in range(C):
            if pos_dir[c] != 0 and np.isfinite(grid.close[t, c]):
                c_px = grid.close[t, c]
                unrealized += (
                    pos_dir[c] * pos_qty[c] * (c_px - pos_entry[c])
                    - pos_fee_in[c]
                    - (pos_qty[c] * c_px * fee_side)
                    + pos_fund_acc[c]
                )
        equity_day_end[day_inv[t - t0]] = CAPITAL_BASE_USD + realized_cum + unrealized

    # Retornos diarios MTM exactos (fijos sobre CAPITAL_BASE_USD = $780)
    prev_eq = np.empty_like(equity_day_end)
    prev_eq[0] = CAPITAL_BASE_USD
    prev_eq[1:] = equity_day_end[:-1]
    daily_ret = (equity_day_end - prev_eq) / CAPITAL_BASE_USD

    eq_curve = equity_day_end
    peak = np.maximum.accumulate(np.insert(eq_curve, 0, CAPITAL_BASE_USD))[1:]
    dd_pct = float(np.min((eq_curve - peak) / CAPITAL_BASE_USD * 100.0)) if len(eq_curve) else 0.0

    n_tr = len(trades_pnl)
    arr_tr = np.array(trades_pnl, dtype=np.float64)
    wins = float(np.sum(arr_tr[arr_tr > 0])) if n_tr else 0.0
    losses = float(abs(np.sum(arr_tr[arr_tr < 0]))) if n_tr else 0.0
    pf = wins / losses if losses > 1e-9 else (9.99 if wins > 0 else 0.0)
    win_rate = float(np.mean(arr_tr > 0) * 100.0) if n_tr else 0.0

    std_d = float(np.std(daily_ret, ddof=1)) if n_days > 2 else 0.0
    mean_d = float(np.mean(daily_ret)) if n_days > 0 else 0.0
    sr_daily = (mean_d / std_d) if std_d > 1e-12 else 0.0
    sr_ann = sr_daily * math.sqrt(365.0)

    # Chequeo de diversificación por monedas
    active_coins = int(np.sum(coin_trades > 0))
    pos_coins = int(np.sum(coin_pnl > 0))
    max_coin_share = float(np.max(coin_pnl) / max(realized_cum, 1e-9)) if realized_cum > 0 else 1.0

    return {
        "ok": True,
        "n_trades": n_tr,
        "long_trades": long_trades,
        "short_trades": short_trades,
        "win_rate": round(win_rate, 2),
        "net_pnl": round(realized_cum, 2),
        "pf": round(min(pf, 9.99), 3),
        "max_dd_pct": round(dd_pct, 2),
        "funding_pnl": round(total_funding_pnl, 2),
        "fees_pnl": round(-total_fees_pnl, 2),
        "sr_daily": sr_daily,
        "sr_ann": round(sr_ann, 3),
        "n_days": n_days,
        "daily_ret": daily_ret,
        "coin_pnl": {grid.symbols[i]: round(float(coin_pnl[i]), 2) for i in range(C)},
        "active_coins": active_coins,
        "pos_coins": pos_coins,
        "max_coin_share": round(max_coin_share, 3),
    }


# ==============================================================================
# 5. ESTADÍSTICA ANTI-OVERFITTING REAL: LO-2002 DSR, BLOCK BOOTSTRAP Y PLACEBO
# ==============================================================================
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    pl, ph = 0.02425, 1.0 - 0.02425
    if p < pl:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= ph:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def compute_lo_adjusted_dsr(daily_ret: np.ndarray, all_trial_srs: List[float], n_global_trials: int) -> Dict:
    """
    Deflated Sharpe Ratio (Bailey & López de Prado 2014) con ajuste Newey-West / Lo (2002)
    por autocorrelación en retornos diarios y penalización estricta por `N_acumulado` histórico.
    """
    T = len(daily_ret)
    if T < 60:
        return {"dsr": 0.0, "sr_daily": 0.0, "sr_0": 0.0, "t_eff": float(T), "lrv_factor": 1.0}

    std_d = float(np.std(daily_ret, ddof=1))
    if std_d <= 1e-12:
        return {"dsr": 0.0, "sr_daily": 0.0, "sr_0": 0.0, "t_eff": float(T), "lrv_factor": 1.0}

    mean_d = float(np.mean(daily_ret))
    sr_obs = mean_d / std_d
    x = daily_ret - mean_d
    var0 = float(np.mean(x * x))

    # Corrección Lo (2002) por autocorrelación (evita inflar z-score en tendencias autocorrelacionadas)
    q = min(14, max(2, int(T ** (1.0 / 3.0))))
    acf_sum = 0.0
    if var0 > 1e-18:
        for k in range(1, q + 1):
            cov_k = float(np.mean(x[:-k] * x[k:]))
            rho_k = cov_k / var0
            acf_sum += (1.0 - k / (q + 1.0)) * rho_k
    lrv_factor = max(1.0, 1.0 + 2.0 * acf_sum)
    t_eff = max(15.0, float(T) / lrv_factor)

    # Skewness y Kurtosis reales sobre retornos diarios
    z_x = x / std_d
    skew = float(np.mean(z_x ** 3))
    kurt = float(np.mean(z_x ** 4))

    # Varianza entre los Sharpe diarios históricos vs varianza nula teórica 1/T_eff
    n_trials = max(2, int(n_global_trials), len(all_trial_srs))
    emp_var = float(np.var(all_trial_srs, ddof=1)) if len(all_trial_srs) >= 2 else (1.0 / t_eff)
    v_sr_emp = max(emp_var, 1.0 / t_eff)
    v_sr_null = 1.0 / t_eff

    gamma_em = 0.5772156649
    e_max_z = (1.0 - gamma_em) * _norm_ppf(1.0 - 1.0 / n_trials) + gamma_em * _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    sr_0_emp = math.sqrt(v_sr_emp) * max(0.0, e_max_z)
    sr_0_null = math.sqrt(v_sr_null) * max(0.0, e_max_z)

    denom_inner = max(1e-9, 1.0 - skew * sr_obs + ((kurt - 1.0) / 4.0) * (sr_obs ** 2))
    denom_sqrt = math.sqrt(denom_inner)
    root_t = math.sqrt(max(t_eff - 1.0, 1.0))

    z_dsr_emp = ((sr_obs - sr_0_emp) * root_t) / denom_sqrt
    z_dsr_null = ((sr_obs - sr_0_null) * root_t) / denom_sqrt
    t_stat_lo = (sr_obs * root_t) / denom_sqrt

    return {
        "dsr": round(_norm_cdf(z_dsr_emp), 4),
        "dsr_null": round(_norm_cdf(z_dsr_null), 4),
        "t_stat_lo": round(t_stat_lo, 2),
        "p_single_lo": round(1.0 - _norm_cdf(t_stat_lo), 4),
        "sr_daily": round(sr_obs, 4),
        "sr_0": round(sr_0_emp, 4),
        "sr_0_null": round(sr_0_null, 4),
        "t_eff": round(t_eff, 1),
        "lrv_factor": round(lrv_factor, 2),
    }


def stationary_block_bootstrap_p(daily_ret: np.ndarray, n_boot: int = 800, mean_block: int = 10, seed: int = 42) -> Dict:
    """
    Stationary Block Bootstrap (Politis & Romano 1994):
    Preserva la estructura de bloques temporales y clustering de volatilidad reales.
    Devuelve `p_boot` (fracción de remuestreos <= 0) y percentil 5 del Sharpe anualizado.
    """
    T = len(daily_ret)
    if T < 60 or float(np.std(daily_ret)) <= 1e-12:
        return {"p_boot": 1.0, "sr_ann_p05": -9.9}

    rng = np.random.default_rng(seed)
    p_jump = 1.0 / max(2, mean_block)
    means = np.empty(n_boot, dtype=np.float64)
    srs_ann = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = np.empty(T, dtype=np.int64)
        cur = int(rng.integers(0, T))
        u_arr = rng.random(T)
        jump_targets = rng.integers(0, T, size=T)
        for i in range(T):
            idx[i] = cur
            if u_arr[i] < p_jump:
                cur = int(jump_targets[i])
            else:
                cur = (cur + 1) % T
        sample = daily_ret[idx]
        m = float(np.mean(sample))
        s = float(np.std(sample, ddof=1))
        means[b] = m
        srs_ann[b] = (m / s * math.sqrt(365.0)) if s > 1e-12 else 0.0

    return {
        "p_boot": round(float(np.mean(means <= 0.0)), 4),
        "sr_ann_p05": round(float(np.percentile(srs_ann, 5)), 3),
    }


def run_random_entry_placebo(
    grid: TimeframeMarketGrid,
    target_sim: Dict,
    start_ms: int,
    end_ms: int,
    n_placebos: int = 80,
    seed: int = 123,
) -> float:
    """
    Placebo Anti-Beta:
    Genera `n_placebos` estrategias aleatorias con EXACTAMENTE la misma tasa de señales
    Long/Short del candidato, mismo tamaño por riesgo, comisiones y funding real, y
    calcula qué percentil de estos placebos supera el candidato.
    """
    n_tr = target_sim["n_trades"]
    if n_tr < 10:
        return 0.0

    t0 = int(np.searchsorted(grid.ts_ms, start_ms, side="left"))
    t1 = int(np.searchsorted(grid.ts_ms, end_ms, side="left"))
    valid_cells = np.argwhere(grid.valid[t0:t1 - 1])
    if len(valid_cells) < n_tr:
        return 0.0

    n_long = target_sim["long_trades"]
    n_short = target_sim["short_trades"]
    rng = np.random.default_rng(seed)
    placebo_pnls = []
    # Salida trailing/fija comparable (~2.5x stop = ~5% y 3% SL por defecto)
    empty_trail = np.full((grid.T, grid.C), np.nan, dtype=np.float64)
    empty_exit = np.zeros((grid.T, grid.C), dtype=np.int8)
    avg_hold = max(4, min(40, int((t1 - t0) * 0.25 / max(1, n_tr // max(1, grid.C)))))

    for _ in range(n_placebos):
        e_dir = np.zeros((grid.T, grid.C), dtype=np.int8)
        e_sl = np.full((grid.T, grid.C), np.nan, dtype=np.float64)
        e_tp = np.full((grid.T, grid.C), np.nan, dtype=np.float64)

        picks = rng.choice(len(valid_cells), size=min(len(valid_cells), n_long + n_short), replace=False)
        for idx_i, p_idx in enumerate(picks):
            rt, rc = int(valid_cells[p_idx][0] + t0), int(valid_cells[p_idx][1])
            d = 1 if idx_i < n_long else -1
            op = grid.open[rt, rc]
            e_dir[rt, rc] = d
            e_sl[rt, rc] = op * (0.965 if d == 1 else 1.035)
            e_tp[rt, rc] = op * (1.080 if d == 1 else 0.920)

        sim_p = simulate_portfolio_window(
            grid, e_dir, e_sl, e_tp, empty_trail, empty_trail, empty_exit,
            start_ms=start_ms, end_ms=end_ms, max_hold_bars=avg_hold,
        )
        placebo_pnls.append(sim_p["net_pnl"])

    beat_ratio = float(np.mean(np.array(placebo_pnls) < target_sim["net_pnl"]) * 100.0)
    return round(beat_ratio, 1)


# ==============================================================================
# 6. BANCO ESTRUCTURADO DE HIPÓTESIS Y GENERADOR DE VECINOS PARA MESETA
# ==============================================================================
def build_initial_hypothesis_bank() -> List[Dict]:
    """
    Catálogo pre-registrado de hipótesis económicas de <= 3 parámetros.
    Incluye el núcleo vivo Donchian(90, 45) como línea base de control para ver
    bajo el microscopio cómo rinde realmente CON funding 8H real y hasta HOY.
    """
    bank = []

    def add(sid: str, fam: str, tf_h: int, uni: str, params: Dict, desc: str, is_control: bool = False):
        bank.append({
            "id": sid,
            "family": fam,
            "tf_h": tf_h,
            "universe": uni,
            "params": params,
            "desc": desc,
            "is_control": is_control,
        })

    # 1. Familia Donchian Trend (incluye Baseline Control vivo 90/45)
    for uni in ["CORE6", "LIQ9"]:
        for tf_h, pairs in [
            (4, [(60, 30), (90, 45), (120, 60), (144, 72)]),
            (8, [(45, 22), (60, 30), (72, 36)]),
            (12, [(30, 15), (45, 20), (60, 30)]),
            (24, [(20, 10), (30, 15), (40, 20)]),
        ]:
            for n_in, n_out in pairs:
                is_ctrl = (uni == "CORE6" and tf_h == 4 and n_in == 90 and n_out == 45)
                add(
                    f"DON_{uni}_{tf_h}H_{n_in}_{n_out}_L",
                    "DONCHIAN_TREND", tf_h, uni,
                    {"n_in": n_in, "n_out": n_out, "allow_short": False},
                    f"Donchian Long-Only ({n_in}/{n_out}) en {tf_h}H [{uni}]",
                    is_control=is_ctrl,
                )
        for tf_h, pairs in [(8, [(45, 22), (60, 30)]), (12, [(30, 15), (45, 20)]), (24, [(20, 10), (30, 15)])]:
            for n_in, n_out in pairs:
                add(
                    f"DON_{uni}_{tf_h}H_{n_in}_{n_out}_LS",
                    "DONCHIAN_TREND", tf_h, uni,
                    {"n_in": n_in, "n_out": n_out, "allow_short": True},
                    f"Donchian Long+Short ({n_in}/{n_out}) en {tf_h}H [{uni}]",
                )

    # 2. Familia Donchian Filtrado por Funding (evita euforia cara en Longs)
    for uni in ["CORE6", "LIQ9"]:
        for tf_h, (n_in, n_out) in [(4, (90, 45)), (8, (45, 22)), (12, (30, 15)), (24, (20, 10))]:
            for max_f_bps in [1.0, 1.5, 2.5]:
                add(
                    f"DFUND_{uni}_{tf_h}H_{n_in}_{n_out}_F{max_f_bps:.1f}",
                    "DONCHIAN_FUNDING_FILTER", tf_h, uni,
                    {"n_in": n_in, "n_out": n_out, "allow_short": False, "max_fund_8h": max_f_bps / 10000.0},
                    f"Donchian({n_in}/{n_out}) {tf_h}H con freno funding <={max_f_bps:.1f}bps/8h [{uni}]",
                )

    # 3. Familia Keltner Volatility-Adjusted Trend (Chandelier Stop)
    for uni in ["CORE6", "LIQ9"]:
        for tf_h in [4, 8, 12, 24]:
            for ema_n in [20, 40]:
                for mult_in, atr_s in [(1.5, 2.5), (2.0, 3.0)]:
                    add(
                        f"KELT_{uni}_{tf_h}H_E{ema_n}_M{mult_in}_S{atr_s}",
                        "KELTNER_VOL_TREND", tf_h, uni,
                        {"ema_n": ema_n, "mult_in": mult_in, "atr_stop": atr_s},
                        f"Keltner Breakout EMA({ema_n})+{mult_in}ATR, Chandelier {atr_s}ATR {tf_h}H [{uni}]",
                    )

    # 4. Familia TSMOM (Time-Series Momentum con Volatilidad + BTC Regime opcional)
    for uni in ["CORE6", "LIQ9"]:
        for tf_h, lbs in [(8, [30, 60, 90]), (12, [20, 40, 60]), (24, [15, 30, 45])]:
            for lb in lbs:
                add(
                    f"TSMOM_{uni}_{tf_h}H_L{lb}_BTC",
                    "TSMOM_VOLTARGET", tf_h, uni,
                    {"lookback": lb, "atr_stop": 3.0, "z_thr": 0.5, "btc_filter": True, "allow_short": False},
                    f"TSMOM Long LB={lb} + Filtro BTC>EMA200 en {tf_h}H [{uni}]",
                )
                add(
                    f"TSMOM_{uni}_{tf_h}H_L{lb}_LS",
                    "TSMOM_VOLTARGET", tf_h, uni,
                    {"lookback": lb, "atr_stop": 3.0, "z_thr": 0.6, "btc_filter": False, "allow_short": True},
                    f"TSMOM Long+Short LB={lb} en {tf_h}H [{uni}]",
                )

    # 5. Familia Funding Contrarian Reversal (cobra carry en extremos)
    for uni in ["CORE6", "LIQ9"]:
        for tf_h in [4, 8]:
            for z_t in [1.5, 2.0, 2.5]:
                for sl_a, tp_a in [(1.8, 3.6), (2.2, 4.4)]:
                    add(
                        f"FCONTRA_{uni}_{tf_h}H_Z{z_t}_SL{sl_a}_TP{tp_a}",
                        "FUNDING_CONTRARIAN_REV", tf_h, uni,
                        {"z_thr": z_t, "sl_atr": sl_a, "tp_atr": tp_a},
                        f"Funding Contrarian Z>{z_t}, SL={sl_a}ATR, TP={tp_a}ATR {tf_h}H [{uni}]",
                    )

    # 6. Familia Cross-Sectional Momentum (Líderes vs Rezagados)
    for uni in ["CORE6", "LIQ9"]:
        for tf_h, lbs in [(8, [21, 45]), (12, [14, 30]), (24, [10, 21, 35])]:
            for lb in lbs:
                for mode in ["LONG_TOP", "LONG_SHORT"]:
                    add(
                        f"XSEC_{uni}_{tf_h}H_L{lb}_{mode}",
                        "CROSS_SECTIONAL_MOMENTUM", tf_h, uni,
                        {"lookback": lb, "top_k": 2, "mode": mode, "rebal_bars": max(2, 48 // tf_h), "sl_pct": 0.045},
                        f"Cross-Sectional {mode} LB={lb} Top2 cada 48h en {tf_h}H [{uni}]",
                    )

    # 7. Familia Mean-Reversion Pánico / Capitulación
    for uni in ["CORE6", "LIQ9"]:
        for tf_h in [4, 8]:
            for drop_a in [2.5, 3.0, 3.5]:
                add(
                    f"PANIC_{uni}_{tf_h}H_D{drop_a}",
                    "OVERSOLD_PANIC_BOUNCE", tf_h, uni,
                    {"drop_atr": drop_a, "sl_atr": 1.8, "ema_n": 20},
                    f"Rebote Capitulación -{drop_a}ATR bajo EMA20 {tf_h}H [{uni}]",
                )

    # 8. Nuevas Hipótesis Ortogonales y Nativas de Perpetuos (4H L/S, Compresión Vol, Short Carry, Dual-Engine)
    for uni in ["CORE6", "LIQ9"]:
        for n_in, n_out in [(60, 30), (90, 45)]:
            add(
                f"DON_{uni}_4H_{n_in}_{n_out}_LS",
                "DONCHIAN_TREND", 4, uni,
                {"n_in": n_in, "n_out": n_out, "allow_short": True},
                f"Donchian Long+Short ({n_in}/{n_out}) en 4H [{uni}]",
            )
            add(
                f"DFUND_{uni}_4H_{n_in}_{n_out}_LS",
                "DONCHIAN_FUNDING_FILTER", 4, uni,
                {"n_in": n_in, "n_out": n_out, "allow_short": True, "max_fund_8h": 0.00025},
                f"Donchian L/S ({n_in}/{n_out}) con filtro funding +-2.5bps 4H [{uni}]",
            )
        add(
            f"DFUND_{uni}_8H_45_22_LS",
            "DONCHIAN_FUNDING_FILTER", 8, uni,
            {"n_in": 45, "n_out": 22, "allow_short": True, "max_fund_8h": 0.00025},
            f"Donchian L/S (45/22) con filtro funding +-2.5bps 8H [{uni}]",
        )
        # Compresión de Volatilidad antes de ruptura (ATR% <= ratio * mediana 60d)
        for tf_h, (n_in, n_out) in [(4, (60, 30)), (4, (90, 45)), (8, (45, 22))]:
            for cr in [1.05, 1.25]:
                add(
                    f"SQZ_{uni}_{tf_h}H_{n_in}_{n_out}_C{cr}",
                    "VOL_SQUEEZE_BREAKOUT", tf_h, uni,
                    {"n_in": n_in, "n_out": n_out, "comp_ratio": cr, "allow_short": True},
                    f"Squeeze Breakout Donchian({n_in}/{n_out}) L/S ATR%<={cr}x Med60d {tf_h}H [{uni}]",
                )
        # Short a rezagados alcistas sobreapalancados (cobra funding positivo)
        for tf_h, (n_in, n_out) in [(4, (60, 30)), (8, (30, 15))]:
            for mf in [1.0, 2.0]:
                add(
                    f"SHORTF_{uni}_{tf_h}H_{n_in}_{n_out}_F{mf}",
                    "SHORT_CROWDED_LAGGARD", tf_h, uni,
                    {"n_in": n_in, "n_out": n_out, "min_f_8h": mf / 10000.0},
                    f"Short Breakdown ({n_in}/{n_out}) cobrando funding >=+{mf}bps {tf_h}H [{uni}]",
                )
        # Cartera Dual-Sleeve Ortogonal (Tendencia L/S + Rebote Flash Crash EMA20)
        for tf_h, (n_in, n_out) in [(4, (90, 45)), (8, (45, 22))]:
            for da in [3.0, 3.5]:
                add(
                    f"DUAL_{uni}_{tf_h}H_{n_in}_{n_out}_P{da}",
                    "TREND_PLUS_PANIC_ORTHOGONAL", tf_h, uni,
                    {"n_in": n_in, "n_out": n_out, "drop_atr": da},
                    f"Dual Ortogonal Donchian({n_in}/{n_out}) LS + Rebote Panic -{da}ATR {tf_h}H [{uni}]",
                )

    return bank


def generate_neighbor_specs(spec: Dict) -> List[Dict]:
    """Genera perturbaciones ±15% alrededor de los parámetros clave para el test de Meseta."""
    fam = spec["family"]
    p = spec["params"]
    neighbors = []
    if fam in ("DONCHIAN_TREND", "DONCHIAN_FUNDING_FILTER", "VOL_SQUEEZE_BREAKOUT", "SHORT_CROWDED_LAGGARD", "TREND_PLUS_PANIC_ORTHOGONAL"):
        for dn in [0.85, 1.15]:
            np_p = dict(p)
            np_p["n_in"] = max(8, int(round(p["n_in"] * dn)))
            np_p["n_out"] = max(4, int(round(p["n_out"] * dn)))
            neighbors.append({**spec, "params": np_p})
        for dn in [0.85, 1.15]:
            np_p = dict(p)
            np_p["n_out"] = max(4, int(round(p["n_out"] * dn)))
            neighbors.append({**spec, "params": np_p})
    elif fam == "KELTNER_VOL_TREND":
        for dm in [0.85, 1.15]:
            np_p = dict(p)
            np_p["mult_in"] = round(p["mult_in"] * dm, 2)
            neighbors.append({**spec, "params": np_p})
            np_p2 = dict(p)
            np_p2["atr_stop"] = round(p["atr_stop"] * dm, 2)
            neighbors.append({**spec, "params": np_p2})
    elif fam in ("TSMOM_VOLTARGET", "CROSS_SECTIONAL_MOMENTUM"):
        for dm in [0.85, 1.15]:
            np_p = dict(p)
            np_p["lookback"] = max(5, int(round(p["lookback"] * dm)))
            neighbors.append({**spec, "params": np_p})
        for dm in [0.85, 1.15]:
            if "atr_stop" in p:
                np_p = dict(p)
                np_p["atr_stop"] = round(p["atr_stop"] * dm, 2)
                neighbors.append({**spec, "params": np_p})
            elif "sl_pct" in p:
                np_p = dict(p)
                np_p["sl_pct"] = round(p["sl_pct"] * dm, 4)
                neighbors.append({**spec, "params": np_p})
    elif fam == "FUNDING_CONTRARIAN_REV":
        for dm in [0.85, 1.15]:
            np_p = dict(p)
            np_p["z_thr"] = round(p["z_thr"] * dm, 2)
            neighbors.append({**spec, "params": np_p})
            np_p2 = dict(p)
            np_p2["sl_atr"] = round(p["sl_atr"] * dm, 2)
            neighbors.append({**spec, "params": np_p2})
    elif fam == "OVERSOLD_PANIC_BOUNCE":
        for dm in [0.85, 1.15]:
            np_p = dict(p)
            np_p["drop_atr"] = round(p["drop_atr"] * dm, 2)
            neighbors.append({**spec, "params": np_p})
            np_p2 = dict(p)
            np_p2["sl_atr"] = round(p["sl_atr"] * dm, 2)
            neighbors.append({**spec, "params": np_p2})
    return neighbors


# ==============================================================================
# 7. AUDITORÍA COMPLETA ("LOS TESTS DE VERDAD") SOBRE UNA CANDIDATA
# ==============================================================================
def _build_semesters_ms(last_ts_ms: int) -> List[Tuple[str, int, int]]:
    """Construye bloques semestrales purgados con 7 días (168h) de embargo entre cortes."""
    semesters = []
    cur = datetime(2020, 11, 1, 0, 0, tzinfo=timezone.utc)
    embargo_ms = EMBARGO_HOURS * 3600 * 1000
    while True:
        s_ms = int(cur.timestamp() * 1000)
        # Avanzar 6 meses exactos
        m = cur.month + 6
        y = cur.year + (m - 1) // 12
        m = ((m - 1) % 12) + 1
        nxt = datetime(y, m, 1, 0, 0, tzinfo=timezone.utc)
        e_ms = min(int(nxt.timestamp() * 1000), last_ts_ms + 1)
        if e_ms - s_ms < 45 * 86400 * 1000:
            break
        label = f"{cur.strftime('%y-%m')}->{nxt.strftime('%y-%m')}"
        # Dejar 7 días (168h) de embargo al inicio de cada bloque posterior al primero
        s_purged = s_ms if not semesters else (s_ms + embargo_ms)
        if s_purged < e_ms:
            semesters.append((label, s_purged, e_ms))
        cur = nxt
        if int(cur.timestamp() * 1000) >= last_ts_ms:
            break
    return semesters


def full_validation_battery(
    spec: Dict,
    grid: TimeframeMarketGrid,
    arrays: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    all_trial_srs: List[float],
    n_global_trials: int,
) -> Dict:
    """
    Somete una estrategia a TODOS los Tests de Verdad y devuelve un dict detallado
    indicando exactamente qué filtros superó y en cuáles falló.
    """
    entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask = arrays
    last_ms = int(grid.ts_ms[-1]) + 1

    sim_is = simulate_portfolio_window(grid, entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask, START_MS, IS_END_MS)
    sim_oos = simulate_portfolio_window(grid, entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask, OOS_START_MS, last_ms)
    sim_full = simulate_portfolio_window(grid, entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask, START_MS, last_ms)

    # 3 Eras independientes (2020-2022, 2022-2024, 2024-Hoy con embargo)
    era2_start = int(datetime(2022, 11, 8, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    sim_era1 = simulate_portfolio_window(grid, entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask, START_MS, IS_END_MS - (2 * 365 * 86400 * 1000))
    sim_era2 = simulate_portfolio_window(grid, entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask, era2_start, IS_END_MS)
    era1_pnl = sim_era1["net_pnl"]
    era2_pnl = sim_era2["net_pnl"]
    era3_pnl = sim_oos["net_pnl"]
    eras_pos = (era1_pnl > 0) and (era2_pnl > 0) and (era3_pnl > 0)

    # 12 Semestres Purgados
    sems = _build_semesters_ms(last_ms)
    sem_pnls = []
    for lbl, sm0, sm1 in sems:
        ss = simulate_portfolio_window(grid, entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask, sm0, sm1)
        sem_pnls.append((lbl, ss["net_pnl"]))
    sems_pos = sum(1 for _, v in sem_pnls if v > 0)
    sems_total = max(1, len(sem_pnls))

    # DSR con Lo (2002) sobre Full y OOS usando N_global histórico acumulado
    dsr_full = compute_lo_adjusted_dsr(sim_full["daily_ret"], all_trial_srs, n_global_trials)
    dsr_oos = compute_lo_adjusted_dsr(sim_oos["daily_ret"], all_trial_srs, n_global_trials)

    # Stationary Block Bootstrap sobre Full y OOS
    boot_full = stationary_block_bootstrap_p(sim_full["daily_ret"], n_boot=800, mean_block=10, seed=42)
    boot_oos = stationary_block_bootstrap_p(sim_oos["daily_ret"], n_boot=800, mean_block=10, seed=99)

    # Estrés Extremo de Comisiones (`0.24% RT`)
    sim_stress_full = simulate_portfolio_window(
        grid, entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask, START_MS, last_ms, fee_side=FEE_SLIP_STRESS_SIDE
    )
    sim_stress_oos = simulate_portfolio_window(
        grid, entry_dir, init_sl, init_tp, trail_long, trail_short, exit_mask, OOS_START_MS, last_ms, fee_side=FEE_SLIP_STRESS_SIDE
    )

    # Meseta Vecinal ±15%
    neighbors = generate_neighbor_specs(spec)
    neigh_pos = 0
    for nb in neighbors:
        nb_arr = generate_strategy_arrays(grid, nb)
        nb_full = simulate_portfolio_window(grid, *nb_arr, START_MS, last_ms)
        nb_oos = simulate_portfolio_window(grid, *nb_arr, OOS_START_MS, last_ms)
        if nb_full["net_pnl"] > 0 and nb_oos["net_pnl"] > 0:
            neigh_pos += 1
    plateau_ratio = (neigh_pos / len(neighbors)) if neighbors else 0.0

    # Placebo Anti-Beta (ejecutar siempre en Control Vivo y en candidatas que pasen todos los filtros previos)
    pre_ok = (
        sim_oos["n_trades"] >= MIN_OOS_TRADES
        and sim_oos["net_pnl"] > 0 and sim_oos["pf"] >= MIN_OOS_PF
        and sim_full["net_pnl"] > 0 and sim_full["pf"] >= MIN_GLOBAL_PF
        and sim_full["max_dd_pct"] >= MAX_DD_PCT and sim_oos["max_dd_pct"] >= MAX_DD_PCT
        and eras_pos and (sems_pos / sems_total) >= MIN_PURGED_SEMESTERS_RATIO
        and sim_stress_full["net_pnl"] > 0 and sim_stress_oos["net_pnl"] > 0
        and plateau_ratio >= MIN_PLATEAU_PASS_RATIO
    )
    run_placebo = bool(spec.get("is_control") or pre_ok)
    placebo_full = run_random_entry_placebo(grid, sim_full, START_MS, last_ms, n_placebos=35, seed=42) if run_placebo else -1.0
    placebo_oos = run_random_entry_placebo(grid, sim_oos, OOS_START_MS, last_ms, n_placebos=35, seed=77) if run_placebo else -1.0

    # Veredicto estricto de los Tests de Verdad
    fail_reasons = []
    if sim_oos["n_trades"] < MIN_OOS_TRADES:
        fail_reasons.append(f"OOS_TRADES({sim_oos['n_trades']}<{MIN_OOS_TRADES})")
    if sim_oos["net_pnl"] <= 0 or sim_oos["pf"] < MIN_OOS_PF:
        fail_reasons.append(f"OOS_EDGE(pnl={sim_oos['net_pnl']},pf={sim_oos['pf']})")
    if sim_full["net_pnl"] <= 0 or sim_full["pf"] < MIN_GLOBAL_PF:
        fail_reasons.append(f"FULL_EDGE(pnl={sim_full['net_pnl']},pf={sim_full['pf']})")
    if sim_full["max_dd_pct"] < MAX_DD_PCT or sim_oos["max_dd_pct"] < MAX_DD_PCT:
        fail_reasons.append(f"MAX_DD(full={sim_full['max_dd_pct']}%,oos={sim_oos['max_dd_pct']}%)")
    if dsr_full["dsr"] < MIN_DSR:
        fail_reasons.append(f"DSR_LO({dsr_full['dsr']}<{MIN_DSR})")
    if boot_full["p_boot"] >= MAX_BOOT_P:
        fail_reasons.append(f"BOOT_FULL(p={boot_full['p_boot']}>={MAX_BOOT_P})")
    if boot_oos["p_boot"] >= MAX_BOOT_P:
        fail_reasons.append(f"BOOT_OOS(p={boot_oos['p_boot']}>={MAX_BOOT_P})")
    if not eras_pos:
        fail_reasons.append(f"ERAS({era1_pnl:+.0f}/{era2_pnl:+.0f}/{era3_pnl:+.0f})")
    if (sems_pos / sems_total) < MIN_PURGED_SEMESTERS_RATIO:
        fail_reasons.append(f"SEMESTRES({sems_pos}/{sems_total})")
    if (sim_full["pos_coins"] / max(1, grid.C)) < MIN_COIN_WIN_RATIO or sim_full["max_coin_share"] > MAX_SINGLE_COIN_CONTRIB:
        fail_reasons.append(f"COINS({sim_full['pos_coins']}/{grid.C},max={sim_full['max_coin_share']:.0%})")
    if sim_stress_full["net_pnl"] <= 0 or sim_stress_oos["net_pnl"] <= 0:
        fail_reasons.append(f"STRESS_024(full={sim_stress_full['net_pnl']},oos={sim_stress_oos['net_pnl']})")
    if plateau_ratio < MIN_PLATEAU_PASS_RATIO:
        fail_reasons.append(f"MESETA({plateau_ratio:.0%}<{MIN_PLATEAU_PASS_RATIO:.0%})")
    if run_placebo and placebo_full < MIN_PLACEBO_PCT:
        fail_reasons.append(f"PLACEBO_ANTI_BETA({placebo_full:.0f}%<{MIN_PLACEBO_PCT:.0f}%)")

    status = "VALIDADA" if not fail_reasons else "RECHAZADA"

    def _clean(d: Dict) -> Dict:
        return {k: v for k, v in d.items() if k != "daily_ret"}

    return {
        "id": spec["id"],
        "family": spec["family"],
        "tf_h": spec["tf_h"],
        "universe": spec["universe"],
        "params": spec["params"],
        "desc": spec["desc"],
        "is_control": spec.get("is_control", False),
        "status": status,
        "fail_reasons": fail_reasons,
        "is": _clean(sim_is),
        "oos": _clean(sim_oos),
        "full": _clean(sim_full),
        "era_pnls": [round(era1_pnl, 2), round(era2_pnl, 2), round(era3_pnl, 2)],
        "semesters_pos": f"{sems_pos}/{sems_total}",
        "semester_pnls": sem_pnls,
        "dsr_full": dsr_full,
        "dsr_oos": dsr_oos,
        "boot_full": boot_full,
        "boot_oos": boot_oos,
        "stress_024_full": sim_stress_full["net_pnl"],
        "stress_024_oos": sim_stress_oos["net_pnl"],
        "plateau_ratio": round(plateau_ratio, 3),
        "placebo_full_pct": placebo_full,
        "placebo_oos_pct": placebo_oos,
    }


# ==============================================================================
# 8. ORQUESTADOR DE BÚSQUEDA CONTINUA, MUTACIÓN ACOTADA Y REPORTES MD/JSON
# ==============================================================================
def _spec_signature(spec: Dict) -> str:
    payload = {"family": spec["family"], "tf_h": spec["tf_h"], "universe": spec["universe"], "params": spec["params"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_ledger() -> Dict:
    if LEDGER_FILE.exists():
        try:
            data = json.loads(LEDGER_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "n_acumulado" in data:
                return data
        except Exception:
            pass
    return {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "n_acumulado": 0,
        "all_trial_srs": [],
        "evaluated": {},
        "cycles_completed": 0,
    }


def _generate_bounded_mutations(top_specs: List[Dict], evaluated_sigs: Dict, limit: int = 12) -> List[Dict]:
    """
    Genera mutaciones acotadas (siempre <= 3 parámetros) a partir de los mejores
    arquetipos In-Sample para ciclos daemon posteriores, respetando un tope estricto
    por ciclo para no destruir el DSR inflando N con ruido gratuito.
    """
    mutations = []
    for sp in top_specs:
        fam = sp["family"]
        p = sp["params"]
        cands = []
        if fam in ("DONCHIAN_TREND", "DONCHIAN_FUNDING_FILTER"):
            for d_in, d_out in [(-12, -6), (12, 6), (-18, 0), (18, 0), (0, -8), (0, 8)]:
                np_p = dict(p)
                np_p["n_in"] = max(10, int(p["n_in"]) + d_in)
                np_p["n_out"] = max(5, min(np_p["n_in"] - 2, int(p["n_out"]) + d_out))
                cands.append({**sp, "id": f"{sp['id']}_M{np_p['n_in']}_{np_p['n_out']}", "params": np_p, "is_control": False})
        elif fam == "KELTNER_VOL_TREND":
            for m_d, s_d in [(-0.25, 0.0), (0.25, 0.0), (0.0, -0.3), (0.0, 0.3)]:
                np_p = dict(p)
                np_p["mult_in"] = round(max(0.8, p["mult_in"] + m_d), 2)
                np_p["atr_stop"] = round(max(1.4, p["atr_stop"] + s_d), 2)
                cands.append({**sp, "id": f"{sp['id']}_M{np_p['mult_in']}_{np_p['atr_stop']}", "params": np_p, "is_control": False})
        elif fam == "TSMOM_VOLTARGET":
            for d_lb in [-8, 8, -15, 15]:
                np_p = dict(p)
                np_p["lookback"] = max(8, int(p["lookback"]) + d_lb)
                cands.append({**sp, "id": f"{sp['id']}_MLB{np_p['lookback']}", "params": np_p, "is_control": False})
        elif fam == "FUNDING_CONTRARIAN_REV":
            for dz in [-0.25, 0.25]:
                np_p = dict(p)
                np_p["z_thr"] = round(max(1.0, p["z_thr"] + dz), 2)
                cands.append({**sp, "id": f"{sp['id']}_MZ{np_p['z_thr']}", "params": np_p, "is_control": False})

        for cand in cands:
            sig = _spec_signature(cand)
            if sig not in evaluated_sigs:
                mutations.append(cand)
                if len(mutations) >= limit:
                    return mutations
    return mutations


def run_research_cycle(
    batch_new_mutations: int = 0,
    max_total_trials: int = 350,
    notify_tg: bool = False,
) -> Dict:
    """
    Ejecuta un ciclo completo honesto:
      1) Actualiza los datos reales perpetuos 1H + funding 8H hasta la última vela cerrada.
      2) Carga rejillas `CORE6` y `LIQ9` en 4H, 8H, 12H y 1D.
      3) Evalúa en In-Sample TODA hipótesis aún no probada del banco base (y hasta
         `batch_new_mutations` mutaciones acotadas en ciclos daemon si no se superó `max_total_trials`).
      4) Cada ensayo nuevo suma `+1` para siempre a `n_acumulado`.
      5) Re-evalúa con los nuevos datos de mercado de hoy el Control Vivo (`DONCHIAN_90_45_4H_L`)
         y las Top 12 candidatas por Sharpe/PnL In-Sample usando la batería COMPLETA de Tests de Verdad
         sobre el OOS Virgen (`2024-11-08 -> HOY`).
    """
    t_start = time.time()
    sync_info = sync_all_market_data(ALL_SYMBOLS)

    ledger = load_ledger()
    bank = build_initial_hypothesis_bank()
    evaluated = ledger["evaluated"]

    # Construir caché de rejillas por (universo, tf_h)
    grids: Dict[Tuple[str, int], TimeframeMarketGrid] = {}
    tfs_needed = sorted(list({sp["tf_h"] for sp in bank}))
    for uni_name, syms in [("CORE6", CORE_6), ("LIQ9", LIQUID_9_FULL6Y)]:
        for tf_h in tfs_needed:
            grids[(uni_name, tf_h)] = TimeframeMarketGrid(syms, tf_h)

    # Identificar pendientes del banco inicial + posibles mutaciones nuevas acotadas
    pending_specs = [sp for sp in bank if _spec_signature(sp) not in evaluated]

    if not pending_specs and batch_new_mutations > 0 and ledger["n_acumulado"] < max_total_trials:
        # Solo explorar mutaciones partiendo exclusivamente del ranking IN-SAMPLE (sin mirar OOS)
        top_is_entries = sorted(
            evaluated.values(),
            key=lambda x: x.get("is_sr_ann", -9.0) if x.get("is_net_pnl", -1) > 0 else -9.0,
            reverse=True,
        )[:6]
        top_specs = [
            {
                "id": e["id"],
                "family": e["family"],
                "tf_h": e["tf_h"],
                "universe": e["universe"],
                "params": e["params"],
                "desc": e["desc"],
            }
            for e in top_is_entries
        ]
        pending_specs = _generate_bounded_mutations(
            top_specs, evaluated, limit=min(batch_new_mutations, max_total_trials - ledger["n_acumulado"])
        )

    # Fase 1: Screening In-Sample puro de las nuevas hipótesis pendientes
    new_count = 0
    for sp in pending_specs:
        sig = _spec_signature(sp)
        g = grids[(sp["universe"], sp["tf_h"])]
        arrays = generate_strategy_arrays(g, sp)
        sim_is = simulate_portfolio_window(g, *arrays, START_MS, IS_END_MS)

        ledger["n_acumulado"] += 1
        ledger["all_trial_srs"].append(round(float(sim_is["sr_daily"]), 5))
        if len(ledger["all_trial_srs"]) > 5000:
            # Mantener máximo tamaño manejable preservando distribución
            ledger["all_trial_srs"] = ledger["all_trial_srs"][-5000:]

        evaluated[sig] = {
            "sig": sig,
            "id": sp["id"],
            "family": sp["family"],
            "tf_h": sp["tf_h"],
            "universe": sp["universe"],
            "params": sp["params"],
            "desc": sp["desc"],
            "is_control": sp.get("is_control", False),
            "is_trades": sim_is["n_trades"],
            "is_net_pnl": sim_is["net_pnl"],
            "is_pf": sim_is["pf"],
            "is_sr_ann": sim_is["sr_ann"],
            "is_sr_daily": round(float(sim_is["sr_daily"]), 5),
            "is_funding": sim_is["funding_pnl"],
        }
        new_count += 1

    ledger["cycles_completed"] += 1
    ledger["last_cycle_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # Fase 2: Seleccionar Control Vivo + Top 12 candidatas EXCLUSIVAMENTE por méritos In-Sample (cero snooping OOS)
    eligible_is = [
        v for v in evaluated.values()
        if (v["is_trades"] >= 45 and v["is_net_pnl"] > 0 and v["is_pf"] >= 1.15) or v.get("is_control")
    ]
    # Diversidad: máximo 3 mejores por familia en IS para no testar 12 clones del mismo parámetro en OOS
    by_fam: Dict[str, int] = {}
    audit_queue = []
    controls = [v for v in evaluated.values() if v.get("is_control")]
    for c_item in controls:
        audit_queue.append(c_item)

    for cand in sorted(eligible_is, key=lambda x: (x["is_sr_ann"], x["is_net_pnl"]), reverse=True):
        if cand.get("is_control"):
            continue
        f_key = f"{cand['family']}_{cand['universe']}"
        if by_fam.get(f_key, 0) >= 2:
            continue
        by_fam[f_key] = by_fam.get(f_key, 0) + 1
        audit_queue.append(cand)
        if len(audit_queue) >= 20:
            break

    # Ejecutar batería completa de Tests de Verdad con los datos actualizados hasta HOY
    audited_results = []
    for item in audit_queue:
        spec = {
            "id": item["id"],
            "family": item["family"],
            "tf_h": item["tf_h"],
            "universe": item["universe"],
            "params": item["params"],
            "desc": item["desc"],
            "is_control": item.get("is_control", False),
        }
        g = grids[(spec["universe"], spec["tf_h"])]
        arrays = generate_strategy_arrays(g, spec)
        res = full_validation_battery(spec, g, arrays, ledger["all_trial_srs"], ledger["n_acumulado"])
        audited_results.append(res)

    _write_json_atomic(LEDGER_FILE, ledger)
    validated_list = [r for r in audited_results if r["status"] == "VALIDADA"]

    summary_payload = {
        "generated_utc": ledger["last_cycle_utc"],
        "elapsed_sec": round(time.time() - t_start, 2),
        "n_acumulado_trials": ledger["n_acumulado"],
        "new_trials_this_cycle": new_count,
        "cycles_completed": ledger["cycles_completed"],
        "validated_count": len(validated_list),
        "audited_count": len(audited_results),
        "sync_summary": {s: {"bars_1h": v["bars_1h"], "range": v["range_utc"], "sha": v["sha256_k"]} for s, v in sync_info.items()},
        "audited": audited_results,
    }
    _write_json_atomic(VALIDATED_JSON, summary_payload)
    write_markdown_report(summary_payload, ledger)

    print("\n" + "=" * 120)
    print(f" RESULTADO CICLO REAL #{ledger['cycles_completed']} | Ensayos Acumulados N={ledger['n_acumulado']} (+{new_count} hoy) | Duración: {summary_payload['elapsed_sec']}s")
    print("=" * 120)
    print(f"{'ID Estrategia':34s} | {'IS $':>7s} | {'OOS $':>7s} | {'Full $':>7s} | {'Fund $':>7s} | {'PF_OOS':>6s} | {'DD':>6s} | {'t_Lo':>5s} | {'DSR_N':>5s} | {'DSR_E':>5s} | {'Bt_F':>6s} | {'Bt_O':>6s} | {'Plcb':>5s} | {'Estado'}")
    print("-" * 120)
    for r in audited_results:
        tag = f"{r['status']} ({len(r['fail_reasons'])} fallos)" if r["fail_reasons"] else "✅ VALIDADA"
        ctrl = "*" if r.get("is_control") else " "
        plcb_s = f"{r['placebo_full_pct']:4.0f}%" if r["placebo_full_pct"] >= 0 else "  N/A"
        print(
            f"{ctrl}{r['id'][:33]:33s} | {r['is']['net_pnl']:+7.1f} | {r['oos']['net_pnl']:+7.1f} | "
            f"{r['full']['net_pnl']:+7.1f} | {r['full']['funding_pnl']:+7.1f} | {r['oos']['pf']:6.2f} | "
            f"{r['full']['max_dd_pct']:5.1f}% | {r['dsr_full'].get('t_stat_lo', 0):5.2f} | "
            f"{r['dsr_full'].get('dsr_null', 0):5.3f} | {r['dsr_full']['dsr']:5.3f} | "
            f"{r['boot_full']['p_boot']:6.4f} | {r['boot_oos']['p_boot']:6.4f} | "
            f"{plcb_s} | {tag}"
        )
        if r["fail_reasons"]:
            print(f"    └─ Motivos de rechazo: {', '.join(r['fail_reasons'])}")

    if notify_tg and validated_list:
        _notify_telegram_if_configured(validated_list, ledger["n_acumulado"])

    return summary_payload


def write_markdown_report(summary: Dict, ledger: Dict) -> None:
    lines = [
        f"# 🔬 AUDITORÍA Y BÚSQUEDA REAL DE ESTRATEGIAS (`{summary['generated_utc']}`)\n",
        f"- **Ensayos Históricos Acumulados (`N_acumulado` para DSR):** **`{summary['n_acumulado_trials']}`** (ciclo `#{summary['cycles_completed']}`, `+{summary['new_trials_this_cycle']}` ensayos nuevos en este ciclo)",
        f"- **Datos Reales Binance Futures Perp + Funding 8H Real:** `2020-11-01` hasta la última vela cerrada de hoy.",
        f"- **Corte Estrictamente Virgen (`OOS`):** In-Sample `2020-11-01 -> 2024-11-01` | **Embargo 7 días** | Holdout OOS `2024-11-08 -> HOY`",
        f"- **Riesgo Fijo de Supervivencia:** `${RISK_USD_FIXED:.2f} USDC` por operación sobre base `${CAPITAL_BASE_USD:.0f}` (cero interés compuesto) | Coste Base `0.13% RT` (`0.24% RT` en estrés)\n",
        "## Candidatas Auditadas con la Batería Completa de Tests de Verdad\n",
        "| Estrategia (`*` = Control Vivo) | Estado | IS PnL | OOS PnL (`24-26`) | Full 6Y PnL | Funding Real | PF OOS | MaxDD | t_Lo | DSR Null | DSR Emp | Boot Full | Boot OOS | Placebo | Fallos Detectados |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary["audited"]:
        mark = "⭐ " if r.get("is_control") else ""
        fails = ", ".join(r["fail_reasons"]) if r["fail_reasons"] else "✅ Ninguno (APROBADA)"
        plcb_md = f"`{r['placebo_full_pct']:.0f}%`" if r["placebo_full_pct"] >= 0 else "`N/A`"
        lines.append(
            f"| {mark}`{r['id']}` | **{r['status']}** | `${r['is']['net_pnl']:+.1f}` | `${r['oos']['net_pnl']:+.1f}` | "
            f"`${r['full']['net_pnl']:+.1f}` | `${r['full']['funding_pnl']:+.1f}` | `{r['oos']['pf']:.2f}` | `{r['full']['max_dd_pct']:.1f}%` | "
            f"`{r['dsr_full'].get('t_stat_lo', 0):.2f}` | `{r['dsr_full'].get('dsr_null', 0):.3f}` | `{r['dsr_full']['dsr']:.4f}` | "
            f"`{r['boot_full']['p_boot']:.4f}` | `{r['boot_oos']['p_boot']:.4f}` | {plcb_md} | {fails} |"
        )

    lines.append("\n## Ranking In-Sample Completo (Top 10 por Sharpe IS antes de OOS — solo referencia)\n")
    top10_is = sorted(ledger["evaluated"].values(), key=lambda x: x["is_sr_ann"], reverse=True)[:10]
    lines.append("| ID | Familia | TF | Universo | Trades IS | IS PnL | IS Funding | IS PF | IS Sharpe Anual |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|")
    for e in top10_is:
        lines.append(
            f"| `{e['id']}` | `{e['family']}` | `{e['tf_h']}H` | `{e['universe']}` | "
            f"`{e['is_trades']}` | `${e['is_net_pnl']:+.1f}` | `${e['is_funding']:+.1f}` | `{e['is_pf']:.2f}` | `{e['is_sr_ann']:.2f}` |"
        )

    VALIDATED_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _notify_telegram_if_configured(validated_list: List[Dict], n_trials: int) -> None:
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    cid = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not tok or not cid:
        return
    names = "\n".join(
        f"• `{r['id']}`: OOS `${r['oos']['net_pnl']:+.1f}` | DSR `{r['dsr_full']['dsr']:.4f}` | p_boot `{r['boot_full']['p_boot']:.4f}`"
        for r in validated_list[:5]
    )
    msg = (
        f"🔬 *BUSCADOR REAL 24/7: {len(validated_list)} ESTRATEGIA(S) SUPERAN TODOS LOS TESTS DE VERDAD*\n"
        f"(Con `N={n_trials}` ensayos acumulados, funding real 8H y OOS `2024-2026`)\n\n{names}\n\n"
        f"_Nota de seguridad: No se ha modificado ni ejecutado nada en vivo. Revisa `ESTRATEGIAS_VALIDADAS_REALES.md`._"
    )
    try:
        data = urllib.parse.urlencode({"chat_id": cid, "text": msg, "parse_mode": "Markdown"}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendMessage", data=data)
        urllib.request.urlopen(req, timeout=8)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Buscador y Validador Cuantitativo Realista 24/7")
    parser.add_argument("--once", action="store_true", help="Ejecuta un ciclo completo ahora y sale.")
    parser.add_argument("--daemon", action="store_true", help="Corre de forma continua actualizando datos reales y auditando.")
    parser.add_argument("--interval-minutes", type=int, default=240, help="Minutos entre ciclos en modo --daemon (defecto: 240 = cada vela 4H).")
    parser.add_argument("--batch-mutations", type=int, default=8, help="Mutaciones acotadas nuevas máx. por ciclo daemon tras agotar banco inicial.")
    parser.add_argument("--max-trials", type=int, default=320, help="Techo máximo de N_acumulado para no destruir el DSR probando ruido infinito.")
    parser.add_argument("--notify-tg", action="store_true", help="Notifica por Telegram SOLO si una estrategia supera TODOS los Tests de Verdad.")
    parser.add_argument("--report", action="store_true", help="Muestra el resumen del último estado guardado sin descargar.")
    args = parser.parse_args()

    if args.report:
        if VALIDATED_MD.exists():
            print(VALIDATED_MD.read_text(encoding="utf-8"))
        else:
            print("Aún no existen resultados guardados. Ejecuta primero con --once.")
        return

    if args.daemon:
        print(f"🚀 Iniciando BUSCADOR REAL 24/7 en modo continuo (intervalo={args.interval_minutes}m, max_trials={args.max_trials})")
        while True:
            try:
                run_research_cycle(
                    batch_new_mutations=args.batch_mutations,
                    max_total_trials=args.max_trials,
                    notify_tg=args.notify_tg,
                )
            except Exception as e:
                print(f"⚠️ Error en ciclo de investigación (se reintentará): {e}")
            time.sleep(max(10, args.interval_minutes) * 60)
    else:
        run_research_cycle(
            batch_new_mutations=0,
            max_total_trials=args.max_trials,
            notify_tg=args.notify_tg,
        )


if __name__ == "__main__":
    main()
