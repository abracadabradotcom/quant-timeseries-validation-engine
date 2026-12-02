# Crypto Futures Backtesting & Overfitting Audit

Python scripts to pull 6 years (`2020-11` to `2026-11`) of Binance Futures `1H` candles and `8H` funding rates, run bar-by-bar backtests, and test whether trading strategies actually survive strict anti-overfitting checks.

The main takeaway from running this was negative: once daily mark-to-market flat periods, real `8H` funding fees, autocorrelation, and cumulative trial counts are included, **0 out of 240** tested variants cleared the `DSR >= 0.95` threshold.

## How it works

1. **Data ingestion:** Downloads `1H` OHLCV and `8H` funding rate settlements from Binance Futures for 10 liquid perpetuals (`BTC`, `ETH`, `SOL`, `XRP`, `DOGE`, `ADA`, `BNB`, `AVAX`, `LINK` from `2020-11-01`, and `INJ` from its `2022-08-17` listing).
2. **Simulation:** Aligns funding settlements onto `4H`/`8H`/`12H`/`1D` NumPy grids with fixed `$4.50` USD risk sizing (on a `$780` base), next-bar open execution (`Signal[t-1] -> open[t]`), stop-loss-first intrabar ordering, and `0.13%`–`0.24%` round-trip fee/slippage stress.
3. **Validation gates:**
   - **Deflated Sharpe Ratio (DSR)** tracking cumulative trial count (`N_acumulado`) across runs.
   - **Lo (2002) / Newey-West** autocorrelation adjustment on daily mark-to-market equity.
   - **Stationary Block Bootstrap** (`800` resamples, mean block `10` days).
   - **Purged & Embargoed Walk-Forward** (`168h` embargo gap between IS and virgin OOS, plus `12` purged semi-annual folds).
   - **Monte Carlo random-entry placebo** and `±15%` parameter plateau checks.
4. **Execution bot:** `bot_maestro_24_7.py` + `conector_hyperliquid.py` evaluate closed-candle signals with Hyperliquid L1 tick/lot rounding, native `Stop Market` stops, and a guard against touching manual resting limit orders (defaults to `DESACTIVADO_MANUAL`).

## Tracked scripts

- `data_loader.py`, `descargar_btc_historico_completo_2017_2026.py`, `descargar_funding_rates.py` — historical Binance data downloaders and cache loader.
- `backtester.py` — core backtest simulator.
- `buscador_estrategias_real_24_7.py` — hypothesis search and full validation battery (`--once`, `--report`).
- `validacion_cientifica_6_anos_dsr.py`, `auditoria_final_14_ensayos_6y.py`, `auditoria_independiente_dsr_purged_wf.py`, `test_ciego_virgen_2022_2024.py` — DSR, purged walk-forward, and blind holdout audit scripts.
- `escaner_tiempo_real_binance.py` — live market scanner.
- `conector_hyperliquid.py`, `bot_maestro_24_7.py` — Hyperliquid L1 connector and execution loop (paired with `.github/workflows/bot_24_7_gratis.yml` on `workflow_dispatch`).

## Empirical results (`2020-11-01` to `2026-11-30`, 240 hypotheses)

| Strategy Variant | IS (`2020–24`) | Virgin OOS (`2024–26`) | 6Y Full Net | Real 8H Funding | OOS PF | MaxDD | $t_{\text{Lo}}$ | `DSR Null` | `Boot OOS p` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `DON_CORE6_4H_90_45_L` *(Baseline)* | `$+550.7` | `$+109.9` | `$+728.6` | `$-90.2` | `1.68` | `-12.5%` | `2.61` | `0.407` | `0.1837` | `REJECTED` |
| `DFUND_LIQ9_8H_45_22_LS` | `$+810.7` | `$+217.5` | `$+1,150.1` | `$-78.0` | `1.69` | `-18.0%` | `3.06` | `0.529` | `0.0813` | `REJECTED` |
| `SQZ_CORE6_8H_45_22_C1.25` | `$+571.1` | `$+211.9` | `$+846.3` | `$-81.6` | `1.81` | `-13.0%` | `2.80` | `0.481` | `0.0737` | `REJECTED` |
| `SQZ_LIQ9_8H_45_22_C1.25` | `$+829.3` | `$+237.0` | `$+1,192.4` | `$-111.2` | `1.83` | `-25.0%` | `3.08` | `0.504` | `0.0712` | `REJECTED` |
| `XSEC_LIQ9_8H_L21_LONG_TOP` | `$+540.0` | `$+6.1` | `$+547.9` | `$-70.0` | `1.01` | `-24.9%` | `1.55` | `0.079` | `0.5250` | `REJECTED` |

Notes from the runs:
- Earlier naive backtests looked great (`Sharpe > 2.5`) mainly because flat days were dropped and funding was ignored; adding true daily variance and `N = 240` trial correction killed every single candidate.
- Moving from `4H` long-only breakouts to `8H` long/short with squeeze or funding filters (`SQZ_CORE6_8H`, `DFUND_LIQ9_8H_LS`) nearly doubled OOS net profit (`+$109.9` to `+$211.9`/`+$217.5`) and cut funding drag.
- Cross-sectional momentum (`PF 1.01` OOS) and unfiltered `TSMOM Long+Short` (`-$1,281` IS) broke down out of sample.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Keep MODO_EJECUCION=DESACTIVADO_MANUAL for research

python -u buscador_estrategias_real_24_7.py --once
python -u buscador_estrategias_real_24_7.py --report
```

Cached CSV/Parquet market data, JSON run ledgers, and `.env` credentials are excluded via `.gitignore`.
