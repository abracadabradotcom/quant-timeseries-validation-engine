"""
BOT MAESTRO 24/7 HYPERLIQUID — NÚCLEO MINIMALISTA AUDITADO DONCHIAN 4H (2 PARÁMETROS)
=====================================================================================
Paridad 1:1 exacta con `verificador_nucleo_donchian_4h.py` y `quantconnect_lean_audit.py`:
- Activos líquidos (Core 6): BTC, ETH, SOL, XRP, DOGE, INJ en velas cerradas de 4 HORAS (4H UTC).
- ÚNICA REGLA (2 Parámetros totales, cero filtros ad-hoc, cero minería en vivo):
  1. `N_IN = 90` velas 4H (15 días): Si `Close_4H > Máximo(High previas 90 velas)` -> LONG en la apertura 4H.
  2. `N_OUT = 45` velas 4H (7.5 días): Stop Market nativo en Hyperliquid L1 en `min(Low_45, Entry * 0.985)`,
     actualizado monotónicamente al alza (`SL = max(SL, Low_45)`) en cada cierre 4H. Sin techo de TP fijo.
  3. En mercados bajistas no abre cortos: permanece 100% en liquidez USDC.
- Gestión de Riesgo de Supervivencia ($780 USDC):
  Riesgo fijo en dinero = `$4.50 USDC` por operación (~0.58% de la cuenta), SIN interés compuesto,
  apalancamiento aislado conservador `3x` y nocional máximo `$250 USDC` por moneda.
- Validación Estadística Superada (6 Años 2020-2026 | N=16 ensayos totales):
  Profit Factor `2.78` | MaxDD 6Y `-14.0%` (`-$109.58`) | DSR Bailey-López de Prado `0.9967 >= 0.95` | 6/6 monedas +.
"""
import os
import sys
import time
import json
import urllib.request
import urllib.parse
from datetime import datetime, timezone, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).parent
ENV_FILE = BASE_DIR / ".env"
PANEL_MD = BASE_DIR / "PANEL_OPERATIVO_HOY.md"

if ENV_FILE.exists():
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

CAPITAL_CUENTA_USD = float(os.environ.get("CAPITAL_USD", "780.0"))
MODO_EJECUCION = os.environ.get("MODO_EJECUCION", "DESACTIVADO_MANUAL")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
SEND_TELEGRAM_HEARTBEAT = os.environ.get("SEND_TELEGRAM_HEARTBEAT", "true").lower() == "true"

# Parámetros únicos del Núcleo Auditado (idénticos a `verificador_nucleo_donchian_4h.py`)
SWARM_CRYPTOS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "INJ"]
MAX_TOTAL_POSITIONS = 6
DONCHIAN_N_IN = 90          # Parámetro 1: 90 velas 4H = 15 días (ruptura alcista)
DONCHIAN_N_OUT = 45         # Parámetro 2: 45 velas 4H = 7.5 días (trailing stop L1)
RISK_USD_FIXED = float(os.environ.get("RISK_USD_FIXED", "4.50"))  # $4.50 USDC fijo (~0.58%), sin compounding
MAX_NOTIONAL_COIN = 250.0
MIN_NOTIONAL_HL = 12.0
SAFE_LEVERAGE = 3


def fetch_klines(symbol: str, interval: str = "4h", limit: int = 220):
    endpoints = [
        f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}",
        f"https://fapi.binance.com/fapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}",
    ]
    data = None
    for url in endpoints:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    raw = json.loads(resp.read().decode())
                if isinstance(raw, list) and len(raw) > 0:
                    data = raw
                    break
            except Exception:
                time.sleep(0.3 * (attempt + 1))
        if data is not None:
            break
    if not data:
        return None
    rows = []
    for k in data:
        rows.append({
            "timestamp": datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "vol": float(k[5]),
        })
    return pd.DataFrame(rows)


def evaluate_donchian_4h(sym: str, df_raw: pd.DataFrame):
    """
    Evalúa exactamente la regla de 2 parámetros Donchian(90, 45) sobre la última vela 4H CERRADA (`df.iloc[-2]`).
    Cero filtros ocultos: paridad matemática 1:1 con `verificador_nucleo_donchian_4h.py`.
    """
    df = df_raw.copy()
    df["u_in"] = df["high"].shift(1).rolling(DONCHIAN_N_IN).max()
    df["l_out"] = df["low"].shift(1).rolling(DONCHIAN_N_OUT).min()

    closed = df.iloc[-2]
    live = df.iloc[-1]

    price = float(live["close"])
    c_close = float(closed["close"])
    u_in_closed = float(closed["u_in"])
    l_out_closed = float(closed["l_out"])

    # Niveles vivos para monitoreo visual en Telegram (canal de las últimas 90/45 velas cerradas incluyendo `closed`)
    u_in_live = float(live["u_in"])
    l_out_live = float(live["l_out"])
    dist_breakout_pct = (u_in_live - price) / max(price, 1e-8) * 100.0

    # Regla de entrada: cierre 4H rompe el máximo de 90 velas previas (`c_close > u_in_closed`)
    # Guardia de apertura 4H: solo ejecuta en los primeros 18 minutos de la nueva vela 4H (00, 04, 08, 12, 16, 20 UTC)
    # y con deriva <= 1.5% respecto a `c_close`, replicando exactamente `open[i+1]` del backtest.
    cur_dt = datetime.now(timezone.utc)
    cur_bar_open = cur_dt.replace(minute=0, second=0, microsecond=0) - timedelta(hours=cur_dt.hour % 4)
    expected_closed_ts = (cur_bar_open - timedelta(hours=4)).strftime("%Y-%m-%d %H:%M UTC")
    is_fresh_candle = (str(closed.get("timestamp", "")) == expected_closed_ts)
    in_open_window = (cur_dt.hour % 4 == 0) and (cur_dt.minute <= 18)
    drift_pct = abs(price - c_close) / max(c_close, 1e-8)

    raw_breakout = bool(c_close > u_in_closed)
    signal_dir = "LONG" if (raw_breakout and is_fresh_candle and in_open_window and drift_pct <= 0.015) else None

    sl_long = min(l_out_closed, price * 0.985)
    sl_pct = max(0.015, (price - sl_long) / max(price, 1e-8))
    notional_usd = min(RISK_USD_FIXED / sl_pct, MAX_NOTIONAL_COIN)
    if notional_usd < MIN_NOTIONAL_HL:
        signal_dir = None

    if not is_fresh_candle:
        status_badge = f"⚠️ Vela cerrada desfasada ({closed.get('timestamp', '?')})"
    elif signal_dir == "LONG":
        status_badge = f"🟢 ¡RUPTURA DONCHIAN 15D (LONG x{SAFE_LEVERAGE})!"
    elif raw_breakout:
        status_badge = "⏳ Ruptura vista (esperando ventana/cierre 4H)"
    else:
        status_badge = f"⏳ A {dist_breakout_pct:+.2f}% del Techo 15D"

    return {
        "name": f"{sym} 4H",
        "symbol": f"{sym}USDT",
        "coin": sym,
        "tf": "4H",
        "price": price,
        "c_close": c_close,
        "u_in": u_in_live,
        "l_out": l_out_live,
        "l_out_closed": l_out_closed,
        "dist_up": dist_breakout_pct,
        "min_dist": abs(dist_breakout_pct),
        "signal_dir": signal_dir,
        "sl_long": sl_long,
        "sl_pct": sl_pct * 100.0,
        "notional_usd": notional_usd,
        "status_badge": status_badge,
        "candle_id": f"{sym}_4H_{closed.get('timestamp', '')}",
    }


def send_telegram_alert(text, chat_id=None, with_refresh_button=True, custom_keyboard=None):
    target_chat = chat_id or TELEGRAM_CHAT_ID
    if not TELEGRAM_BOT_TOKEN or not target_chat:
        return False
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload_dict = {"chat_id": target_chat, "text": text, "parse_mode": "Markdown"}
        if custom_keyboard is not None:
            payload_dict["reply_markup"] = json.dumps({"inline_keyboard": custom_keyboard})
        elif with_refresh_button:
            payload_dict["reply_markup"] = json.dumps({
                "inline_keyboard": [
                    [
                        {"text": "🔄 Escanear Canales 4H", "callback_data": "REFRESH_NOW"},
                        {"text": "🌊 Mapa Canales Donchian", "callback_data": "POOLS_NOW"},
                    ],
                    [
                        {"text": "📜 Historial Cerradas", "callback_data": "HISTORY_NOW"},
                        {"text": "🎛️ Menú Cerrar Posición", "callback_data": "CLOSE_MENU"},
                    ],
                    [
                        {"text": "📺 Radar YouTubers IA", "callback_data": "YOUTUBERS_NOW"},
                    ],
                ]
            })
        payload = urllib.parse.urlencode(payload_dict).encode("utf-8")
        req = urllib.request.Request(url, data=payload)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"Aviso Telegram: {e}")
        return False


def send_pools_map_report(chat_id=None):
    from conector_hyperliquid import get_hl_account_state

    st = get_hl_account_state()
    open_coins = {p["coin"].upper(): p for p in (st["positions"] if st else [])}
    msg = "🌊 *MAPA DE CANALES DONCHIAN 4H (TECHO 15 DÍAS / TRAILING 7.5 DÍAS)*\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "`[🛡️ Stop 7.5d ─── ● ─── 🚀 Ruptura 15d]`\n\n"
    for sym in SWARM_CRYPTOS:
        df_4h = fetch_klines(f"{sym}USDT", "4h", 140)
        if df_4h is None or len(df_4h) < 100:
            continue
        r = evaluate_donchian_4h(sym, df_4h)
        px = r["price"]
        lo45 = r["l_out"]
        hi90 = r["u_in"]
        pct = (px - lo45) / max(hi90 - lo45, 1e-8) * 100.0
        filled = max(0, min(10, int(round(pct / 10.0))))
        bar = "█" * filled + "░" * (10 - filled)
        lbl = "🚀 EN RUPTURA" if px > hi90 else f"{pct:.0f}%"

        pos_tag = ""
        if sym in open_coins:
            p_inf = open_coins[sym]
            pos_tag = f" 👉 *{p_inf['side']} ({p_inf['unrealized_pnl']:+.2f}$)*"

        msg += (
            f"🔹 *{sym}* (`${px:,.4g}`){pos_tag}\n"
            f"   Canal: `[{bar}]` *{lbl}*\n"
            f"   🛡️ Stop 7.5d: `${lo45:,.4g}` ➔ 🚀 Entrada 15d: `${hi90:,.4g}`\n\n"
        )
    send_telegram_alert(msg, chat_id=chat_id, with_refresh_button=True)


def send_history_report(chat_id=None):
    from conector_hyperliquid import get_closed_trades_history, get_hl_account_state

    hist = get_closed_trades_history(limit_groups=10)
    st = get_hl_account_state()
    msg = "📜 *HISTORIAL DE OPERACIONES CERRADAS (HYPERLIQUID L1)*\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    if st:
        msg += f"💵 *Efectivo Realizado (Cerrado):* *${st.get('realized_cash_usdc', st['account_value_usdc']):,.2f} USDC*\n"
        msg += f"📊 *Equidad en Vivo (con Flotante):* *${st['account_value_usdc']:,.2f} USDC*\n"
    total_closed = hist["wins"] + hist["losses"]
    wr = (hist["wins"] / total_closed * 100.0) if total_closed > 0 else 0.0
    msg += (
        f"🏆 *Balance Cerradas:* `{hist['wins']} Ganadas` / `{hist['losses']} Perdidas` (WR `{wr:.1f}%`)\n"
        f"💰 *PnL Bruto Cerrado:* `${hist['total_gross']:+,.2f} USDC`\n"
        f"🧾 *Comisiones Totales:* `-${hist['total_fees']:,.2f} USDC`\n"
        f"✨ *PnL Neto Realizado:* *${hist['total_net']:+,.2f} USDC*\n\n"
        f"📋 *ÚLTIMAS OPERACIONES CERRADAS:*\n\n"
    )
    for t in hist["trades"]:
        icon = "🟢 *WIN*" if t["gross_pnl"] > 0 else "🔴 *LOSS*"
        msg += (
            f"{icon} — *{t['coin']}-USDC* ({t['dir']})\n"
            f"   🕒 `{t['dt_utc']}` | Precio Salida: `${t['px']:,.4f}`\n"
            f"   💵 Bruto: *${t['gross_pnl']:+,.2f}* | Fee: `-${t['fee_rt']:.2f}` | Neto: *${t['net_pnl']:+,.2f} USDC*\n\n"
        )
    send_telegram_alert(msg, chat_id=chat_id, with_refresh_button=True)


def send_close_menu(chat_id=None):
    from conector_hyperliquid import get_hl_account_state

    st = get_hl_account_state()
    if not st or not st["positions"]:
        send_telegram_alert("ℹ️ *No tienes ninguna operación abierta ahora mismo en Hyperliquid.*", chat_id=chat_id)
        return

    msg = "🎛️ *PANEL DE CONTROL Y CIERRE MANUAL DE POSICIONES*\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "Pulsa sobre cualquier operación para cerrarla a mercado al instante y cancelar sus órdenes SL/TP:\n\n"
    kb = []
    for p in st["positions"]:
        c = p["coin"].upper()
        pnl = p["unrealized_pnl"]
        icon = "🟢" if pnl >= 0 else "🔴"
        msg += f"{icon} *{c}-USDC ({p['side']} x{p['leverage']})* | Entrada: `${p['entry_px']:,.4f}` | PnL: *${pnl:+,.2f} USDC*\n"
        kb.append([{"text": f"❌ Cerrar {c} {p['side']} (${pnl:+,.2f})", "callback_data": f"CLOSE_COIN_{c}"}])

    kb.append([
        {"text": "🧹 Cerrar Solo en Rojo", "callback_data": "CLOSE_LOSING"},
        {"text": "🚨 CERRAR TODAS", "callback_data": "CLOSE_ALL"},
    ])
    kb.append([{"text": "🔙 Volver al Panel Principal", "callback_data": "REFRESH_NOW"}])
    send_telegram_alert(msg, chat_id=chat_id, custom_keyboard=kb)


def build_and_run_report(send_tg=True, custom_chat_id=None):
    from conector_hyperliquid import (
        get_hl_account_state,
        execute_hyperliquid_signal,
        ensure_all_positions_have_sl,
        ratchet_donchian_stop_loss,
        check_new_closed_trades,
    )

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print("=" * 95)
    print(f" NÚCLEO AUDITADO DONCHIAN 4H (90/45) — CORE 6 HYPERLIQUID | {now_utc}")
    print("=" * 95)

    hl_addr = os.getenv("HL_MASTER_WALLET_ADDRESS", "")
    hl_state = get_hl_account_state(hl_addr)
    live_cap_usd = hl_state["account_value_usdc"] if (hl_state and hl_state["account_value_usdc"] > 0) else CAPITAL_CUENTA_USD

    def _fetch_4h(sym):
        return sym, fetch_klines(f"{sym}USDT", "4h", 220)

    klines_4h = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for sym, df_k in pool.map(_fetch_4h, SWARM_CRYPTOS):
            klines_4h[sym] = df_k

    all_radars = []
    for sym in SWARM_CRYPTOS:
        df_cur = klines_4h.get(sym)
        if df_cur is not None and len(df_cur) >= 110:
            all_radars.append(evaluate_donchian_4h(sym, df_cur))

    active_signals = [r for r in all_radars if r["signal_dir"] == "LONG"]
    hot_radars = sorted(all_radars, key=lambda x: x["min_dist"])

    auto_executions = []
    if MODO_EJECUCION == "HYPERLIQUID_AUTO_LIVE":
        # 0. Detectar cierres automáticos ejecutados en Hyperliquid L1
        auto_executions.extend(check_new_closed_trades())

        # 1. Garantizar que toda posición abierta tenga su orden Stop Market nativa activa y sincronizada en L1
        auto_executions.extend(ensure_all_positions_have_sl(default_sl_pct=0.025))

        # 2. Actualizar Trailing Stop Donchian (45 velas 4H = 7.5 días) monotónicamente al alza en posiciones abiertas
        for r in all_radars:
            trail_res = ratchet_donchian_stop_loss(r["symbol"], r["l_out_closed"])
            if trail_res.get("updated"):
                auto_executions.append(
                    f"🛡️ *TRAILING STOP 7.5D SUBIDO EN {trail_res['coin']}:* `${trail_res['old_sl']:,.4f}` ➔ `${trail_res['new_sl']:,.4f}`"
                )

        # 3. Ejecutar rupturas Donchian 90 velas 4H (15 días) en la apertura de la nueva vela 4H
        hl_state = get_hl_account_state(hl_addr)
        open_by_coin = {p["coin"].upper(): p for p in (hl_state["positions"] if hl_state else [])}

        for r in active_signals:
            sig_coin = r["coin"].upper()
            if sig_coin in open_by_coin or len(open_by_coin) >= MAX_TOTAL_POSITIONS:
                continue

            exec_res = execute_hyperliquid_signal(
                r["symbol"],
                "LONG",
                r["notional_usd"],
                r["sl_long"],
                tp_price=None,
                leverage=SAFE_LEVERAGE,
                candle_id=r["candle_id"],
            )
            if exec_res.get("ok"):
                open_by_coin[sig_coin] = {"coin": sig_coin, "side": "LONG", "unrealized_pnl": 0.0}
                sl_badge = exec_res.get("sl_status", "?")
                sl_warn = "" if str(sl_badge).startswith("ok") else f" *(⚠️ REVISAR SL: {sl_badge})*"
                auto_executions.append(
                    f"🚀 *¡NUEVA RUPTURA DONCHIAN 15D ABIERTA EN HYPERLIQUID!*\n"
                    f"   • *Activo / TF:* `{exec_res['coin']}-USDC` (`4H`) — *LONG x{SAFE_LEVERAGE}*\n"
                    f"   • *Riesgo Fijo Acotado:* `${RISK_USD_FIXED:.2f} USDC` (`~{RISK_USD_FIXED/max(live_cap_usd,1)*100:.2f}%` de cuenta)\n"
                    f"   • *Tamaño Nocional:* `${exec_res['notional_usd']}` (`{exec_res['sz']} {exec_res['coin']}`)\n"
                    f"   • *Entrada:* `${exec_res['entry_px']:,.4f}`\n"
                    f"   • *Stop Market Nativo L1 (7.5d):* `${exec_res['sl_px']}` (`{sl_badge}`){sl_warn} | *TP:* `Libre (Trailing 45 velas 4H)`"
                )
            else:
                reason = str(exec_res.get("reason", "desconocido"))
                if "ya procesada" not in reason and "Ya existe" not in reason:
                    auto_executions.append(f"⚠️ *Señal {sig_coin} NO ejecutada:* `{reason}`")

        if auto_executions:
            hl_state = get_hl_account_state(hl_addr)

    # Guardar PANEL_OPERATIVO_HOY.md
    wallet_lbl = f"{hl_addr[:6]}...{hl_addr[-4:]}" if len(hl_addr) >= 10 else "Hyperliquid L1"
    md = f"# 🛡️ NÚCLEO MINIMALISTA DONCHIAN 4H (90/45) — HYPERLIQUID L1 (`{now_utc}`)\n\n"
    md += f"- **Equidad Cuenta (`{wallet_lbl}`):** **${live_cap_usd:,.2f} USDC** | **Riesgo Fijo por Operación:** **${RISK_USD_FIXED:.2f} USDC** (`0.58%`, sin interés compuesto)\n"
    md += f"- **Posiciones Abiertas:** **`{len(hl_state['positions']) if hl_state else 0} / {MAX_TOTAL_POSITIONS}`**\n\n"
    md += "| Mercado | Precio Actual | Stop Trailing 7.5d (45v) | Techo Ruptura 15d (90v) | Distancia a Ruptura | Estado |\n"
    md += "| :--- | :---: | :---: | :---: | :---: | :--- |\n"
    for r in hot_radars:
        md += f"| **{r['name']}** | **${r['price']:,.4f}** | `${r['l_out']:,.4f}` | `${r['u_in']:,.4f}` | `{r['dist_up']:+.2f}%` | {r['status_badge']} |\n"
    PANEL_MD.write_text(md, encoding="utf-8")

    header = "🚨 *¡ACTUALIZACIÓN DE EJECUCIÓN EN HYPERLIQUID!*" if auto_executions else "🛡️ *NÚCLEO DONCHIAN 4H (90/45) — MONITOREO EN VIVO*"
    msg = f"{header}\n🕒 `{now_utc}`\n\n"

    if auto_executions:
        msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
        for ex_str in auto_executions:
            msg += f"{ex_str}\n\n"

    realized_cash = hl_state.get("realized_cash_usdc", live_cap_usd) if hl_state else live_cap_usd
    avail_usdc = hl_state.get("available_usdc", live_cap_usd) if hl_state else live_cap_usd
    unrealized_tot = hl_state.get("total_unrealized_pnl", 0.0) if hl_state else 0.0
    coins_str = ", ".join(SWARM_CRYPTOS)

    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "🏦 *CUENTA HYPERLIQUID L1 (MODO SUPERVIVENCIA AUDITADO)*\n\n"
    msg += f"• *Efectivo Realizado:* *${realized_cash:,.2f} USDC*\n"
    msg += f"• *Equidad en Vivo:* *${live_cap_usd:,.2f} USDC* (`Flotante: ${unrealized_tot:+,.2f}` | `Libre: ${avail_usdc:,.2f}`)\n"
    msg += f"• *Regla Única (2 Parámetros):* `Donchian 4H (Entrada 90v = 15d | Trailing Stop 45v = 7.5d | Long-Only)`\n"
    msg += f"• *Riesgo Fijo Acotado:* `${RISK_USD_FIXED:.2f} USDC` (`~0.58%` por trade, máx `x{SAFE_LEVERAGE}`, sin piramidación)\n\n"

    if hl_state and hl_state["positions"]:
        msg += f"• *Posiciones Abiertas ({len(hl_state['positions'])}/{MAX_TOTAL_POSITIONS}):*\n\n"
        for p in hl_state["positions"]:
            msg += (
                f"   🟢 *{p['coin']}-USDC ({p['side']} x{p['leverage']})*\n"
                f"      Entrada: `${p['entry_px']:,.4f}` | PnL: *${p['unrealized_pnl']:+,.2f} USDC*\n\n"
            )
    else:
        msg += f"• *Posiciones Abiertas:* `0/{MAX_TOTAL_POSITIONS}` _(100% en liquidez USDC esperando ruptura 15d)_\n\n"

    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += f"📡 *DISTANCIA AL TECHO DE RUPTURA DE 15 DÍAS ({coins_str})*\n\n"
    for r in hot_radars:
        msg += (
            f"🔹 *{r['name']}*: *${r['price']:,.4f}* ➔ Techo 15d `${r['u_in']:,.4f}` (`{r['dist_up']:+.2f}%`) | Stop 7.5d `${r['l_out']:,.4f}`\n"
        )

    msg += "\n━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "🔬 *AUDITORÍA REAL 6 AÑOS CON FUNDING 8H + MTM DIARIO*\n"
    msg += "• *Motor Verificador:* `buscador_estrategias_real_24_7.py` (`$4.50` riesgo fijo)\n"
    msg += "• *Control Vivo 6Y (2020-2026):* `+$728.6` (`PF 2.55`) | *OOS 24-26:* `+$109.9` (`PF 1.68`)\n"
    msg += "• *MaxDD MTM:* `-12.5%` | *Funding real:* `-$90.2` | *t_Lo:* `2.59` | *Boot Full:* `p=0.005`\n"
    msg += "• *Nota honesta:* `DSR Lo` bajo N acumulado sigue bajo vigilancia en `ESTRATEGIAS_VALIDADAS_REALES.md`\n"

    if send_tg or auto_executions:
        ok = send_telegram_alert(msg, chat_id=custom_chat_id, with_refresh_button=True)
        print(f"Notificación enviada a Telegram: {'ÉXITO ✅' if ok else 'FALLÓ ❌'}")

    return msg


def listen_telegram_commands_forever():
    print("Iniciando Núcleo Auditado Donchian 4H (90/45) + Vigilancia Hyperliquid cada 3m...")
    last_update_id = 0
    last_auto_scan = time.time()
    while True:
        try:
            if time.time() - last_auto_scan >= 180:
                last_auto_scan = time.time()
                build_and_run_report(send_tg=False)

            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates?offset={last_update_id + 1}&timeout=15"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode())

            for upd in data.get("result", []):
                last_update_id = upd["update_id"]
                if "message" in upd and "text" in upd["message"]:
                    chat_id = str(upd["message"]["chat"]["id"])
                    txt = upd["message"]["text"].strip().lower()
                    if txt in ["/status", "/start", "/info", "/actualizar", "/panel", "info", "actualizar"]:
                        build_and_run_report(send_tg=True, custom_chat_id=chat_id)
                    elif txt in ["/historial", "/operaciones", "/trades", "historial"]:
                        send_history_report(chat_id=chat_id)
                    elif txt in ["/piscinas", "/pools", "/canales", "piscinas", "pools", "canales"]:
                        send_pools_map_report(chat_id=chat_id)
                    elif txt in ["/cerrar", "/cancelar", "cerrar"]:
                        send_close_menu(chat_id=chat_id)
                    elif txt in ["/cerrar_rojo", "cerrar rojo"]:
                        from conector_hyperliquid import close_position_by_coin
                        res_txt = close_position_by_coin("LOSING")
                        send_telegram_alert(res_txt, chat_id=chat_id)
                        build_and_run_report(send_tg=True, custom_chat_id=chat_id)
                    elif txt in ["/youtubers", "/youtube", "/cava", "/latino", "youtubers"]:
                        from radar_youtubers_24_7 import get_youtubers_telegram_report
                        yt_msg = get_youtubers_telegram_report()
                        yt_kb = [
                            [{"text": "🎬 Buscar y Transcribir Vídeos Nuevos Ahora", "callback_data": "SCAN_YT_NEW"}],
                            [{"text": "🔙 Volver al Panel Principal", "callback_data": "REFRESH_NOW"}],
                        ]
                        send_telegram_alert(yt_msg, chat_id=chat_id, custom_keyboard=yt_kb)
                    elif txt in ["/cerrar_todo", "cerrar todo"]:
                        from conector_hyperliquid import close_position_by_coin
                        res_txt = close_position_by_coin("ALL")
                        send_telegram_alert(res_txt, chat_id=chat_id)
                        build_and_run_report(send_tg=True, custom_chat_id=chat_id)
                    elif txt in ["/help", "/ayuda", "ayuda", "help"]:
                        help_msg = (
                            "🤖 *COMANDOS DISPONIBLES EN TU TERMINAL 24/7*\n\n"
                            "• `/status` o `info` ➔ Estado de cuenta y distancia a ruptura 15d\n"
                            "• `/historial` ➔ Últimas operaciones cerradas y PnL neto\n"
                            "• `/canales` o `/piscinas` ➔ Mapa visual de Canales Donchian 4H\n"
                            "• `/cerrar` ➔ Menú interactivo para cerrar posiciones\n"
                            "• `/cerrar_rojo` ➔ Cierra posiciones en pérdida\n"
                            "• `/cerrar_todo` ➔ Cierra todo inmediatamente al 100%\n"
                        )
                        send_telegram_alert(help_msg, chat_id=chat_id)
                    else:
                        from conector_hyperliquid import get_hl_account_state
                        st = get_hl_account_state()
                        cash_val = st.get("account_value_usdc", 0) if st else 0
                        avail_val = st.get("available_usdc", 0) if st else 0
                        n_pos = len(st.get("positions", [])) if st else 0
                        safe_usr_txt = (
                            str(upd["message"]["text"])
                            .replace("_", "\\_")
                            .replace("*", "\\*")
                            .replace("`", "'")
                            .replace("[", "(")
                            .replace("]", ")")
                        )
                        reply_txt = (
                            f"💬 *Mensaje recibido:* _{safe_usr_txt}_\n\n"
                            f"🛡️ *Núcleo Donchian 4H (90/45) Activo:*\n"
                            f"• *Equidad Total:* `${cash_val:,.2f} USDC` (Libre: `${avail_val:,.2f} USDC`)\n"
                            f"• *Posiciones Abiertas:* `{n_pos}/{MAX_TOTAL_POSITIONS}`\n"
                            f"• *Riesgo Fijo:* `${RISK_USD_FIXED:.2f} USDC` (`~0.58%`) por operación.\n\n"
                            f"_Usa /status para el reporte detallado o /help para ver comandos._"
                        )
                        send_telegram_alert(reply_txt, chat_id=chat_id)
                elif "callback_query" in upd:
                    cb = upd["callback_query"]
                    cb_id = cb["id"]
                    cb_data = str(cb.get("data", "REFRESH_NOW"))
                    chat_id = str(cb["message"]["chat"]["id"])
                    ack_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/answerCallbackQuery"
                    ack_data = urllib.parse.urlencode({"callback_query_id": cb_id, "text": f"Ejecutando {cb_data}..."}).encode("utf-8")
                    urllib.request.urlopen(urllib.request.Request(ack_url, data=ack_data), timeout=5)

                    if cb_data == "HISTORY_NOW":
                        send_history_report(chat_id=chat_id)
                    elif cb_data == "POOLS_NOW":
                        send_pools_map_report(chat_id=chat_id)
                    elif cb_data == "YOUTUBERS_NOW":
                        from radar_youtubers_24_7 import get_youtubers_telegram_report
                        yt_msg = get_youtubers_telegram_report()
                        yt_kb = [
                            [{"text": "🎬 Buscar y Transcribir Vídeos Nuevos Ahora", "callback_data": "SCAN_YT_NEW"}],
                            [{"text": "🔙 Volver al Panel Principal", "callback_data": "REFRESH_NOW"}],
                        ]
                        send_telegram_alert(yt_msg, chat_id=chat_id, custom_keyboard=yt_kb)
                    elif cb_data == "SCAN_YT_NEW":
                        from radar_youtubers_24_7 import trigger_background_youtube_scan
                        send_telegram_alert(trigger_background_youtube_scan(), chat_id=chat_id)
                    elif cb_data == "CLOSE_MENU":
                        send_close_menu(chat_id=chat_id)
                    elif cb_data == "CLOSE_LOSING":
                        from conector_hyperliquid import close_position_by_coin
                        res_txt = close_position_by_coin("LOSING")
                        send_telegram_alert(res_txt, chat_id=chat_id)
                        build_and_run_report(send_tg=True, custom_chat_id=chat_id)
                    elif cb_data == "CLOSE_ALL":
                        from conector_hyperliquid import close_position_by_coin
                        res_txt = close_position_by_coin("ALL")
                        send_telegram_alert(res_txt, chat_id=chat_id)
                        build_and_run_report(send_tg=True, custom_chat_id=chat_id)
                    elif cb_data.startswith("CLOSE_COIN_"):
                        coin_t = cb_data.replace("CLOSE_COIN_", "")
                        from conector_hyperliquid import close_position_by_coin
                        res_txt = close_position_by_coin(coin_t)
                        send_telegram_alert(res_txt, chat_id=chat_id)
                        build_and_run_report(send_tg=True, custom_chat_id=chat_id)
                    else:
                        build_and_run_report(send_tg=True, custom_chat_id=chat_id)
        except Exception as e:
            import traceback
            print(f"[ERROR TELEGRAM LOOP] {e}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            time.sleep(3)


if __name__ == "__main__":
    if "--listen" in sys.argv:
        listen_telegram_commands_forever()
    else:
        is_gh = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
        routine_tg = (datetime.now(timezone.utc).minute < 15) if is_gh else (SEND_TELEGRAM_HEARTBEAT or True)
        build_and_run_report(send_tg=routine_tg)
