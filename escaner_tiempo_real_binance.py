import urllib.request
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

OUT_MD = Path(r"./local_workspace")

def fetch_live_klines(symbol="BTCUSDT", interval="4h", limit=250):
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode())
    rows = []
    for k in data:
        vol_base = float(k[5])
        taker_buy = float(k[9])
        taker_sell = vol_base - taker_buy
        rows.append({
            'timestamp': datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
            'open': float(k[1]),
            'high': float(k[2]),
            'low': float(k[3]),
            'close': float(k[4]),
            'vol_base': vol_base,
            'vol_usd': float(k[7]),
            'delta': taker_buy - taker_sell
        })
    return pd.DataFrame(rows)

def fetch_live_funding(symbol="BTCUSDT"):
    try:
        url = f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={symbol}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode())
            return float(data.get('lastFundingRate', 0.0001))
    except Exception:
        return 0.0001

def compute_metrics(df, lookback, vol_window=20):
    df = df.copy()
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['vol_sma'] = df['vol_base'].rolling(vol_window).mean()
    df['vol_ratio'] = df['vol_base'] / (df['vol_sma'] + 1e-8)
    df['u_pool'] = df['high'].shift(1).rolling(lookback).max()
    df['l_pool'] = df['low'].shift(1).rolling(lookback).min()
    
    tr = np.maximum(
        df['high'] - df['low'],
        np.maximum(
            np.abs(df['high'] - df['close'].shift()),
            np.abs(df['low'] - df['close'].shift())
        )
    )
    up_m = df['high'] - df['high'].shift()
    down_m = df['low'].shift() - df['low']
    plus_dm = np.where((up_m > down_m) & (up_m > 0), up_m, 0.0)
    minus_dm = np.where((down_m > up_m) & (down_m > 0), down_m, 0.0)
    tr_14 = pd.Series(tr).rolling(14).sum()
    plus_di = 100 * (pd.Series(plus_dm).rolling(14).sum() / (tr_14 + 1e-8))
    minus_di = 100 * (pd.Series(minus_dm).rolling(14).sum() / (tr_14 + 1e-8))
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8))
    df['adx'] = dx.rolling(14).mean().fillna(20)
    df['atr'] = pd.Series(tr).rolling(14).mean()
    return df

def evaluate_engine_status(name, symbol, tf, lookback, adx_th, vol_req, tp_ratio, capital_alloc):
    df_raw = fetch_live_klines(symbol, tf.lower(), 250)
    fr = fetch_live_funding(symbol)
    vol_w = 24 if tf == '1H' else 20
    df = compute_metrics(df_raw, lookback, vol_w)
    
    # Evaluamos la última vela cerrada (iloc[-2]) y la vela en formación actual (iloc[-1])
    last_closed = df.iloc[-2]
    live = df.iloc[-1]
    
    price = live['close']
    u_p = live['u_pool']
    l_p = live['l_pool']
    adx = live['adx']
    atr = live['atr']
    e50 = live['ema_50']
    e200 = live['ema_200']
    vol_r = live['vol_ratio']
    delta = live['delta']
    
    bull_macro = (price > e200) and (e50 > e200)
    bear_macro = (price < e200) and (e50 < e200)
    regime = f"TENDENCIA EXPANSIVA (ADX {adx:.1f} >= {adx_th})" if adx >= adx_th else f"RANGO / ABSORCIÓN (ADX {adx:.1f} < {adx_th})"
    
    # Comprobar si hubo señal en la última vela cerrada o en la actual
    signal = "EN ESPERA (Navegando dentro de la piscina)"
    action_plan = ""
    
    dist_up_pct = (u_p - price) / price * 100
    dist_dn_pct = (price - l_p) / price * 100
    
    if adx >= adx_th:
        if bull_macro:
            sl_est = u_p - 1.8 * atr
            tp_est = u_p + 5.0 * atr
            sl_pct = abs(u_p - sl_est) / u_p
            pos_usd = min((capital_alloc * 0.035) / (sl_pct + 1e-8), capital_alloc * 3.0)
            if price > u_p and vol_r >= vol_req:
                signal = "🟢 ¡SEÑAL LONG ACTIVA POR RUPTURA EXPANSIVA!"
            action_plan = (
                f"Buscar **LONG por Ruptura** al cerrar vela {tf} por encima de **${u_p:,.2f}** con Vol >= {vol_req}x | "
                f"SL: **${sl_est:,.2f}** (-{sl_pct*100:.2f}%) | TP: **${tp_est:,.2f}** | Posición sugerida: **${pos_usd:,.0f}**"
            )
        else:
            sl_est = l_p + 1.8 * atr
            tp_est = l_p - 5.0 * atr
            sl_pct = abs(sl_est - l_p) / l_p
            pos_usd = min((capital_alloc * 0.035) / (sl_pct + 1e-8), capital_alloc * 3.0)
            if price < l_p and vol_r >= vol_req:
                signal = "🔴 ¡SEÑAL SHORT ACTIVA POR RUPTURA BAJISTA!"
            action_plan = (
                f"Buscar **SHORT por Ruptura** al cerrar vela {tf} por debajo de **${l_p:,.2f}** con Vol >= {vol_req}x | "
                f"SL: **${sl_est:,.2f}** (+{sl_pct*100:.2f}%) | TP: **${tp_est:,.2f}** | Posición sugerida: **${pos_usd:,.0f}**"
            )
    else:
        # Modo Barrido de Liquidez (Sweep)
        sl_long = l_p * 0.985
        tp_long = l_p + (u_p - l_p) * tp_ratio
        sl_l_pct = (l_p - sl_long) / l_p
        pos_l_usd = min((capital_alloc * 0.035) / sl_l_pct, capital_alloc * 3.0)
        
        sl_short = u_p * 1.015
        tp_short = u_p - (u_p - l_p) * tp_ratio
        sl_s_pct = (sl_short - u_p) / u_p
        pos_s_usd = min((capital_alloc * 0.035) / sl_s_pct, capital_alloc * 3.0)
        
        if (live['low'] < l_p and price > l_p and vol_r >= vol_req and delta > 0) or (last_closed['low'] < last_closed['l_pool'] and last_closed['close'] > last_closed['l_pool'] and last_closed['vol_ratio'] >= vol_req and last_closed['delta'] > 0):
            signal = "🟢 ¡SEÑAL LONG ACTIVA POR BARRIDO DE PISCINA INFERIOR!"
        elif (live['high'] > u_p and price < u_p and vol_r >= vol_req and delta < 0) or (last_closed['high'] > last_closed['u_pool'] and last_closed['close'] < last_closed['u_pool'] and last_closed['vol_ratio'] >= vol_req and last_closed['delta'] < 0):
            signal = "🔴 ¡SEÑAL SHORT ACTIVA POR BARRIDO DE PISCINA SUPERIOR!"
            
        action_plan = (
            f"• **Plan LONG (Barrido Inferior):** Si mecha bajo **${l_p:,.2f}** y cierra encima con Delta > 0 -> Entrada: ~**${l_p:,.2f}** | SL: **${sl_long:,.2f}** | TP ({int(tp_ratio*100)}%): **${tp_long:,.2f}** | Posición: **${pos_l_usd:,.0f}**\n"
            f"  • **Plan SHORT (Barrido Superior):** Si mecha sobre **${u_p:,.2f}** y cierra debajo con Delta < 0 -> Entrada: ~**${u_p:,.2f}** | SL: **${sl_short:,.2f}** | TP ({int(tp_ratio*100)}%): **${tp_short:,.2f}** | Posición: **${pos_s_usd:,.0f}**"
        )
        
    return {
        'name': name,
        'symbol': symbol,
        'tf': tf,
        'ts': live['timestamp'],
        'price': price,
        'u_pool': u_p,
        'l_pool': l_p,
        'dist_up_pct': dist_up_pct,
        'dist_dn_pct': dist_dn_pct,
        'ema_50': e50,
        'ema_200': e200,
        'adx': adx,
        'atr': atr,
        'vol_ratio': vol_r,
        'delta': delta,
        'funding_pct': fr * 100,
        'regime': regime,
        'signal': signal,
        'action_plan': action_plan
    }

def main():
    print("=" * 90)
    print(" TAREA 4: ESCÁNER EN TIEMPO REAL BINANCE (PANEL OPERATIVO DE LAS 4 ESTRATEGIAS)")
    print("=" * 90)
    
    engines = [
        ("1. BTC 4H Súper-Maestra Híbrida (35% Cap)", "BTCUSDT", "4H", 20, 28, 1.4, 0.85, 3500.0),
        ("2. BTC 1H Barrido Liquidez L72 (25% Cap)", "BTCUSDT", "1H", 72, 25, 1.3, 0.99, 2500.0),
        ("3. BTC 12H Macro Trend Trailing (25% Cap)", "BTCUSDT", "12H", 25, 25, 1.2, 0.75, 2500.0),
        ("4. ETH 4H Híbrida Piscina 18b (15% Cap)", "ETHUSDT", "4H", 18, 28, 1.2, 0.75, 1500.0),
    ]
    
    now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    md = f"# PANEL OPERATIVO EN TIEMPO REAL (Escáner Binance)\n\n"
    md += f"*Última conexión en vivo a Binance API*: **{now_str}** | *Cuenta Base de Referencia*: **$10,000.00**\n\n"
    md += "| Motor | Par / TF | Precio Actual | Piscina Inferior (Soporte) | Piscina Superior (Resistencia) | ADX | Funding Rate (8h) | Estado de Señal |\n"
    md += "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n"
    
    details_md = "\n## Hoja de Ruta Operativa Detallada por Motor\n\n"
    
    for name, sym, tf, lb, adx_th, vol_req, tp_r, alloc in engines:
        st = evaluate_engine_status(name, sym, tf, lb, adx_th, vol_req, tp_r, alloc)
        md += f"| **{st['name']}** | `{sym}` `{tf}` | **${st['price']:,.2f}** | **${st['l_pool']:,.2f}** (-{st['dist_dn_pct']:.2f}%) | **${st['u_pool']:,.2f}** (+{st['dist_up_pct']:.2f}%) | {st['adx']:.1f} | `{st['funding_pct']:+.4f}%` | {st['signal']} |\n"
        
        details_md += f"### {st['name']} (`{sym}` - `{tf}`)\n"
        details_md += f"- **Precio en vivo:** `${st['price']:,.2f}` | **EMA 50:** `${st['ema_50']:,.2f}` | **EMA 200:** `${st['ema_200']:,.2f}`\n"
        details_md += f"- **Régimen actual:** `{st['regime']}` | **Volumen vela actual:** `{st['vol_ratio']:.2f}x` media | **Delta Taker:** `{st['delta']:+.2f}`\n"
        details_md += f"- **Piscina Superior ({lb} velas):** `${st['u_pool']:,.2f}` (a `+{st['dist_up_pct']:.2f}%`) | **Piscina Inferior ({lb} velas):** `${st['l_pool']:,.2f}` (a `-{st['dist_dn_pct']:.2f}%`)\n"
        details_md += f"- **Estado:** **{st['signal']}**\n"
        details_md += f"- ** Niveles de Ejecución:**\n  {st['action_plan']}\n\n"
        
        print(f"\n[{st['name']}] -> Precio: ${st['price']:,.2f} | Régimen: {st['regime']}")
        print(f"  Piscina Inf: ${st['l_pool']:,.2f} (-{st['dist_dn_pct']:.2f}%) | Piscina Sup: ${st['u_pool']:,.2f} (+{st['dist_up_pct']:.2f}%) | Funding: {st['funding_pct']:+.4f}%")
        print(f"  Estado: {st['signal']}")
        print(f"  {st['action_plan']}")
        
    full_md = md + details_md
    OUT_MD.write_text(full_md, encoding="utf-8")
    print(f"\nPanel operativo guardado en {OUT_MD}")

if __name__ == '__main__':
    main()

