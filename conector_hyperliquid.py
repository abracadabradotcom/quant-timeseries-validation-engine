"""
CONECTOR OFICIAL HYPERLIQUID L1 (INFO & EJECUCIÓN AUTOMÁTICA 24/7)
==================================================================
- Lee en tiempo real el balance y las posiciones abiertas vía Hyperliquid Info API.
- Firma y ejecuta órdenes reales en Hyperliquid Mainnet usando una API Wallet
  delegada (`HL_API_WALLET_ADDRESS`) en nombre de la Master Wallet (`HL_MASTER_WALLET_ADDRESS`).
- Coloca automáticamente el Stop Loss (SL) y Take Profit (TP) nativos
  (reduce_only=True) en el libro de Hyperliquid L1 al abrir cada posición.
- Soporta cierre automático de emergencia por Giro de Delta al 65% del TP.
"""
import os
import sys
import time
import json
import math
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HL_INFO_URL = "https://api.hyperliquid.xyz/info"

def _hl_post(payload_dict):
    payload = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        HL_INFO_URL,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=8) as resp:
        return json.loads(resp.read().decode("utf-8"))

def load_env():
    env_path = Path(__file__).parent / ".env"
    cfg = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
    # Permitir variables de entorno de GitHub Actions
    for k in ["HL_API_PRIVATE_KEY", "HL_MASTER_WALLET_ADDRESS", "HL_API_WALLET_ADDRESS", "MODO_EJECUCION"]:
        if os.environ.get(k) and not cfg.get(k):
            cfg[k] = os.environ[k]
    return cfg

def resolve_master_wallet(address: str) -> str:
    if not address or not address.startswith("0x"):
        return address
    try:
        role_data = _hl_post({"type": "userRole", "user": address})
        if role_data.get("role") == "agent" and role_data.get("data", {}).get("user"):
            return role_data["data"]["user"]
    except Exception:
        pass
    return address

def get_hl_account_state(wallet_address: str = None):
    cfg = load_env()
    addr = wallet_address or cfg.get("HL_MASTER_WALLET_ADDRESS") or cfg.get("HL_API_WALLET_ADDRESS")
    master_addr = resolve_master_wallet(addr)
    if not master_addr or not master_addr.startswith("0x"):
        return None
    try:
        perp_data = _hl_post({"type": "clearinghouseState", "user": master_addr})
        spot_data = _hl_post({"type": "spotClearinghouseState", "user": master_addr})

        margin = perp_data.get("marginSummary", {})
        perp_val = float(margin.get("accountValue", 0.0))
        total_margin_used = float(margin.get("totalMarginUsed", 0.0))
        withdrawable = float(perp_data.get("withdrawable", 0.0))

        spot_usdc = 0.0
        spot_hold = 0.0
        for b in spot_data.get("balances", []):
            if b.get("coin") == "USDC":
                spot_usdc = float(b.get("total", 0.0))
                spot_hold = float(b.get("hold", 0.0))

        total_equity_usdc = perp_val + spot_usdc if perp_val == 0 else max(perp_val, spot_usdc)
        available_usdc = max(0.0, spot_usdc - spot_hold) if spot_usdc > 0 else max(0.0, withdrawable)

        positions = []
        for p_wrap in perp_data.get("assetPositions", []):
            p = p_wrap.get("position", {})
            szi = float(p.get("szi", 0.0))
            if abs(szi) > 0:
                positions.append({
                    "coin": p.get("coin", ""),
                    "size": szi,
                    "side": "LONG" if szi > 0 else "SHORT",
                    "entry_px": float(p.get("entryPx", 0.0)),
                    "unrealized_pnl": float(p.get("unrealizedPnl", 0.0)),
                    "leverage": p.get("leverage", {}).get("value", 1),
                    "liquidation_px": p.get("liquidationPx"),
                })

        total_unrealized = sum(p["unrealized_pnl"] for p in positions)
        realized_cash_usdc = total_equity_usdc - total_unrealized

        return {
            "master_wallet": master_addr,
            "account_value_usdc": total_equity_usdc,
            "realized_cash_usdc": realized_cash_usdc,
            "total_unrealized_pnl": total_unrealized,
            "perp_value_usdc": perp_val,
            "spot_usdc": spot_usdc,
            "available_usdc": available_usdc,
            "margin_used": total_margin_used if total_margin_used > 0 else spot_hold,
            "withdrawable": available_usdc,
            "positions": positions,
        }
    except Exception:
        return None

def get_hl_mid_prices():
    try:
        data = _hl_post({"type": "allMids"})
        return {k: float(v) for k, v in data.items()}
    except Exception:
        return {}

def _write_json_atomic(path: Path, data) -> None:
    """Escribe un archivo JSON de forma atómica (tmp + os.replace) evitando corrupción ante cortes."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)

def _get_sz_decimals_map(ex) -> dict:
    """Devuelve mapa {COIN: szDecimals} consultando el metadato de Hyperliquid."""
    res = {}
    try:
        meta = ex.info.meta()
        for asset_info in meta.get("universe", []):
            name = str(asset_info.get("name", "")).upper()
            if name:
                res[name] = int(asset_info.get("szDecimals", 2))
    except Exception:
        pass
    return res

def _round_hl_px(px: float, sz_decimals: int = 0) -> float:
    """Redondea el precio a 5 cifras significativas y máximo (6 - szDecimals) decimales en Hyperliquid L1."""
    if px <= 0:
        return 0.0
    max_dec = max(0, 6 - int(sz_decimals))
    return round(float(f"{px:.5g}"), max_dec)

def get_exchange_client():
    """Inicializa el cliente autenticado de Hyperliquid con la API Wallet."""
    import eth_account
    from hyperliquid.exchange import Exchange
    from hyperliquid.utils import constants

    cfg = load_env()
    priv_key = cfg.get("HL_API_PRIVATE_KEY", "")
    master_addr = cfg.get("HL_MASTER_WALLET_ADDRESS") or resolve_master_wallet(cfg.get("HL_API_WALLET_ADDRESS", ""))
    if not priv_key or not master_addr:
        return None, None
    acct = eth_account.Account.from_key(priv_key)
    ex = Exchange(acct, constants.MAINNET_API_URL, account_address=master_addr)
    return ex, master_addr

def init_portfolio_leverages(coins=("SOL", "BTC", "XRP", "BNB", "ETH", "ADA", "SUI"), leverage=5):
    """Preconfigura el apalancamiento aislado (Isolated 5x) en Hyperliquid para todas las monedas del portfolio."""
    ex, _ = get_exchange_client()
    if not ex:
        return False
    results = {}
    for c in coins:
        try:
            res = ex.update_leverage(leverage, c, is_cross=False)
            results[c] = res.get("status", "err")
        except Exception as e:
            results[c] = str(e)
    return results

def execute_hyperliquid_signal(symbol_usdt: str, direction: str, notional_usd: float, sl_price: float, tp_price: float = None, leverage: int = 3, candle_id: str = ""):
    """
    Abre una posición real en Hyperliquid (si no hay ya una abierta en esa moneda ni se ha
    ejecutado ya en la misma vela) y coloca inmediatamente la orden nativa Stop Market en L1
    (y Take Profit solo si `tp_price` está definido; en Donchian 4H las ganancias corren sin techo).
    """
    coin = symbol_usdt.replace("USDT", "").replace("USDC", "").upper()
    lock_file = Path(__file__).parent / "ultimas_senales_ejecutadas.json"
    locks = {}
    if lock_file.exists():
        try:
            locks = json.loads(lock_file.read_text(encoding="utf-8"))
        except Exception:
            locks = {}

    if candle_id and locks.get(coin) == candle_id:
        return {"ok": False, "reason": f"Señal de {coin} ya procesada en esta vela ({candle_id})"}

    state = get_hl_account_state()
    if not state:
        return {"ok": False, "reason": "No se pudo leer el estado de la cuenta Hyperliquid"}

    # Protección anti-duplicados: máximo 1 posición por moneda (hasta 6 mangas independientes del Core 6)
    for p in state["positions"]:
        if p["coin"].upper() == coin:
            return {"ok": False, "reason": f"Ya existe una posición {p['side']} abierta en {coin}"}

    same_dir_count = sum(1 for p in state["positions"] if p["side"].upper() == direction.upper())
    if same_dir_count >= 6:
        return {"ok": False, "reason": f"Tope de cartera alcanzado ({same_dir_count}/6 mangas abiertas)"}

    ex, _ = get_exchange_client()
    if not ex:
        return {"ok": False, "reason": "Falta HL_API_PRIVATE_KEY en .env"}

    try:
        mids = get_hl_mid_prices()
        mid_px = mids.get(coin, 0.0)
        if mid_px <= 0:
            return {"ok": False, "reason": f"Precio mid no disponible para {coin}"}

        is_buy = (direction.upper() == "LONG")

        # Guardia matemática de SL (mínimo 1.5% de distancia respecto a entrada, paridad 1:1 con verificador_nucleo_donchian_4h.py)
        if is_buy:
            if sl_price >= mid_px * 0.985:
                sl_price = mid_px * 0.985
            if tp_price is not None and tp_price > 0 and tp_price <= mid_px * 1.022:
                tp_price = mid_px * 1.032
        else:
            if sl_price <= mid_px * 1.015:
                sl_price = mid_px * 1.015
            if tp_price is not None and tp_price > 0 and tp_price >= mid_px * 0.978:
                tp_price = mid_px * 0.968

        # 1. Asegurar apalancamiento aislado conservador (3x por defecto)
        ex.update_leverage(leverage, coin, is_cross=False)

        # 2. Obtener decimales de tamaño (szDecimals)
        sz_decimals = _get_sz_decimals_map(ex).get(coin, 2)

        avail_cap = max(12.0, state.get("available_usdc", state["account_value_usdc"]) * leverage * 0.90)
        safe_notional = min(notional_usd, 250.0, avail_cap)
        if safe_notional < 12.0:
            return {"ok": False, "reason": f"Nocional calculado (${safe_notional:.2f}) inferior al mínimo de Hyperliquid ($12.00)"}
        raw_sz = safe_notional / mid_px
        sz = round(raw_sz, sz_decimals)
        if sz * mid_px < 11.0:
            return {"ok": False, "reason": f"Tamaño redondeado ({sz} {coin}) inferior al mínimo de Hyperliquid"}

        # 3. Ejecutar entrada a mercado con protección de slippage (0.5%)
        order_res = ex.market_open(coin, is_buy, sz, None, 0.005)
        if order_res.get("status") != "ok":
            return {"ok": False, "reason": f"Fallo en market_open: {order_res}"}

        locks[coin] = candle_id or f"{coin}_{int(time.time())}"
        locks[f"{coin}_ORIG_OPEN_TS"] = time.time()
        locks[f"{coin}_ORIG_ENTRY_PX"] = float(mid_px)
        locks[f"{coin}_PYRAMIDED"] = False
        _write_json_atomic(lock_file, locks)

        # 4. Colocar Stop Loss nativo en Hyperliquid L1 (reduce_only=True)
        sl_px_clean = _round_hl_px(sl_price, sz_decimals)
        sl_limit_px = _round_hl_px(sl_px_clean * (0.95 if is_buy else 1.05), sz_decimals)
        sl_order_type = {"trigger": {"triggerPx": sl_px_clean, "isMarket": True, "tpsl": "sl"}}
        sl_res = ex.order(coin, not is_buy, sz, sl_limit_px, sl_order_type, reduce_only=True)
        sl_status = sl_res.get("status") if isinstance(sl_res, dict) else "error"
        if sl_status != "ok":
            # Reintento de emergencia al 1.5% si el nivel inicial fue rechazado por tick/rango
            fallback_sl = _round_hl_px(mid_px * (0.985 if is_buy else 1.015), sz_decimals)
            fallback_limit = _round_hl_px(fallback_sl * (0.95 if is_buy else 1.05), sz_decimals)
            sl_order_type = {"trigger": {"triggerPx": fallback_sl, "isMarket": True, "tpsl": "sl"}}
            sl_res_retry = ex.order(coin, not is_buy, sz, fallback_limit, sl_order_type, reduce_only=True)
            if isinstance(sl_res_retry, dict) and sl_res_retry.get("status") == "ok":
                sl_px_clean = fallback_sl
                sl_status = "ok_retry"

        # 5. Colocar Take Profit nativo SOLO si `tp_price` fue especificado (None = tendencia libre con Trailing Stop Donchian)
        tp_px_clean = None
        tp_status = "UNCAPPED_TRAILING"
        if tp_price is not None and tp_price > 0:
            tp_px_clean = _round_hl_px(tp_price, sz_decimals)
            tp_limit_px = _round_hl_px(tp_px_clean * (0.95 if is_buy else 1.05), sz_decimals)
            tp_order_type = {"trigger": {"triggerPx": tp_px_clean, "isMarket": True, "tpsl": "tp"}}
            tp_res = ex.order(coin, not is_buy, sz, tp_limit_px, tp_order_type, reduce_only=True)
            tp_status = tp_res.get("status") if isinstance(tp_res, dict) else "error"

        return {
            "ok": True,
            "coin": coin,
            "side": direction.upper(),
            "sz": sz,
            "notional_usd": round(sz * mid_px, 2),
            "entry_px": mid_px,
            "sl_px": sl_px_clean,
            "tp_px": tp_px_clean,
            "sl_status": sl_status,
            "tp_status": tp_status,
        }
    except Exception as e:
        return {"ok": False, "reason": str(e)}

def _record_coin_close_ts(coin: str):
    lock_file = Path(__file__).parent / "ultimas_senales_ejecutadas.json"
    locks = {}
    if lock_file.exists():
        try:
            locks = json.loads(lock_file.read_text(encoding="utf-8"))
        except Exception:
            locks = {}
    c_up = coin.upper()
    locks[f"{c_up}_LAST_CLOSE_TS"] = time.time()
    locks.pop(f"{c_up}_ORIG_OPEN_TS", None)
    locks.pop(f"{c_up}_ORIG_ENTRY_PX", None)
    locks.pop(f"{c_up}_PYRAMIDED", None)
    try:
        _write_json_atomic(lock_file, locks)
    except Exception:
        pass


def close_hyperliquid_position_on_delta_reversal(
    symbol_usdt: str,
    c_open: float = 0.0,
    c_close: float = 0.0,
    c_high: float = 0.0,
    c_low: float = 0.0,
    c_delta: float = 0.0,
    c_vr: float = 0.0,
):
    """
    Cierra automáticamente a mercado una posición SOLO si:
    1) Lleva abierta al menos desde antes de la vela cerrada (o ya supera >= 65% en precio actual) y está en ganancia neta (> $2.50 USDC).
    2) Ha alcanzado >= 65% del recorrido desde `orig_entry_px` hacia su Take Profit (`tp_px`).
    3) La vela de 1H recién cerrada muestra un giro de Order-Flow Delta EN CONTRA de la dirección abierta con volumen >= 1.3x.
    """
    coin = symbol_usdt.replace("USDT", "").replace("USDC", "").upper()
    state = get_hl_account_state()
    if not state:
        return None
    master_addr = state["master_wallet"]
    open_orders = []
    try:
        open_orders = _hl_post({"type": "frontendOpenOrders", "user": master_addr}) or []
    except Exception:
        open_orders = []

    lock_file = Path(__file__).parent / "ultimas_senales_ejecutadas.json"
    locks = {}
    if lock_file.exists():
        try:
            locks = json.loads(lock_file.read_text(encoding="utf-8"))
        except Exception:
            locks = {}

    mids = get_hl_mid_prices()
    for p in state["positions"]:
        if p["coin"].upper() != coin or p["unrealized_pnl"] <= 2.50:
            continue
        is_long = (p["side"].upper() == "LONG")
        # Verificar que el giro de vela y delta sea realmente EN CONTRA de nuestra posición
        if is_long and not (c_close < c_open and c_delta < 0 and c_vr >= 1.3):
            return None
        if (not is_long) and not (c_close > c_open and c_delta > 0 and c_vr >= 1.3):
            return None

        entry_px = float(locks.get(f"{coin}_ORIG_ENTRY_PX", p["entry_px"]))
        orig_open_ts = float(locks.get(f"{coin}_ORIG_OPEN_TS", 0.0))
        # Modo Ultra-Pesimista: prohibido cerrar por Delta en la vela de entrada (< 50 min de antigüedad si conocemos el ts)
        if orig_open_ts > 0 and (time.time() - orig_open_ts) < 3000:
            return None

        cur_px = float(mids.get(coin, c_close or entry_px))
        # Si la posición ya estaba abierta durante toda la vela de 1H cerrada, el máximo/mínimo de esa vela cuenta para el 65%
        was_open_full_bar = (orig_open_ts == 0.0) or ((time.time() - orig_open_ts) >= 3500)
        if is_long:
            best_px = max(cur_px, c_high) if (was_open_full_bar and c_high > 0) else cur_px
        else:
            best_px = min(cur_px, c_low) if (was_open_full_bar and c_low > 0) else cur_px

        # Buscar TP nativo de esta moneda en frontendOpenOrders
        tp_px = None
        for o in open_orders:
            if o.get("coin", "").upper() == coin and o.get("reduceOnly") and o.get("isTrigger") and "Profit" in str(o.get("orderType", "")):
                trig = float(o.get("triggerPx", 0.0))
                if trig > 0:
                    tp_px = trig
                    break
        if tp_px is None:
            tp_px = entry_px * (1.035 if is_long else 0.965)

        prog = ((best_px - entry_px) / max(tp_px - entry_px, 1e-8)) if is_long else ((entry_px - best_px) / max(entry_px - tp_px, 1e-8))
        if prog >= 0.65:
            ex, _ = get_exchange_client()
            if ex:
                res = ex.market_close(coin)
                _record_coin_close_ts(coin)
                ensure_all_positions_have_sl()
                return {"closed": True, "coin": coin, "pnl": p["unrealized_pnl"], "prog_pct": round(prog * 100, 1), "res": res}
    return None


def pyramid_hyperliquid_position(symbol_usdt: str, atr: float, add_ratio: float = 0.60, trigger_atr: float = 1.35):
    """
    Piramidación cuantitativa validada en Walk-Forward Modo Ultra-Pesimista (IS + OOS, Calmar 37.01):
    1) Prohibido re-piramidar más de 1 vez por ciclo de operación (`{coin}_PYRAMIDED` booleano por trade,
       evitando que el cambio de `entry_px` medio en Hyperliquid dispare piramidaciones infinitas).
    2) Prohibido piramidar en la misma vela de apertura (`age >= 50 min` si se registró `_ORIG_OPEN_TS`).
    3) Mide `+1.35 * ATR` desde el precio de entrada original (`_ORIG_ENTRY_PX`) y sincroniza SL/TP al nuevo `sz`.
    """
    coin = symbol_usdt.replace("USDT", "").replace("USDC", "").upper()
    if atr <= 0:
        return None
    lock_file = Path(__file__).parent / "ultimas_senales_ejecutadas.json"
    locks = {}
    if lock_file.exists():
        try:
            locks = json.loads(lock_file.read_text(encoding="utf-8"))
        except Exception:
            locks = {}

    if locks.get(f"{coin}_PYRAMIDED", False):
        return None

    orig_open_ts = float(locks.get(f"{coin}_ORIG_OPEN_TS", 0.0))
    if orig_open_ts > 0 and (time.time() - orig_open_ts) < 3000:
        return None

    state = get_hl_account_state()
    if not state:
        return None
    mids = get_hl_mid_prices()
    mid_px = float(mids.get(coin, 0.0))
    if mid_px <= 0:
        return None

    for p in state["positions"]:
        if p["coin"].upper() != coin:
            continue
        is_long = (p["side"].upper() == "LONG")
        entry_px = float(locks.get(f"{coin}_ORIG_ENTRY_PX", p["entry_px"]))
        cur_sz = abs(float(p["size"]))
        lev_cur = max(1.0, float(p.get("leverage", 5)))

        # Compatibilidad hacia atrás por si existía la clave antigua
        if locks.get(f"{coin}_PYR_ENTRY_{round(float(p['entry_px']), 4)}"):
            locks[f"{coin}_PYRAMIDED"] = True
            _write_json_atomic(lock_file, locks)
            return None

        fav_move = (mid_px - entry_px) if is_long else (entry_px - mid_px)
        if fav_move < trigger_atr * atr:
            return None

        avail_cap_usd = state.get("available_usdc", 0.0) * lev_cur * 0.88
        target_add_usd = min(cur_sz * mid_px * add_ratio, avail_cap_usd)
        if target_add_usd < 12.0:
            return None

        ex, _ = get_exchange_client()
        if not ex:
            return None
        try:
            sz_decimals = _get_sz_decimals_map(ex).get(coin, 2)
            add_sz = round(target_add_usd / mid_px, sz_decimals)
            if add_sz * mid_px < 12.0:
                return None

            order_res = ex.market_open(coin, is_long, add_sz, None, 0.005)
            if order_res.get("status") != "ok":
                return None

            locks[f"{coin}_PYRAMIDED"] = True
            if f"{coin}_ORIG_ENTRY_PX" not in locks:
                locks[f"{coin}_ORIG_ENTRY_PX"] = entry_px
            if f"{coin}_ORIG_OPEN_TS" not in locks:
                locks[f"{coin}_ORIG_OPEN_TS"] = time.time() - 3600.0
            _write_json_atomic(lock_file, locks)

            # Sincronizar el tamaño (sz) de las órdenes SL y TP nativas existentes al nuevo tamaño total
            ensure_all_positions_have_sl()
            return {
                "ok": True,
                "coin": coin,
                "side": p["side"],
                "add_sz": add_sz,
                "add_usd": round(add_sz * mid_px, 2),
                "new_total_sz": round(cur_sz + add_sz, sz_decimals),
                "upnl": p["unrealized_pnl"],
            }
        except Exception:
            return None
    return None


def prune_stagnant_positions(atr_map: dict, prune_hours: float = 24.0, max_hours: float = 48.0):
    """
    Poda Temporal de posiciones estancadas (Validado en Walk-Forward):
    - Si una posición lleva abierta >= 24h y su avance es < +0.5R (o lleva >= 48h abierta),
      la cierra a mercado para liberar la bala.
    """
    state = get_hl_account_state()
    if not state or not state["positions"]:
        return []
    master_addr = state["master_wallet"]
    try:
        fills = _hl_post({"type": "userFills", "user": master_addr}) or []
    except Exception:
        return []

    # Determinar el timestamp de apertura original de cada moneda activa (sin reiniciar por piramidación)
    lock_file = Path(__file__).parent / "ultimas_senales_ejecutadas.json"
    locks = {}
    if lock_file.exists():
        try:
            locks = json.loads(lock_file.read_text(encoding="utf-8"))
        except Exception:
            locks = {}

    open_ts_by_coin = {}
    for c_p in [p["coin"].upper() for p in state["positions"]]:
        if f"{c_p}_ORIG_OPEN_TS" in locks:
            open_ts_by_coin[c_p] = float(locks[f"{c_p}_ORIG_OPEN_TS"])
            continue
        # Buscar en userFills hacia atrás hasta el último Close de esa moneda, y tomar el primer Open posterior
        last_open_before_close = None
        for f in fills:
            c = str(f.get("coin", "")).upper()
            if c != c_p:
                continue
            d = str(f.get("dir", ""))
            if d.startswith("Close"):
                break
            if d.startswith("Open"):
                last_open_before_close = int(f.get("time", 0)) / 1000.0
        if last_open_before_close:
            open_ts_by_coin[c_p] = last_open_before_close

    now_s = time.time()
    mids = get_hl_mid_prices()
    ex, _ = get_exchange_client()
    if not ex:
        return []

    pruned_msgs = []
    for p in state["positions"]:
        c = p["coin"].upper()
        t_open = open_ts_by_coin.get(c)
        if not t_open:
            continue
        age_h = (now_s - t_open) / 3600.0
        if age_h < prune_hours:
            continue

        is_long = (p["side"].upper() == "LONG")
        entry_px = float(p["entry_px"])
        cur_px = float(mids.get(c, entry_px))
        atr = float(atr_map.get(c, entry_px * 0.01))
        r_dist = max(1.8 * atr, entry_px * 0.015)
        gain = (cur_px - entry_px) if is_long else (entry_px - cur_px)

        if gain < 0.5 * r_dist or age_h >= max_hours:
            try:
                ex.market_close(c)
                _record_coin_close_ts(c)
                pruned_msgs.append(
                    f"⏱️ *PODA TEMPORAL ({age_h:.1f}h) EN {c}:* Posición estancada cerrada (`${p['unrealized_pnl']:+.2f} USDC`) para liberar bala"
                )
            except Exception:
                pass

    if pruned_msgs:
        ensure_all_positions_have_sl()
    return pruned_msgs

def ensure_all_positions_have_sl(default_sl_pct: float = 0.018):
    """
    GUARDIÁN NOCTURNO AUTO-REPARADOR + LIMPIADOR DE ÓRDENES HUÉRFANAS:
    1. Si una moneda ya NO tiene posición abierta pero dejó órdenes SL/TP colgadas, las cancela.
    2. Si una posición abierta no tiene orden de Stop Loss nativa activa, la coloca al instante.
    """
    state = get_hl_account_state()
    if not state:
        return []
    master_addr = state["master_wallet"]
    try:
        open_orders = _hl_post({"type": "frontendOpenOrders", "user": master_addr})
    except Exception:
        return []

    active_coins = {p["coin"].upper() for p in state["positions"]}
    ex, _ = get_exchange_client()

    # Limpiar claves de estado de posiciones cerradas en ultimas_senales_ejecutadas.json
    lock_file = Path(__file__).parent / "ultimas_senales_ejecutadas.json"
    if lock_file.exists():
        try:
            locks = json.loads(lock_file.read_text(encoding="utf-8"))
            dirty = False
            for k_lock in list(locks.keys()):
                for suffix in ("_ORIG_OPEN_TS", "_ORIG_ENTRY_PX", "_PYRAMIDED"):
                    if k_lock.endswith(suffix):
                        c_name = k_lock[: -len(suffix)]
                        if c_name not in active_coins:
                            if suffix == "_ORIG_OPEN_TS":
                                locks[f"{c_name}_LAST_CLOSE_TS"] = locks.get(f"{c_name}_LAST_CLOSE_TS", time.time())
                            locks.pop(k_lock, None)
                            dirty = True
            if dirty:
                _write_json_atomic(lock_file, locks)
        except Exception:
            pass

    # 1. Cancelar órdenes SL/TP huérfanas de monedas que ya se cerraron
    if ex and open_orders:
        for o in open_orders:
            c_ord = o.get("coin", "").upper()
            oid = o.get("oid")
            if o.get("reduceOnly") and c_ord not in active_coins and oid is not None:
                try:
                    ex.cancel(c_ord, int(oid))
                except Exception:
                    pass

    if not state["positions"] or not ex:
        return []

    # Separar estrictamente órdenes Stop Market (SL), Take Profit Market (TP) y mallas Limit manuales
    coins_with_sl = {}
    coins_with_tp = {}
    coins_with_manual_grid = set()
    for o in open_orders:
        c_ord = o.get("coin", "").upper()
        if not o.get("reduceOnly") and not o.get("isTrigger"):
            coins_with_manual_grid.add(c_ord)
            continue
        if not (o.get("reduceOnly") and o.get("isTrigger")):
            continue
        otype_str = str(o.get("orderType", ""))
        if "Stop" in otype_str:
            coins_with_sl[c_ord] = o
        elif "Profit" in otype_str:
            coins_with_tp[c_ord] = o

    mids = get_hl_mid_prices()
    sz_dec_map = _get_sz_decimals_map(ex)
    repaired = []
    for p in state["positions"]:
        coin = p["coin"].upper()
        is_long = (p["side"] == "LONG")
        entry_px = float(p["entry_px"])
        sz = abs(float(p["size"]))
        sz_dec = sz_dec_map.get(coin, 2)
        mid_px = float(mids.get(coin, 0.0))

        # No pisar posiciones manuales / grid activas (tienen órdenes Limit de entrada abiertas y no pertenecen a Donchian)
        if coin in coins_with_manual_grid and coin not in coins_with_sl:
            continue

        # A. Verificar existencia y sincronización exacta de tamaño (`sz`) del Stop Loss nativo
        if coin not in coins_with_sl:
            # Anclar el SL de emergencia por debajo/encima de mid_px si el mercado ya cruzó entry_px * (1 - sl_pct)
            if is_long:
                raw_sl = entry_px * (1.0 - default_sl_pct)
                if mid_px > 0 and raw_sl >= mid_px * 0.996:
                    raw_sl = mid_px * (1.0 - default_sl_pct)
            else:
                raw_sl = entry_px * (1.0 + default_sl_pct)
                if mid_px > 0 and raw_sl <= mid_px * 1.004:
                    raw_sl = mid_px * (1.0 + default_sl_pct)
            sl_px = _round_hl_px(raw_sl, sz_dec)
            sl_limit = _round_hl_px(sl_px * (0.95 if is_long else 1.05), sz_dec)
            sl_order_type = {"trigger": {"triggerPx": sl_px, "isMarket": True, "tpsl": "sl"}}
            try:
                res = ex.order(coin, not is_long, sz, sl_limit, sl_order_type, reduce_only=True)
                if isinstance(res, dict) and res.get("status") == "ok":
                    repaired.append(f"🛡️ SL Auto-Reparado en {coin} ({p['side']}) @ ${sl_px} (ok)")
                else:
                    repaired.append(f"⚠️ SL rechazado al reparar {coin}: {res}")
            except Exception as e:
                repaired.append(f"⚠️ Error reparando SL en {coin}: {e}")
        else:
            sl_ord = coins_with_sl[coin]
            ord_sz = float(sl_ord.get("sz", 0.0))
            trig_px = _round_hl_px(float(sl_ord.get("triggerPx", 0.0)), sz_dec)
            if trig_px > 0 and abs(ord_sz - sz) > max(1e-6, sz * 0.02):
                try:
                    ex.cancel(coin, int(sl_ord["oid"]))
                    sl_limit = _round_hl_px(trig_px * (0.95 if is_long else 1.05), sz_dec)
                    sl_order_type = {"trigger": {"triggerPx": trig_px, "isMarket": True, "tpsl": "sl"}}
                    res_sync = ex.order(coin, not is_long, sz, sl_limit, sl_order_type, reduce_only=True)
                    if isinstance(res_sync, dict) and res_sync.get("status") == "ok":
                        repaired.append(f"🔄 SL Sincronizado en {coin}: tamaño actualizado `{ord_sz}` ➔ `{sz}` @ `${trig_px}`")
                    else:
                        repaired.append(f"⚠️ SL Sync rechazado en {coin}: {res_sync}")
                except Exception as e:
                    repaired.append(f"⚠️ Error sincronizando tamaño SL en {coin}: {e}")

        # B. Si existe un Take Profit nativo previo (ej. posición legada), sincronizar su tamaño `sz`,
        # pero NUNCA crear un TP artificial en posiciones Donchian 4H que operan sin techo con Trailing Stop.
        if coin in coins_with_tp:
            tp_ord = coins_with_tp[coin]
            tp_ord_sz = float(tp_ord.get("sz", 0.0))
            tp_trig_px = _round_hl_px(float(tp_ord.get("triggerPx", 0.0)), sz_dec)
            if tp_trig_px > 0 and abs(tp_ord_sz - sz) > max(1e-6, sz * 0.02):
                try:
                    ex.cancel(coin, int(tp_ord["oid"]))
                    tp_limit = _round_hl_px(tp_trig_px * (0.95 if is_long else 1.05), sz_dec)
                    tp_order_type = {"trigger": {"triggerPx": tp_trig_px, "isMarket": True, "tpsl": "tp"}}
                    ex.order(coin, not is_long, sz, tp_limit, tp_order_type, reduce_only=True)
                    repaired.append(f"🔄 TP Sincronizado en {coin}: tamaño actualizado `{tp_ord_sz}` ➔ `{sz}` @ `${tp_trig_px}`")
                except Exception as e:
                    repaired.append(f"⚠️ Error sincronizando tamaño TP en {coin}: {e}")

    return repaired


def ratchet_donchian_stop_loss(symbol_usdt: str, candidate_sl_px: float) -> dict:
    """
    Actualiza monotónicamente al alza el Stop Market nativo en Hyperliquid L1 (Paridad 1:1 con
    `verificador_nucleo_donchian_4h.py`):
    - Solo sube el SL si `candidate_sl_px > cur_sl_px * 1.002` y está por debajo del precio mid actual (`* 0.996`).
    - Coloca PRIMERO el nuevo Stop Market y SOLO tras confirmar `status == 'ok'` cancela el antiguo,
      garantizando 0 milisegundos sin protección en Hyperliquid L1.
    """
    coin = symbol_usdt.replace("USDT", "").replace("USDC", "").upper()
    if candidate_sl_px <= 0:
        return {"updated": False}
    state = get_hl_account_state()
    if not state or not state["positions"]:
        return {"updated": False}
    pos_match = next((p for p in state["positions"] if p["coin"].upper() == coin and p["side"] == "LONG"), None)
    if not pos_match:
        return {"updated": False}

    mids = get_hl_mid_prices()
    mid_px = float(mids.get(coin, 0.0))
    if mid_px <= 0 or candidate_sl_px >= mid_px * 0.996:
        return {"updated": False}

    try:
        open_orders = _hl_post({"type": "frontendOpenOrders", "user": state["master_wallet"]}) or []
    except Exception:
        return {"updated": False}

    if any(o.get("coin", "").upper() == coin and not o.get("reduceOnly") and not o.get("isTrigger") for o in open_orders):
        return {"updated": False}

    sl_orders = [
        o for o in open_orders
        if o.get("coin", "").upper() == coin and o.get("reduceOnly") and o.get("isTrigger") and "Stop" in str(o.get("orderType", ""))
    ]
    if not sl_orders:
        return {"updated": False}

    ex, _ = get_exchange_client()
    if not ex:
        return {"updated": False}

    sz_dec = _get_sz_decimals_map(ex).get(coin, 2)
    cur_sl_ord = max(sl_orders, key=lambda x: float(x.get("triggerPx", 0.0)))
    cur_sl_px = float(cur_sl_ord.get("triggerPx", 0.0))
    new_sl_clean = _round_hl_px(candidate_sl_px, sz_dec)
    if new_sl_clean <= cur_sl_px * 1.002:
        return {"updated": False}

    sz = abs(float(pos_match["size"]))
    sl_limit = _round_hl_px(new_sl_clean * 0.95, sz_dec)
    sl_order_type = {"trigger": {"triggerPx": new_sl_clean, "isMarket": True, "tpsl": "sl"}}
    try:
        res = ex.order(coin, False, sz, sl_limit, sl_order_type, reduce_only=True)
        if res.get("status") == "ok":
            for old_o in sl_orders:
                if old_o.get("oid") is not None:
                    try:
                        ex.cancel(coin, int(old_o["oid"]))
                    except Exception:
                        pass
            return {"updated": True, "coin": coin, "old_sl": cur_sl_px, "new_sl": new_sl_clean}
    except Exception:
        pass
    return {"updated": False}


def get_closed_trades_history(limit_groups: int = 10):
    """
    Lee de Hyperliquid (`userFills`) todas las operaciones cerradas, agrupando fills parciales
    de la misma orden (`oid`) para mostrar cada operación cerrada con su PnL Bruto, Comisión y PnL Neto.
    """
    from datetime import datetime, timezone

    cfg = load_env()
    addr = cfg.get("HL_MASTER_WALLET_ADDRESS") or resolve_master_wallet(cfg.get("HL_API_WALLET_ADDRESS", ""))
    if not addr:
        return {"trades": [], "total_gross": 0.0, "total_fees": 0.0, "total_net": 0.0, "wins": 0, "losses": 0}
    try:
        fills = _hl_post({"type": "userFills", "user": addr})
    except Exception:
        return {"trades": [], "total_gross": 0.0, "total_fees": 0.0, "total_net": 0.0, "wins": 0, "losses": 0}

    # Agrupar fills de cierre ("Close Long" o "Close Short") por oid
    closed_groups = {}
    all_entry_fees_by_coin = {}
    for f in fills:
        d = str(f.get("dir", ""))
        coin = str(f.get("coin", "")).upper()
        fee = float(f.get("fee", 0.0))
        if d.startswith("Open"):
            all_entry_fees_by_coin[coin] = all_entry_fees_by_coin.get(coin, 0.0) + fee
        elif d.startswith("Close"):
            oid = str(f.get("oid", f.get("time")))
            if oid not in closed_groups:
                closed_groups[oid] = {
                    "oid": oid,
                    "coin": coin,
                    "dir": d,
                    "px": float(f.get("px", 0.0)),
                    "sz": 0.0,
                    "gross_pnl": 0.0,
                    "close_fee": 0.0,
                    "time_ms": int(f.get("time", 0)),
                }
            closed_groups[oid]["sz"] += float(f.get("sz", 0.0))
            closed_groups[oid]["gross_pnl"] += float(f.get("closedPnl", 0.0))
            closed_groups[oid]["close_fee"] += fee

    sorted_closed = sorted(closed_groups.values(), key=lambda x: x["time_ms"], reverse=True)
    trades_out = []
    total_gross = 0.0
    total_fees = 0.0
    wins = 0
    losses = 0

    for g in sorted_closed:
        # Estimar fee de entrada + salida (~2x close_fee)
        est_roundtrip_fee = g["close_fee"] * 2.0
        net_pnl = g["gross_pnl"] - est_roundtrip_fee
        total_gross += g["gross_pnl"]
        total_fees += est_roundtrip_fee
        if net_pnl > 0:
            wins += 1
        else:
            losses += 1
        dt_str = datetime.fromtimestamp(g["time_ms"] / 1000.0, tz=timezone.utc).strftime("%d/%m %H:%M UTC")
        trades_out.append({
            "oid": g["oid"],
            "dt_utc": dt_str,
            "coin": g["coin"],
            "dir": "LONG Cerrado" if "Long" in g["dir"] else "SHORT Cerrado",
            "px": g["px"],
            "sz": round(g["sz"], 4),
            "gross_pnl": round(g["gross_pnl"], 2),
            "fee_rt": round(est_roundtrip_fee, 2),
            "net_pnl": round(net_pnl, 2),
        })

    return {
        "trades": trades_out[:limit_groups],
        "total_gross": round(total_gross, 2),
        "total_fees": round(total_fees, 2),
        "total_net": round(total_gross - total_fees, 2),
        "wins": wins,
        "losses": losses,
    }


def check_new_closed_trades():
    """
    Detecta si alguna posición se ha cerrado en Hyperliquid (por TP o SL nativo) desde el último
    escaneo y genera alertas automáticas de cierre para enviar inmediatamente a Telegram.
    """
    notif_file = Path(__file__).parent / "ultimos_fills_notificados.json"
    seen_oids = set()
    is_first_init = not notif_file.exists()
    if notif_file.exists():
        try:
            seen_oids = set(json.loads(notif_file.read_text(encoding="utf-8")))
        except Exception:
            seen_oids = set()

    hist = get_closed_trades_history(limit_groups=20)
    trades = hist.get("trades", [])
    if not trades:
        return []

    new_alerts = []
    # En la primera ejecución guardamos todos menos los 2 más recientes de hoy (XRP y ADA) para que el usuario reciba su confirmación
    for idx, t in enumerate(reversed(trades)):
        oid = str(t["oid"])
        if oid not in seen_oids:
            seen_oids.add(oid)
            # Si es primera inicialización, solo notificar las 2 últimas de hoy (ADA TP y XRP SL)
            if is_first_init and idx < max(0, len(trades) - 2):
                continue
            is_win = t["gross_pnl"] > 0
            _record_coin_close_ts(t["coin"])
            icon = "💰 *¡TAKE PROFIT ALCANZADO EN HYPERLIQUID!*" if is_win else "🛑 *OPERACIÓN CERRADA POR STOP LOSS*"
            res_badge = f"*+${t['gross_pnl']:.2f} USDC* (`+${t['net_pnl']:.2f}` neto)" if is_win else f"*-${abs(t['gross_pnl']):.2f} USDC* (`-${abs(t['net_pnl']):.2f}` neto)"
            new_alerts.append(
                f"{icon}\n"
                f"   • *Activo:* `{t['coin']}-USDC` ({t['dir']} @ `${t['px']:,.4f}`)\n"
                f"   • *Hora Cierre:* `{t['dt_utc']}`\n"
                f"   • *Resultado:* {res_badge}"
            )

    _write_json_atomic(notif_file, list(seen_oids))
    return new_alerts


def close_position_by_coin(coin_target: str):
    """
    Cierra a mercado desde Telegram una moneda específica (ej. 'BTC', 'SOL', 'DOGE'),
    'LOSING' (todas las que estén en rojo), o 'ALL' (todas las abiertas), y limpia sus órdenes SL/TP.
    """
    state = get_hl_account_state()
    if not state or not state["positions"]:
        return "ℹ️ No hay ninguna posición abierta en este momento en Hyperliquid."

    ex, master_addr = get_exchange_client()
    if not ex:
        return "❌ Error: No se pudo autenticar la API Wallet."

    target = coin_target.upper().strip()
    closed_msgs = []
    for p in state["positions"]:
        c = p["coin"].upper()
        should_close = (
            (target == "ALL")
            or (target == "LOSING" and p["unrealized_pnl"] < 0)
            or (target == c)
        )
        if should_close:
            try:
                ex.market_close(c)
                _record_coin_close_ts(c)
                closed_msgs.append(f"✅ *{c}-USDC ({p['side']})* cerrada a mercado (PnL: `${p['unrealized_pnl']:+,.2f} USDC`)")
            except Exception as e:
                closed_msgs.append(f"⚠️ Error cerrando {c}: {e}")

    # Limpiar órdenes SL/TP huérfanas tras el cierre
    ensure_all_positions_have_sl()

    if not closed_msgs:
        return f"ℹ️ No se encontró posición abierta para `{target}`."
    return "🧹 *CIERRE MANUAL EJECUTADO DESDE TELEGRAM:*\n" + "\n".join(closed_msgs)


def get_recently_stopped_coins(cooldown_minutes: int = 30):
    """
    Devuelve un diccionario {COIN: DIR_CERRADA} de monedas que hayan tocado Stop Loss (closedPnl < -0.5)
    en los últimos `cooldown_minutes` minutos (calibrado a 30m / 2 velas de 15m), para evitar el
    efecto 'doble cuchillo' sin congelar la cuenta innecesariamente.
    """
    master_addr = os.getenv("HL_MASTER_WALLET_ADDRESS", "")
    if not master_addr:
        return {}
    try:
        fills = _hl_post({"type": "userFills", "user": master_addr})
        if not isinstance(fills, list):
            return {}
        now_ms = int(time.time() * 1000)
        cutoff_ms = now_ms - (cooldown_minutes * 60 * 1000)
        stopped = {}
        for f in fills[:40]:
            t_ms = int(f.get("time", 0))
            if t_ms < cutoff_ms:
                break
            pnl = float(f.get("closedPnl", 0.0))
            if pnl < -0.50:
                coin = str(f.get("coin", "")).upper()
                d_raw = str(f.get("dir", ""))
                if "Short" in d_raw and coin not in stopped:
                    stopped[coin] = "SHORT"
                elif "Long" in d_raw and coin not in stopped:
                    stopped[coin] = "LONG"
        return stopped
    except Exception:
        return {}


def get_hl_market_context() -> dict:
    """
    Obtiene en 1 llamada ultra-rápida el contexto L1 de todos los activos de Hyperliquid:
    Funding Rate actual (horario y proyectado 8h) y Open Interest.
    Permite detectar euforias extremas de compras (>0.025% cada 8h) para vetar Longs
    o activar el 'Cazador Contrarian de Cortos' (PF 1.46 verificado).
    """
    try:
        data = _hl_post({"type": "metaAndAssetCtxs"})
        if not isinstance(data, list) or len(data) < 2:
            return {}
        meta, ctxs = data[0], data[1]
        universe = meta.get("universe", [])
        res = {}
        for u, c in zip(universe, ctxs):
            coin = str(u.get("name", "")).upper()
            f_hr = float(c.get("funding", 0.0))
            f_8h_pct = f_hr * 8.0 * 100.0
            res[coin] = {
                "funding_hourly": f_hr,
                "funding_8h_pct": f_8h_pct,
                "open_interest": float(c.get("openInterest", 0.0)),
                "oracle_px": float(c.get("oraclePx", 0.0)),
            }
        return res
    except Exception:
        return {}


if __name__ == "__main__":
    print("=" * 85)
    print(" VERIFICACIÓN DE CONEXIÓN Y APALANCAMIENTO AISLADO (5x) EN HYPERLIQUID MAINNET")
    print("=" * 85)
    st = get_hl_account_state()
    if st:
        print(f"• Master Wallet : {st['master_wallet']}")
        print(f"• Balance Total : ${st['account_value_usdc']:,.2f} USDC")
        print(f"• Posiciones    : {len(st['positions'])} abiertas")
    levs = init_portfolio_leverages()
    print(f"• Configuración 5x Aislado en los 7 activos: {levs}")
    print("=" * 85)
