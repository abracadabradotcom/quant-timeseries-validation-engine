import urllib.request
import json
import time
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

OUT_FILE = Path(r"./local_workspace/datos_mercado\BTC_1h_historico_completo_2017_2026.csv")
OUT_4H_FILE = Path(r"./local_workspace/datos_mercado\BTC_4h_historico_completo_2017_2026.csv")

def download_spot_data_2017_to_2022():
    start_ts = int(datetime(2017, 8, 17, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)
    end_ts = int(datetime(2022, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    
    print(f"Descargando Binance Spot BTCUSDT desde 2017-08 hasta 2022-01...")
    all_rows = []
    current_start = start_ts
    
    while current_start < end_ts:
        url = f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1h&startTime={current_start}&limit=1000"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                
            if not data:
                break
                
            for k in data:
                open_time_ms = k[0]
                if open_time_ms >= end_ts:
                    break
                dt = datetime.fromtimestamp(open_time_ms / 1000, tz=timezone.utc).isoformat()
                o = float(k[1])
                h = float(k[2])
                l = float(k[3])
                c = float(k[4])
                vol_base = float(k[5])
                vol_usd = float(k[7])
                taker_buy = float(k[9])
                taker_sell = vol_base - taker_buy
                delta = taker_buy - taker_sell
                
                all_rows.append({
                    "timestamp": dt,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume_btc": vol_base,
                    "volume_usd": vol_usd,
                    "taker_buy_btc": taker_buy,
                    "taker_sell_btc": taker_sell,
                    "delta_btc": delta
                })
                
            current_start = data[-1][0] + (3600 * 1000)
            time.sleep(0.06)
            if len(all_rows) % 10000 == 0:
                print(f"  -> Spot 2017-2022: {len(all_rows)} horas descargadas...")
        except Exception as e:
            print(f"Error en {current_start}: {e}")
            time.sleep(1)
            
    df_spot = pd.DataFrame(all_rows)
    print(f"Total Spot 2017-2022: {len(df_spot)} horas.")
    return df_spot

def main():
    df_spot = download_spot_data_2017_to_2022()
    
    # Cargar datos de 2022-2026 ya existentes
    f_path = Path(r"./local_workspace/datos_mercado\BTC_1h_completo_volumen.csv")
    print(f"Cargando dataset existente de futuros 2022-2026 ({f_path.name})...")
    df_fut = pd.read_csv(f_path)
    
    # Unir ambos datasets de forma ordenada y sin duplicados
    df_master = pd.concat([df_spot, df_fut], ignore_index=True)
    df_master['timestamp'] = pd.to_datetime(df_master['timestamp'])
    df_master = df_master.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    
    df_master.to_csv(OUT_FILE, index=False)
    print(f"\n¡DATASET MAESTRO GENERADO!")
    print(f"  -> Archivo: {OUT_FILE.name}")
    print(f"  -> Total Velas 1H: {len(df_master):,} horas")
    print(f"  -> Rango Temporal: {df_master['timestamp'].min()} hasta {df_master['timestamp'].max()} (9.2 AÑOS COMPLETOS)")
    
    # Resample a 4 Horas (4H)
    print("\nGenerando dataset derivado de 4 Horas (4H)...")
    df_master.set_index('timestamp', inplace=True)
    df_4h = df_master.resample('4h').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume_btc': 'sum',
        'volume_usd': 'sum',
        'taker_buy_btc': 'sum',
        'taker_sell_btc': 'sum',
        'delta_btc': 'sum'
    }).dropna().reset_index()
    
    df_4h.to_csv(OUT_4H_FILE, index=False)
    print(f"  -> Archivo 4H: {OUT_4H_FILE.name}")
    print(f"  -> Total Velas 4H: {len(df_4h):,} velas")

if __name__ == '__main__':
    main()
