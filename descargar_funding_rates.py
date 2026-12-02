import requests
import pandas as pd
import time
import os

def download_binance_funding_rates(symbol="BTCUSDT"):
    out_dir = r"./local_workspace/datos_mercado"
    out_path = os.path.join(out_dir, f"{symbol}_funding_rates_historico.csv")
    
    print(f"Descargando histórico de Funding Rates de Binance Futures para {symbol}...")
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    
    all_data = []
    # Binance Futures started around Sept 2019. Start timestamp: Sept 1, 2019 in ms
    start_time = 1567296000000 
    
    if os.path.exists(out_path):
        try:
            existing = pd.read_csv(out_path)
            if len(existing) > 0:
                print(f"Archivo existente encontrado con {len(existing)} registros.")
                last_time = existing['fundingTime'].max()
                start_time = int(last_time) + 1
                all_data = existing.to_dict('records')
        except Exception as e:
            print(f"Error leyendo archivo existente: {e}")
            
    current_time = int(time.time() * 1000)
    batch_count = 0
    
    while start_time < current_time:
        params = {
            "symbol": symbol,
            "startTime": start_time,
            "limit": 1000
        }
        try:
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code != 200:
                print(f"Error en API: status {resp.status_code}")
                time.sleep(2)
                break
                
            data = resp.json()
            if not data or not isinstance(data, list) or len(data) == 0:
                print("No más registros disponibles.")
                break
                
            all_data.extend(data)
            batch_count += 1
            last_ts = data[-1]['fundingTime']
            start_time = last_ts + 1
            
            if batch_count % 5 == 0:
                print(f"Descargados {len(all_data)} registros de funding (último timestamp: {pd.to_datetime(last_ts, unit='ms')})...")
            
            time.sleep(0.15) # Respetar rate limits
            
            if len(data) < 1000:
                break
        except Exception as e:
            print(f"Excepción en descarga: {e}")
            time.sleep(2)
            break
            
    df = pd.DataFrame(all_data)
    if 'fundingTime' in df.columns:
        df['timestamp'] = pd.to_datetime(df['fundingTime'], unit='ms')
        df['fundingRate'] = df['fundingRate'].astype(float)
        df.drop_duplicates(subset=['fundingTime'], inplace=True)
        df.sort_values('fundingTime', inplace=True)
        df.to_csv(out_path, index=False)
        print(f"¡Éxito! Guardados {len(df)} registros de funding rate desde {df['timestamp'].min()} hasta {df['timestamp'].max()} en {out_path}")
        return df
    else:
        print("No se pudieron obtener datos válidos.")
        return None

if __name__ == '__main__':
    download_binance_funding_rates("BTCUSDT")
