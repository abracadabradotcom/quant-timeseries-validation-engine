import pandas as pd
import numpy as np
import os
import sys
import time

DATA_PATH = r"./local_workspace/datos_mercado\BTC_1h_completo_volumen.csv"

def load_and_preprocess_data():
    print(f"Cargando dataset historico: {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Precalcular indicadores basicos
    # 1. Medias de volumen y volatilidad
    df['vol_sma_24'] = df['volume_btc'].rolling(24).mean()
    df['vol_sma_48'] = df['volume_btc'].rolling(48).mean()
    df['vol_ratio_24'] = df['volume_btc'] / (df['vol_sma_24'] + 1e-8)
    
    # 2. Cumulative Volume Delta (CVD)
    df['cvd'] = df['delta_btc'].cumsum()
    df['cvd_24_diff'] = df['delta_btc'].rolling(24).sum()
    df['cvd_48_diff'] = df['delta_btc'].rolling(48).sum()
    
    # 3. ATR (Average True Range)
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr_24'] = tr.rolling(24).mean()
    df['atr_pct'] = df['atr_24'] / df['close']
    
    # 4. Tendencia Macro (EMA 200)
    df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['trend_macro'] = np.where(df['close'] > df['ema_200'], 1, -1)
    
    # 5. ADX / Regimen de Mercado (Rango vs Tendencia)
    up_move = df['high'] - df['high'].shift()
    down_move = df['low'].shift() - df['low']
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_14 = tr.rolling(14).sum()
    plus_di = 100 * (pd.Series(plus_dm).rolling(14).sum() / (tr_14 + 1e-8))
    minus_di = 100 * (pd.Series(minus_dm).rolling(14).sum() / (tr_14 + 1e-8))
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8))
    df['adx_14'] = dx.rolling(14).mean().fillna(20)
    df['is_range'] = df['adx_14'] < 25
    
    # Division In-Sample (Train) y Out-of-Sample (Test)
    # Train: 2022-01-01 hasta 2024-06-30 (~2.5 anhos: bear market + recuperacion)
    # Test (Blind): 2024-07-01 hasta 2026-11-02 (~2.3 anhos: bull market + consolidacion reciente)
    split_date = pd.Timestamp("2024-07-01T00:00:00Z")
    df['is_train'] = df['timestamp'] < split_date
    
    print(f"Total datos: {len(df)} velas 1h.")
    print(f"  -> In-Sample (Train): {df['is_train'].sum()} velas ({df['timestamp'].min().strftime('%Y-%m')} a 2024-06)")
    print(f"  -> Out-of-Sample (Test): {(~df['is_train']).sum()} velas (2024-07 a {df['timestamp'].max().strftime('%Y-%m')})")
    
    return df

print("Modulo de carga listo.")
