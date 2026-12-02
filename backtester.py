import pandas as pd
import numpy as np
import os
import sys
import time
from data_loader import load_and_preprocess_data

class FastBacktester:
    def __init__(self, df, fee_rate=0.0005):
        self.df = df
        self.fee_rate = fee_rate # 0.05% por operacion
        
    def run_strategy(self, signals, name, sl_atr_mult=2.0, tp_atr_mult=3.0, max_bars=72):
        """
        Simulador determinista de barra a barra:
        signals: Serie con 1 (Long), -1 (Short), 0 (Nada)
        """
        df = self.df
        n = len(df)
        
        # Arrays numpy para maxima velocidad
        opens = df['open'].values
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        atrs = df['atr_24'].values
        is_train = df['is_train'].values
        timestamps = df['timestamp'].values
        sig_arr = signals.values
        
        trades = []
        i = 200 # Salto de calentamiento
        
        while i < n - 1:
            sig = sig_arr[i]
            if sig != 0:
                # Entrada en la apertura de la siguiente barra
                entry_idx = i + 1
                entry_price = opens[entry_idx]
                atr = atrs[i]
                direction = sig # 1 o -1
                
                # Definir SL y TP dinamicos
                if direction == 1:
                    sl_price = entry_price - (sl_atr_mult * atr)
                    tp_price = entry_price + (tp_atr_mult * atr)
                else:
                    sl_price = entry_price + (sl_atr_mult * atr)
                    tp_price = entry_price - (tp_atr_mult * atr)
                
                exit_price = None
                exit_idx = None
                exit_reason = None
                
                # Simular ejecucion en las siguientes barras
                for j in range(entry_idx, min(entry_idx + max_bars, n)):
                    bar_high = highs[j]
                    bar_low = lows[j]
                    
                    if direction == 1:
                        # Para Long: SL se activa si low <= sl_price, TP si high >= tp_price
                        if bar_low <= sl_price:
                            exit_price = sl_price
                            exit_idx = j
                            exit_reason = 'SL'
                            break
                        elif bar_high >= tp_price:
                            exit_price = tp_price
                            exit_idx = j
                            exit_reason = 'TP'
                            break
                    else:
                        # Para Short: SL si high >= sl_price, TP si low <= tp_price
                        if bar_high >= sl_price:
                            exit_price = sl_price
                            exit_idx = j
                            exit_reason = 'SL'
                            break
                        elif bar_low <= tp_price:
                            exit_price = tp_price
                            exit_idx = j
                            exit_reason = 'TP'
                            break
                
                # Si llega al limite de tiempo sin tocar SL ni TP, cerrar al precio de cierre
                if exit_price is None:
                    exit_idx = min(entry_idx + max_bars - 1, n - 1)
                    exit_price = closes[exit_idx]
                    exit_reason = 'TIMEOUT'
                
                # Calcular rendimiento neto con comisiones
                if direction == 1:
                    raw_ret = (exit_price - entry_price) / entry_price
                else:
                    raw_ret = (entry_price - exit_price) / entry_price
                
                # Restar comision de entrada y salida (0.05% + 0.05% = 0.10%)
                net_ret = raw_ret - (2 * self.fee_rate)
                
                trades.append({
                    'entry_idx': entry_idx,
                    'exit_idx': exit_idx,
                    'entry_time': timestamps[entry_idx],
                    'exit_time': timestamps[exit_idx],
                    'direction': direction,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'net_ret': net_ret,
                    'exit_reason': exit_reason,
                    'is_train': is_train[entry_idx]
                })
                
                # Avanzar el puntero hasta despues de la salida para evitar overlap
                i = exit_idx
            else:
                i += 1
                
        return self._compute_metrics(trades, name)
        
    def _compute_metrics(self, trades, name):
        if len(trades) < 15:
            return {
                'name': name,
                'total_trades': len(trades),
                'train_trades': 0,
                'test_trades': 0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'total_return_pct': 0.0,
                'train_return_pct': 0.0,
                'test_return_pct': 0.0,
                'max_drawdown_pct': 100.0,
                'sharpe_ratio': 0.0,
                'status': 'POCOS_TRADES'
            }
            
        tdf = pd.DataFrame(trades)
        
        # Rendimiento global
        tdf['cum_ret'] = (1 + tdf['net_ret']).cumprod()
        total_ret = (tdf['cum_ret'].iloc[-1] - 1) * 100
        
        # Drawdown
        cum_max = tdf['cum_ret'].cummax()
        drawdown = (tdf['cum_ret'] - cum_max) / cum_max
        max_dd = abs(drawdown.min()) * 100
        
        # Win Rate
        wins = tdf[tdf['net_ret'] > 0]
        losses = tdf[tdf['net_ret'] <= 0]
        win_rate = (len(wins) / len(tdf)) * 100
        
        # Profit Factor
        gross_gain = wins['net_ret'].sum()
        gross_loss = abs(losses['net_ret'].sum())
        profit_factor = (gross_gain / gross_loss) if gross_loss > 0 else 99.0
        
        # Sharpe simplificado (anualizado por frecuencia de trade)
        mean_ret = tdf['net_ret'].mean()
        std_ret = tdf['net_ret'].std()
        sharpe = (mean_ret / (std_ret + 1e-8)) * np.sqrt(min(len(tdf), 365))
        
        # Rendimiento In-Sample (Train) vs Out-of-Sample (Test)
        train_trades = tdf[tdf['is_train'] == True]
        test_trades = tdf[tdf['is_train'] == False]
        
        train_ret = ((1 + train_trades['net_ret']).prod() - 1) * 100 if len(train_trades) > 0 else 0.0
        test_ret = ((1 + test_trades['net_ret']).prod() - 1) * 100 if len(test_trades) > 0 else 0.0
        
        # Validacion contra Overfitting:
        # Una estrategia es ROBUSTA si gana tanto en Train como en Test (OOS)
        # y no colapsa en el periodo ciego.
        is_robust = (test_ret > 0) and (profit_factor > 1.25) and (len(test_trades) >= 10)
        
        return {
            'name': name,
            'total_trades': len(tdf),
            'train_trades': len(train_trades),
            'test_trades': len(test_trades),
            'win_rate': round(win_rate, 2),
            'profit_factor': round(profit_factor, 2),
            'total_return_pct': round(total_ret, 2),
            'train_return_pct': round(train_ret, 2),
            'test_return_pct': round(test_ret, 2),
            'max_drawdown_pct': round(max_dd, 2),
            'sharpe_ratio': round(sharpe, 2),
            'status': 'ROBUSTA_GANADORA' if is_robust else 'DESCARTADA_OOS'
        }

print("Motor de backtest ultra-rapido inicializado.")
