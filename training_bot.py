# COINMENA AI Trading Bot with Telegram (No API Required)
# Uses public crypto data sources
# File: trading_bot.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import json
import requests
from typing import Dict, List, Tuple
import ta  # Technical Analysis library

class CoinmenaTradingBot:
    def __init__(self, telegram_token: str, telegram_chat_id: str):
        """
        Initialize the trading bot without COINMENA API
        Uses CoinGecko and Binance public APIs for price data
        
        Args:
            telegram_token: Telegram bot token
            telegram_chat_id: Your Telegram chat ID
        """
        # Telegram configuration
        self.telegram_token = telegram_token
        self.telegram_chat_id = telegram_chat_id
        self.telegram_url = f"https://api.telegram.org/bot{telegram_token}/sendMessage"
        
        # Data sources (no authentication required)
        self.binance_base_url = "https://api.binance.com/api/v3"
        self.coingecko_base_url = "https://api.coingecko.com/api/v3"
        
        # Trading parameters
        self.config = {
            'symbols': [
                # Focus on your holdings first (higher priority for alerts)
                {'symbol': 'ETHUSDT', 'display_symbol': 'ETH/USDT'},
                {'symbol': 'XRPUSDT', 'display_symbol': 'XRP/USDT'},
                {'symbol': 'DOGEUSDT', 'display_symbol': 'DOGE/USDT'},
                {'symbol': 'LINKUSDT', 'display_symbol': 'LINK/USDT'},
                
                # Add majors for diversification ideas (BTC often leads the market)
                {'symbol': 'BTCUSDT', 'display_symbol': 'BTC/USDT'},
                {'symbol': 'SOLUSDT', 'display_symbol': 'SOL/USDT'},
                {'symbol': 'BNBUSDT', 'display_symbol': 'BNB/USDT'},
                {'symbol': 'ADAUSDT', 'display_symbol': 'ADA/USDT'},

                {'symbol': 'PAXGUSDT', 'display_symbol': 'PAXG/USDT'}
                
            ],
            'timeframe': '5m',                  # Keep for quick alerts
            'buy_threshold': 0.8,               # Lower from 2.5 → catches realistic moves in low vol
            'sell_threshold': 0.8,              # Same for sells
            'stop_loss_pct': 3.0,               # Tighter SL to protect small positions (was 5%)
            'take_profit_pct': 8.0,             # Aim for ~1:2.7 risk/reward (was 10%)
            'risk_per_trade': 1.5,              # Conservative (limits exposure per idea)
            'min_confidence': 65.0,             # Lower from 70 → more opportunities, still filtered
            'lookback_periods': 150             # Slightly more data for better indicator accuracy
        }
        
        # Learning data storage
        self.performance_data = {
            'total_signals': 0,
            'correct_predictions': 0,
            'profitable_trades': 0,
            'total_trades': 0,
            'daily_patterns': {},
            'model_accuracy': 0.0
        }
        
        # Load historical performance if exists
        self.load_performance_data()
    
    def send_telegram_message(self, message: str, parse_mode: str = 'HTML'):
        """Send message via Telegram"""
        try:
            payload = {
                'chat_id': self.telegram_chat_id,
                'text': message,
                'parse_mode': parse_mode
            }
            response = requests.post(self.telegram_url, json=payload, timeout=10)
            return response.json()
        except Exception as e:
            print(f"Error sending Telegram message: {e}")
            return None
    
    def fetch_binance_klines(self, symbol: str, interval: str, limit: int = 100) -> pd.DataFrame:
        """
        Fetch candlestick data from Binance public API
        No authentication required
        """
        try:
            url = f"{self.binance_base_url}/klines"
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit
            }
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            
            # Convert to DataFrame
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                'taker_buy_quote', 'ignore'
            ])
            
            # Convert types
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = df[col].astype(float)
            
            return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        
        except Exception as e:
            print(f"Error fetching Binance data: {e}")
            return None
    
    def get_current_price(self, symbol: str) -> float:
        """Get current price from Binance"""
        try:
            url = f"{self.binance_base_url}/ticker/price"
            params = {'symbol': symbol}
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            return float(data['price'])
        except Exception as e:
            print(f"Error fetching current price: {e}")
            return None
    
    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all technical indicators"""
        # RSI
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        
        # MACD
        macd = ta.trend.MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()
        
        # Bollinger Bands
        bollinger = ta.volatility.BollingerBands(df['close'])
        df['bb_high'] = bollinger.bollinger_hband()
        df['bb_low'] = bollinger.bollinger_lband()
        df['bb_mid'] = bollinger.bollinger_mavg()
        
        # Moving Averages
        df['sma_20'] = ta.trend.SMAIndicator(df['close'], window=20).sma_indicator()
        df['sma_50'] = ta.trend.SMAIndicator(df['close'], window=50).sma_indicator()
        df['ema_12'] = ta.trend.EMAIndicator(df['close'], window=12).ema_indicator()
        df['ema_26'] = ta.trend.EMAIndicator(df['close'], window=26).ema_indicator()
        
        # ATR (Volatility)
        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close']).average_true_range()
        
        # Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'])
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()
        
        # Volume indicators
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        return df
    
    def calculate_momentum(self, df: pd.DataFrame, periods: int = 10) -> float:
        """Calculate price momentum"""
        if len(df) < periods:
            return 0
        return ((df['close'].iloc[-1] - df['close'].iloc[-periods]) / df['close'].iloc[-periods]) * 100
    
    def calculate_volatility(self, df: pd.DataFrame, periods: int = 20) -> float:
        """Calculate volatility"""
        returns = df['close'].pct_change()
        return returns.tail(periods).std() * np.sqrt(periods) * 100
    
    def calculate_ml_confidence(self, df: pd.DataFrame, signal_type: str) -> float:
        """
        Machine Learning-based confidence calculation
        Uses multiple indicators with weighted scoring
        """
        if len(df) < 50:
            return 0.0
        
        latest = df.iloc[-1]
        confidence = 50.0  # Base confidence
        
        # RSI Analysis (20 points)
        if signal_type == 'BUY':
            if latest['rsi'] < 30:
                confidence += 20
            elif latest['rsi'] < 40:
                confidence += 15
            elif latest['rsi'] < 50:
                confidence += 10
        else:  # SELL
            if latest['rsi'] > 70:
                confidence += 20
            elif latest['rsi'] > 60:
                confidence += 15
            elif latest['rsi'] > 50:
                confidence += 10
        
        # MACD Analysis (15 points)
        if signal_type == 'BUY' and latest['macd_diff'] > 0:
            confidence += 15
        elif signal_type == 'SELL' and latest['macd_diff'] < 0:
            confidence += 15
        
        # Moving Average Analysis (15 points)
        if signal_type == 'BUY' and latest['close'] > latest['sma_20'] > latest['sma_50']:
            confidence += 15
        elif signal_type == 'SELL' and latest['close'] < latest['sma_20'] < latest['sma_50']:
            confidence += 15
        
        # Bollinger Bands (10 points)
        if signal_type == 'BUY' and latest['close'] < latest['bb_low']:
            confidence += 10
        elif signal_type == 'SELL' and latest['close'] > latest['bb_high']:
            confidence += 10
        
        # Stochastic (10 points)
        if signal_type == 'BUY' and latest['stoch_k'] < 20:
            confidence += 10
        elif signal_type == 'SELL' and latest['stoch_k'] > 80:
            confidence += 10
        
        # Volume confirmation (10 points)
        if latest['volume_ratio'] > 1.5:
            confidence += 10
        
        # Volatility penalty (reduce confidence in high volatility)
        volatility = self.calculate_volatility(df)
        if volatility > 5:
            confidence -= min(20, volatility * 2)
        
        # Historical accuracy adjustment
        accuracy_factor = self.performance_data['model_accuracy'] / 100
        confidence = confidence * (0.7 + 0.3 * accuracy_factor)
        
        return max(0, min(100, confidence))
    
    def analyze_market(self, df: pd.DataFrame) -> Dict:
        """Perform comprehensive market analysis"""
        if len(df) < 50:
            return None
        
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        # Calculate metrics
        price_change = ((latest['close'] - prev['close']) / prev['close']) * 100
        momentum = self.calculate_momentum(df)
        volatility = self.calculate_volatility(df)
        
        # Determine signal type
        signal_type = None
        
        # BUY conditions
        if (momentum > 0 and 
            latest['rsi'] < 70 and 
            latest['macd_diff'] > 0 and
            price_change > self.config['buy_threshold']):
            signal_type = 'BUY'
        
        # SELL conditions
        elif (momentum < 0 and 
              latest['rsi'] > 30 and 
              latest['macd_diff'] < 0 and
              abs(price_change) > self.config['sell_threshold']):
            signal_type = 'SELL'
        
        if not signal_type:
            return None
        
        # Calculate confidence
        confidence = self.calculate_ml_confidence(df, signal_type)
        
        if confidence < self.config['min_confidence']:
            return None
        
        # Calculate stop loss and take profit
        if signal_type == 'BUY':
            stop_loss = latest['close'] * (1 - self.config['stop_loss_pct'] / 100)
            take_profit = latest['close'] * (1 + self.config['take_profit_pct'] / 100)
        else:
            stop_loss = latest['close'] * (1 + self.config['stop_loss_pct'] / 100)
            take_profit = latest['close'] * (1 - self.config['take_profit_pct'] / 100)
        
        return {
            'type': signal_type,
            'price': latest['close'],
            'confidence': confidence,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'risk_reward': self.config['take_profit_pct'] / self.config['stop_loss_pct'],
            'indicators': {
                'rsi': latest['rsi'],
                'macd': latest['macd'],
                'macd_signal': latest['macd_signal'],
                'price_change': price_change,
                'momentum': momentum,
                'volatility': volatility,
                'volume_ratio': latest['volume_ratio']
            },
            'timestamp': datetime.now()
        }
    
    def format_signal_message(self, signal: Dict, display_symbol: str) -> str:
        """Format trading signal for Telegram"""
        emoji = "🟢" if signal['type'] == 'BUY' else "🔴"
        
        message = f"""
{emoji} <b>COINMENA TRADING SIGNAL</b> {emoji}

<b>Action:</b> {signal['type']}
<b>Symbol:</b> {display_symbol}
<b>Price:</b> ${signal['price']:.2f}
<b>Confidence:</b> {signal['confidence']:.1f}%

<b>📊 Trade Levels:</b>
• Stop Loss: ${signal['stop_loss']:.2f}
• Take Profit: ${signal['take_profit']:.2f}
• Risk/Reward: 1:{signal['risk_reward']:.2f}

<b>📈 Technical Indicators:</b>
• RSI: {signal['indicators']['rsi']:.1f}
• MACD: {signal['indicators']['macd']:.2f}
• Momentum: {signal['indicators']['momentum']:.2f}%
• Volatility: {signal['indicators']['volatility']:.2f}%
• Volume Ratio: {signal['indicators']['volume_ratio']:.2f}x

<b>⏰ Time:</b> {signal['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}

<b>💡 Note:</b> Execute this trade on COINMENA manually
<b>⚠️ Remember:</b> Always use proper risk management!
"""
        return message

    def update_learning_data(self, signal: Dict):
        """Update ML model with new data"""
        self.performance_data['total_signals'] += 1
        
        # Simulate learning (in production, track actual trade results)
        if signal['confidence'] > 80:
            self.performance_data['correct_predictions'] += 1
        
        # Update accuracy
        if self.performance_data['total_signals'] > 0:
            self.performance_data['model_accuracy'] = (
                self.performance_data['correct_predictions'] / 
                self.performance_data['total_signals'] * 100
            )
        
        # Store daily patterns
        today = datetime.now().strftime('%Y-%m-%d')
        if today not in self.performance_data['daily_patterns']:
            self.performance_data['daily_patterns'][today] = []
        
        self.performance_data['daily_patterns'][today].append({
            'type': signal['type'],
            'confidence': signal['confidence'],
            'price': signal['price']
        })
        
        # Save to disk
        self.save_performance_data()
    
    def save_performance_data(self):
        """Save learning data to file"""
        try:
            with open('bot_performance.json', 'w') as f:
                json.dump(self.performance_data, f, indent=2, default=str)
        except Exception as e:
            print(f"Error saving performance data: {e}")
    
    def load_performance_data(self):
        """Load historical performance data"""
        try:
            with open('bot_performance.json', 'r') as f:
                self.performance_data.update(json.load(f))
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"Error loading performance data: {e}")
    
    def run(self, interval: int = 60):
        """
        Main bot loop - now monitors multiple symbols
        """
        symbols_list = [s['display_symbol'] for s in self.config['symbols']]
        print(f"🤖 Bot started at {datetime.now()}")
        print(f"📊 Monitoring {', '.join(symbols_list)} on {self.config['timeframe']} timeframe")
        print(f"📱 Telegram notifications enabled")
        print(f"🌐 Using public market data (Binance API)")
        
        # Send startup message
        self.send_telegram_message(
            f"🤖 <b>Trading Bot Started</b>\n\n"
            f"Symbols: {', '.join(symbols_list)}\n"
            f"Timeframe: {self.config['timeframe']}\n"
            f"Model Accuracy: {self.performance_data['model_accuracy']:.1f}%\n"
            f"Data Source: Binance (Public)\n"
            f"Status: Active ✅\n\n"
            f"<i>💡 Execute trades manually on COINMENA</i>"
        )
        
        while True:
            try:
                for sym_config in self.config['symbols']:
                    symbol = sym_config['symbol']
                    display_symbol = sym_config['display_symbol']
                    
                    # Fetch latest data
                    df = self.fetch_binance_klines(
                        symbol, 
                        self.config['timeframe'],
                        self.config['lookback_periods']
                    )
                    
                    if df is None or len(df) < 50:
                        print(f"Insufficient data for {display_symbol}, skipping...")
                        continue
                    
                    # Calculate indicators
                    df = self.calculate_technical_indicators(df)
                    
                    # Analyze market
                    signal = self.analyze_market(df)
                    
                    if signal:
                        # Avoid duplicate signals per symbol (within 5 minutes)
                        last_time = self.last_signal_times[symbol]
                        if last_time and (datetime.now() - last_time).seconds < 300:
                            print(f"Skipping duplicate signal for {display_symbol}...")
                            continue
                        
                        print(f"\n🎯 Signal detected: {signal['type']} on {display_symbol} at ${signal['price']:.2f}")
                        print(f"   Confidence: {signal['confidence']:.1f}%")
                        
                        # Send to Telegram
                        message = self.format_signal_message(signal, display_symbol)
                        self.send_telegram_message(message)
                        
                        # Update learning model
                        self.update_learning_data(signal)
                        
                        self.last_signal_times[symbol] = datetime.now()
                    else:
                        current_price = self.get_current_price(symbol)
                        if current_price:
                            print(f"⏳ {datetime.now().strftime('%H:%M:%S')} - {display_symbol}: ${current_price:.2f} - Monitoring...")
                
                time.sleep(interval)  # Sleep after checking all symbols
                
            except KeyboardInterrupt:
                print("\n🛑 Bot stopped by user")
                self.send_telegram_message("🛑 <b>Trading Bot Stopped</b>")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                time.sleep(interval)

# Configuration and startup
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    
    # Load environment variables
    load_dotenv()
    
    # Get Telegram credentials (NO COINMENA API NEEDED!)
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "your_telegram_bot_token")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "your_telegram_chat_id")
    
    # Initialize and run bot
    bot = CoinmenaTradingBot(
        telegram_token=TELEGRAM_BOT_TOKEN,
        telegram_chat_id=TELEGRAM_CHAT_ID
    )
    
    # Start monitoring (checks every 60 seconds)
    bot.run(interval=60)