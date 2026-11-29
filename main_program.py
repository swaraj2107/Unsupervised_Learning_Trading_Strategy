#!/usr/bin/env python3
"""
Quantitative Trading Strategy Pipeline

An end-to-end quantitative trading framework combining:
- Technical indicators (Garman-Klass, RSI, Bollinger Bands, ATR, MACD)
- Fama-French 5-factor model (rolling 60-month OLS)
- K-Means clustering on factor betas
- Mean-variance portfolio optimization (PyPortfolioOpt)
- Walk-forward monthly backtest vs SPY benchmark

Author: Swaraj
"""

import warnings
warnings.filterwarnings('ignore')

# Core libraries
import pandas as pd
import numpy as np
import datetime as dt

# Market data
import yfinance as yf
import pandas_datareader.data as web

# Technical analysis
import pandas_ta

# Statistical modeling
from statsmodels.regression.rolling import RollingOLS
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Portfolio optimization
from pypfopt import EfficientFrontier, expected_returns, risk_models, objective_functions

# Visualization
import matplotlib.pyplot as plt


# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    # Data parameters
    'sp500_url': 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',
    'download_years_warmup': 5,
    'analysis_years': 8,
    'factor_window_months': 60,
    'lookback_months': 24,  # Need 20+ months for optimization
    
    # Clustering
    'n_clusters': 4,
    'kmeans_random_state': 42,
    'kmeans_n_init': 10,
    
    # Portfolio optimization
    'risk_free_rate_annual': 0.02,
    'l2_reg_gamma': 0.1,
    'min_weight': 0.0,
    'max_weight': 0.1,
    
    # Backtest
    'benchmark_ticker': 'SPY',
    'rebalance_freq': 'ME',
    
    # Output
    'plot_results': True,
    'save_results': True,
    'results_dir': 'results',
}


# =============================================================================
# DATA INGESTION
# =============================================================================

def fetch_sp500_symbols(url: str) -> list:
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    sp500 = pd.read_html(url, storage_options=headers)[0]
    sp500['Symbol'] = sp500['Symbol'].str.replace('.', '-', regex=False)
    symbols = sp500['Symbol'].unique().tolist()
    print(f"Fetched {len(symbols)} S&P 500 symbols")
    return symbols


def download_price_data(symbols: list, start_date: str, end_date: str) -> pd.DataFrame:
    print(f"Downloading price data for {len(symbols)} symbols...")
    print(f"Date range: {start_date} to {end_date}")
    
    download = yf.download(
        tickers=symbols,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=True
    )
    
    df = download.stack(level=1)
    df.index.names = ['date', 'ticker']
    df.columns = df.columns.str.lower()
    
    print(f"Downloaded {len(df):,} rows x {len(df.columns)} columns")
    return df


def prepare_date_range(config: dict) -> tuple:
    end_date = dt.date.today().strftime('%Y-%m-%d')
    analysis_start = pd.to_datetime(end_date) - pd.DateOffset(years=config['analysis_years'])
    start_date = analysis_start - pd.DateOffset(years=config['download_years_warmup'])
    return start_date.strftime('%Y-%m-%d'), end_date
# =============================================================================
# TECHNICAL INDICATORS
# =============================================================================

def add_garman_klass_vol(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['garman_klass_vol'] = (
        (np.log(df['high']) - np.log(df['low']))**2 / 2
        - (2*np.log(2) - 1) * (np.log(df['adj close']) - np.log(df['open']))**2
    )
    return df


def add_rsi(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    df = df.copy()
    df['rsi'] = df.groupby(level=1)['adj close'].transform(
        lambda x: pandas_ta.rsi(close=x, length=length)
    )
    return df


def add_bollinger_bands(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    df = df.copy()
    
    def _bbands(close):
        bb = pandas_ta.bbands(close=np.log1p(close), length=length)
        if bb is None or not isinstance(bb, pd.DataFrame):
            return pd.DataFrame(index=close.index, columns=['low', 'mid', 'high'])
        return bb
    
    bb_result = df.groupby(level=1, group_keys=False)['adj close'].apply(_bbands)
    
    for col in bb_result.columns:
        if 'BBL' in col:
            df['bb_low'] = bb_result[col]
        elif 'BBM' in col:
            df['bb_mid'] = bb_result[col]
        elif 'BBU' in col:
            df['bb_high'] = bb_result[col]
    
    return df


def compute_atr(group: pd.DataFrame, length: int = 14) -> pd.Series:
    try:
        atr = pandas_ta.atr(
            high=group['high'],
            low=group['low'],
            close=group['close'],
            length=length
        )
        if atr is None:
            raise ValueError("ATR returned None")
        std = atr.std()
        if std == 0 or pd.isna(std):
            return pd.Series(index=group.index, dtype=float)
        return (atr - atr.mean()) / std
    except Exception:
        return pd.Series(index=group.index, dtype=float)


def add_atr(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    df = df.copy()
    df['atr'] = df.groupby(level=1, group_keys=False).apply(
        lambda g: compute_atr(g, length)
    )
    return df


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    try:
        m = pandas_ta.macd(close=close, fast=fast, slow=slow, signal=signal)
        if m is None or not isinstance(m, pd.DataFrame):
            raise ValueError("MACD returned None")
        macd_line = m.iloc[:, 0]
        std = macd_line.std()
        if std == 0 or pd.isna(std):
            return pd.Series(index=close.index, dtype=float)
        return (macd_line - macd_line.mean()) / std
    except Exception:
        return pd.Series(index=close.index, dtype=float)


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['macd'] = df.groupby(level=1, group_keys=False)['adj close'].apply(compute_macd)
    return df


def add_dollar_volume(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['dollar_volume'] = (df['adj close'] * df['volume']) / 1e6
    return df


def engineer_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    print("Engineering technical indicators...")
    
    df = add_garman_klass_vol(df)
    print("  - Garman-Klass volatility")
    
    df = add_rsi(df)
    print("  - RSI(20)")
    
    df = add_bollinger_bands(df)
    print("  - Bollinger Bands(20)")
    
    df = add_atr(df)
    print("  - ATR(14) normalized")
    
    df = add_macd(df)
    print("  - MACD(12,26,9) normalized")
    
    df = add_dollar_volume(df)
    print("  - Dollar volume")
    
    return df
# =============================================================================
# MONTHLY RESAMPLING
# =============================================================================

def resample_to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    print("Resampling to monthly frequency...")
    
    exclude_cols = ['dollar_volume', 'volume', 'open', 'high', 'low', 'close']
    feature_cols = [c for c in df.columns.unique(0) if c not in exclude_cols]
    
    dollar_vol_monthly = (
        df.unstack('ticker')['dollar_volume']
        .resample('ME').mean()
        .stack('ticker')
        .to_frame('dollar_volume')
    )
    
    features_monthly = (
        df.unstack()[feature_cols]
        .resample('ME').last()
        .stack('ticker')
    )
    
    data = pd.concat([dollar_vol_monthly, features_monthly], axis=1).dropna()
    
    print(f"Monthly data: {len(data):,} rows x {len(data.columns)} columns")
    print(f"Date range: {data.index.get_level_values('date').min()} to {data.index.get_level_values('date').max()}")
    print(f"Unique tickers: {data.index.get_level_values('ticker').nunique()}")
    
    return data


# =============================================================================
# FAMA-FRENCH FACTORS
# =============================================================================

def fetch_fama_french_factors(start_date: str, end_date: str) -> pd.DataFrame:
    print("Fetching Fama-French 5-factor data...")
    
    ff = web.DataReader('F-F_Research_Data_5_Factors_2x3', 'famafrench', start=start_date)[0]
    # FF data comes with PeriodIndex - convert to timestamp
    ff.index = ff.index.to_timestamp() + pd.offsets.MonthEnd(0)
    ff = ff.resample('ME').last()
    
    ff = ff / 100
    ff.columns = ['mkt_rf', 'smb', 'hml', 'rmw', 'cma', 'rf']
    ff = ff.loc[start_date:end_date]
    
    print(f"FF factors: {len(ff)} months, columns: {list(ff.columns)}")
    return ff


def compute_factor_betas(data: pd.DataFrame, ff_factors: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    print(f"Computing rolling {window}-month factor betas...")
    
    returns = (
        data.unstack('ticker')['adj close']
        .pct_change()
        .stack()
        .to_frame('returns')
    )
    
    returns.index = returns.index.set_names(['date', 'ticker'])
    ff_indexed = ff_factors.copy()
    ff_indexed.index.name = 'date'
    
    merged = returns.join(ff_indexed, on='date', how='inner')
    merged['excess_ret'] = merged['returns'] - merged['rf']
    
    factor_cols = ['mkt_rf', 'smb', 'hml', 'rmw', 'cma']
    
    def rolling_ols_group(group):
        if len(group) < window:
            return pd.DataFrame(index=group.index, columns=[f'beta_{f}' for f in factor_cols])
        
        y = group['excess_ret'].values
        X = sm.add_constant(group[factor_cols].values)
        
        try:
            model = RollingOLS(y, X, window=window)
            result = model.fit(params_only=True)
            betas = pd.DataFrame(
                result.params[:, 1:],
                index=group.index,
                columns=[f'beta_{f}' for f in factor_cols]
            )
            return betas
        except Exception as e:
            print(f"  Warning: Rolling OLS failed for group: {e}")
            return pd.DataFrame(index=group.index, columns=[f'beta_{f}' for f in factor_cols])
    
    print("  Running rolling regressions per ticker...")
    betas = merged.groupby(level=1, group_keys=False).apply(rolling_ols_group)
    
    result = data.join(betas, how='left')
    result = result.dropna(subset=[f'beta_{f}' for f in factor_cols])
    
    print(f"Factor betas computed. Final rows: {len(result):,}")
    return result


# =============================================================================
# K-MEANS CLUSTERING
# =============================================================================

def cluster_stocks(data: pd.DataFrame, n_clusters: int = 4, random_state: int = 42, n_init: int = 10) -> pd.DataFrame:
    print(f"Running K-Means clustering (k={n_clusters})...")
    
    factor_cols = ['beta_mkt_rf', 'beta_smb', 'beta_hml', 'beta_rmw', 'beta_cma']
    
    latest_date = data.index.get_level_values('date').max()
    latest_data = data.xs(latest_date, level='date')[factor_cols].dropna()
    
    if len(latest_data) < n_clusters:
        raise ValueError(f"Not enough tickers ({len(latest_data)}) for {n_clusters} clusters")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(latest_data)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    clusters = kmeans.fit_predict(X_scaled)
    
    cluster_map = pd.Series(clusters, index=latest_data.index, name='cluster')
    data = data.join(cluster_map, on='ticker', how='left')
    
    print(f"Cluster sizes: {cluster_map.value_counts().sort_index().to_dict()}")
    return data
# =============================================================================
# PORTFOLIO OPTIMIZATION
# =============================================================================

def optimize_cluster_portfolio(
    returns_panel: pd.DataFrame,
    cluster_id: int,
    tickers: list,
    config: dict
) -> dict:
    if len(tickers) < 2:
        return {'weights': {}, 'success': False}
    
    # Get returns for cluster tickers
    cluster_returns = returns_panel[tickers].dropna(how='all', axis=1)
    cluster_returns = cluster_returns.dropna(how='all')
    
    if len(cluster_returns) < 20 or cluster_returns.shape[1] < 2:
        return {'weights': {}, 'success': False}
    
    # Filter out tickers with near-zero variance (constant returns) or NaN returns
    variances = cluster_returns.var()
    means = cluster_returns.mean()
    valid_mask = (variances > 1e-10) & (~means.isna()) & (~variances.isna())
    valid_tickers = valid_mask[valid_mask].index.tolist()
    
    if len(valid_tickers) < 2:
        return {'weights': {}, 'success': False}
    
    cluster_returns = cluster_returns[valid_tickers]
    
    # CRITICAL: Drop any columns that still have ANY NaN values
    # mean_historical_return would produce NaN if any values are NaN
    cols_with_nan = cluster_returns.columns[cluster_returns.isna().any()].tolist()
    if cols_with_nan:
        cluster_returns = cluster_returns.drop(columns=cols_with_nan)
    
    # Also check for Inf
    cols_with_inf = cluster_returns.columns[np.isinf(cluster_returns).any()].tolist()
    if cols_with_inf:
        cluster_returns = cluster_returns.drop(columns=cols_with_inf)
    
    if cluster_returns.shape[1] < 2:
        return {'weights': {}, 'success': False}
    
    # Limit number of tickers to avoid singular covariance (max 30)
    if len(cluster_returns.columns) > 30:
        # Select top 30 by Sharpe ratio
        sharpe_ratios = cluster_returns.mean() / cluster_returns.std()
        sharpe_ratios = sharpe_ratios.replace([np.inf, -np.inf], np.nan).dropna()
        if len(sharpe_ratios) < 2:
            return {'weights': {}, 'success': False}
        top_tickers = sharpe_ratios.nlargest(30).index.tolist()
        cluster_returns = cluster_returns[top_tickers]
    
    try:
        # Compute expected returns from returns data (annualize monthly mean)
        # mean_historical_return expects PRICES, not returns - so we compute manually
        mu = cluster_returns.mean() * 12  # Annualize monthly returns
        if mu.isna().any() or np.isinf(mu.values).any():
            return {'weights': {}, 'success': False}
        
        # Use Ledoit-Wolf shrinkage for more robust covariance
        S = risk_models.CovarianceShrinkage(cluster_returns, frequency=12).ledoit_wolf()
        # Check S for NaN/Inf (S is a DataFrame, use .values for array check)
        s_nan = np.isnan(S.values).any()
        s_inf = np.isinf(S.values).any()
        if s_nan or s_inf:
            return {'weights': {}, 'success': False}
        
        ef = EfficientFrontier(mu, S, weight_bounds=(config['min_weight'], config['max_weight']))
        ef.add_objective(objective_functions.L2_reg, gamma=config['l2_reg_gamma'])
        ef.max_sharpe(risk_free_rate=config['risk_free_rate_annual'] / 12)
        
        weights = ef.clean_weights()
        weights = {k: v for k, v in weights.items() if v > 1e-4}
        
        return {'weights': weights, 'success': True, 'ef': ef}
    
    except Exception as e:
        return {'weights': {}, 'success': False}


def optimize_all_clusters(data: pd.DataFrame, returns_panel: pd.DataFrame, config: dict) -> dict:
    print("Optimizing portfolios per cluster...")
    
    cluster_weights = {}
    n_clusters = data['cluster'].nunique()
    
    for cluster_id in range(n_clusters):
        cluster_tickers = data[data['cluster'] == cluster_id].index.get_level_values('ticker').unique().tolist()
        print(f"  Cluster {cluster_id}: {len(cluster_tickers)} tickers")
        
        result = optimize_cluster_portfolio(returns_panel, cluster_id, cluster_tickers, config)
        cluster_weights[cluster_id] = result['weights']
        
        if result['success']:
            print(f"    -> {len(result['weights'])} positions selected")
        else:
            print(f"    -> Optimization failed")
    
    return cluster_weights
# =============================================================================
# WALK-FORWARD BACKTEST
# =============================================================================

def run_walkforward_backtest(
    data: pd.DataFrame,
    returns_panel: pd.DataFrame,
    ff_factors: pd.DataFrame,
    config: dict
) -> pd.DataFrame:
    print("Running walk-forward backtest...")
    
    dates = sorted(data.index.get_level_values('date').unique())
    factor_window = config['factor_window_months']
    lookback = config['lookback_months']
    
    start_idx = factor_window + lookback
    
    if start_idx >= len(dates):
        raise ValueError("Not enough data for backtest")
    
    portfolio_returns = []
    portfolio_weights_history = []
    prev_weights = {}
    
    for i in range(start_idx, len(dates)):
        current_date = dates[i]
        lookback_start = dates[i - lookback]
        factor_start = dates[i - factor_window]
        
        print(f"  Rebalancing {current_date.strftime('%Y-%m')} (lookback: {lookback_start.strftime('%Y-%m')} to {dates[i-1].strftime('%Y-%m')})")
        
        # Use xs for cross-section slicing on MultiIndex
        # Slice by date on MultiIndex level 0
        date_level = data.index.get_level_values('date')
        factor_mask = (date_level >= factor_start) & (date_level <= dates[i-1])
        factor_data = data[factor_mask]
        
        opt_returns = returns_panel.loc[lookback_start:dates[i-1]]
        
        factor_cols = ['beta_mkt_rf', 'beta_smb', 'beta_hml', 'beta_rmw', 'beta_cma']
        latest_betas = factor_data.groupby(level=1).last()[factor_cols].dropna()
        
        print(f"    Tickers with betas: {len(latest_betas)}")
        
        if len(latest_betas) < config['n_clusters']:
            print(f"    Warning: Not enough tickers ({len(latest_betas)}) for clustering, using previous weights")
            portfolio_returns.append({'date': current_date, 'return': 0.0})
            portfolio_weights_history.append({'date': current_date, 'weights': prev_weights})
            continue
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(latest_betas)
        kmeans = KMeans(n_clusters=config['n_clusters'], random_state=config['kmeans_random_state'], n_init=config['kmeans_n_init'])
        clusters = kmeans.fit_predict(X_scaled)
        cluster_map = pd.Series(clusters, index=latest_betas.index, name='cluster')
        
        cluster_weights = {}
        for cluster_id in range(config['n_clusters']):
            cluster_tickers = cluster_map[cluster_map == cluster_id].index.tolist()
            result = optimize_cluster_portfolio(opt_returns, cluster_id, cluster_tickers, config)
            cluster_weights[cluster_id] = result['weights']
        
        combined_weights = {}
        n_valid_clusters = sum(1 for w in cluster_weights.values() if w)
        
        if n_valid_clusters == 0:
            print(f"    Warning: No valid clusters, using previous weights")
            portfolio_returns.append({'date': current_date, 'return': 0.0})
            portfolio_weights_history.append({'date': current_date, 'weights': prev_weights})
            continue
        
        for cluster_id, weights in cluster_weights.items():
            if weights:
                for ticker, w in weights.items():
                    combined_weights[ticker] = combined_weights.get(ticker, 0) + w / n_valid_clusters
        
        total_weight = sum(combined_weights.values())
        if total_weight > 0:
            combined_weights = {k: v/total_weight for k, v in combined_weights.items()}
        
        next_date_idx = i + 1
        if next_date_idx < len(dates):
            next_date = dates[next_date_idx]
            # returns_panel is a simple DataFrame (date index, ticker columns)
            if next_date in returns_panel.index:
                next_returns = returns_panel.loc[next_date]
            else:
                next_returns = pd.Series(dtype=float)
            
            port_return = sum(combined_weights.get(t, 0) * next_returns.get(t, 0) for t in combined_weights)
        else:
            port_return = 0.0
        
        portfolio_returns.append({'date': current_date, 'return': port_return})
        portfolio_weights_history.append({'date': current_date, 'weights': combined_weights.copy()})
        prev_weights = combined_weights.copy()
    
    returns_df = pd.DataFrame(portfolio_returns).set_index('date')
    returns_df.index = pd.to_datetime(returns_df.index)
    
    print(f"Backtest complete: {len(returns_df)} months")
    return returns_df
# =============================================================================
# PERFORMANCE EVALUATION
# =============================================================================

def fetch_benchmark_returns(ticker: str, start_date: str, end_date: str) -> pd.Series:
    print(f"Fetching benchmark ({ticker}) returns...")
    
    spy = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False, progress=False)
    # Handle both single ticker (DataFrame with 'Adj Close') and multi-ticker cases
    if isinstance(spy.columns, pd.MultiIndex):
        adj_close = spy['Adj Close'][ticker]
    else:
        adj_close = spy['Adj Close']
    
    spy_returns = adj_close.pct_change().dropna()
    spy_returns.index = pd.to_datetime(spy_returns.index)
    spy_returns = spy_returns.resample('ME').last()
    spy_returns.name = 'benchmark'
    
    return spy_returns


def compute_performance_metrics(strategy_returns: pd.Series, benchmark_returns: pd.Series) -> dict:
    common_idx = strategy_returns.index.intersection(benchmark_returns.index)
    strat = strategy_returns.loc[common_idx]
    bench = benchmark_returns.loc[common_idx]
    
    strat_cum = (1 + strat).cumprod()
    bench_cum = (1 + bench).cumprod()
    
    n_months = len(strat)
    years = n_months / 12
    
    strat_ann_return = strat_cum.iloc[-1] ** (1/years) - 1
    bench_ann_return = bench_cum.iloc[-1] ** (1/years) - 1
    
    strat_ann_vol = strat.std() * np.sqrt(12)
    bench_ann_vol = bench.std() * np.sqrt(12)
    
    strat_sharpe = strat_ann_return / strat_ann_vol if strat_ann_vol > 0 else 0
    bench_sharpe = bench_ann_return / bench_ann_vol if bench_ann_vol > 0 else 0
    
    strat_dd = (strat_cum / strat_cum.cummax() - 1).min()
    bench_dd = (bench_cum / bench_cum.cummax() - 1).min()
    
    strat_hit = (strat > 0).mean()
    bench_hit = (bench > 0).mean()
    
    excess = strat - bench
    excess_ann = excess.mean() * 12
    info_ratio = excess_ann / (excess.std() * np.sqrt(12)) if excess.std() > 0 else 0
    
    metrics = {
        'strategy': {
            'cumulative_return': strat_cum.iloc[-1] - 1,
            'annualized_return': strat_ann_return,
            'annualized_vol': strat_ann_vol,
            'sharpe_ratio': strat_sharpe,
            'max_drawdown': strat_dd,
            'hit_rate': strat_hit,
        },
        'benchmark': {
            'cumulative_return': bench_cum.iloc[-1] - 1,
            'annualized_return': bench_ann_return,
            'annualized_vol': bench_ann_vol,
            'sharpe_ratio': bench_sharpe,
            'max_drawdown': bench_dd,
            'hit_rate': bench_hit,
        },
        'excess': {
            'annualized_return': excess_ann,
            'information_ratio': info_ratio,
        },
        'period': {
            'start': str(strat.index[0]),
            'end': str(strat.index[-1]),
            'months': n_months,
        }
    }
    
    return metrics, strat_cum, bench_cum
def plot_results(strat_cum: pd.Series, bench_cum: pd.Series, metrics: dict, config: dict):
    if not config['plot_results']:
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), height_ratios=[3, 1])
    
    axes[0].plot(strat_cum.index, strat_cum.values, label='Strategy', linewidth=1.5, color='blue')
    axes[0].plot(bench_cum.index, bench_cum.values, label='SPY Benchmark', linewidth=1.5, color='gray', alpha=0.7)
    axes[0].set_title('Cumulative Returns: Strategy vs SPY', fontsize=14)
    axes[0].set_ylabel('Cumulative Return', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    strat_dd = strat_cum / strat_cum.cummax() - 1
    bench_dd = bench_cum / bench_cum.cummax() - 1
    axes[1].fill_between(strat_dd.index, strat_dd.values, 0, alpha=0.3, color='blue', label='Strategy DD')
    axes[1].fill_between(bench_dd.index, bench_dd.values, 0, alpha=0.3, color='gray', label='SPY DD')
    axes[1].set_title('Drawdowns', fontsize=14)
    axes[1].set_ylabel('Drawdown', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if config['save_results']:
        import os
        os.makedirs(config['results_dir'], exist_ok=True)
        plt.savefig(f"{config['results_dir']}/performance.png", dpi=150, bbox_inches='tight')
        print(f"Plot saved to {config['results_dir']}/performance.png")
    
    plt.show()


def print_metrics(metrics: dict):
    print("\n" + "="*60)
    print("PERFORMANCE SUMMARY")
    print("="*60)
    
    s = metrics['strategy']
    b = metrics['benchmark']
    e = metrics['excess']
    p = metrics['period']
    
    print(f"\nPeriod: {p['start']} to {p['end']} ({p['months']} months)")
    
    print(f"\n{'Metric':<30} {'Strategy':>12} {'Benchmark':>12} {'Excess':>12}")
    print("-" * 66)
    print(f"{'Cumulative Return':<30} {s['cumulative_return']:>11.2%} {b['cumulative_return']:>11.2%} {s['cumulative_return']-b['cumulative_return']:>11.2%}")
    print(f"{'Annualized Return':<30} {s['annualized_return']:>11.2%} {b['annualized_return']:>11.2%} {e['annualized_return']:>11.2%}")
    print(f"{'Annualized Volatility':<30} {s['annualized_vol']:>11.2%} {b['annualized_vol']:>11.2%}")
    print(f"{'Sharpe Ratio':<30} {s['sharpe_ratio']:>12.2f} {b['sharpe_ratio']:>12.2f}")
    print(f"{'Max Drawdown':<30} {s['max_drawdown']:>11.2%} {b['max_drawdown']:>11.2%}")
    print(f"{'Hit Rate':<30} {s['hit_rate']:>11.2%} {b['hit_rate']:>11.2%}")
    print(f"{'Information Ratio':<30} {'':>12} {'':>12} {e['information_ratio']:>11.2f}")
    print("="*60)


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    print("="*60)
    print("QUANTITATIVE TRADING STRATEGY PIPELINE")
    print("="*60)
    
    config = CONFIG
    
    # 1. Date range
    start_date, end_date = prepare_date_range(config)
    
    # 2. Fetch S&P 500 symbols
    symbols = fetch_sp500_symbols(config['sp500_url'])
    
    # 3. Download price data
    df = download_price_data(symbols, start_date, end_date)
    
    # 4. Technical indicators
    df = engineer_technical_indicators(df)
    
    # 5. Monthly resampling
    data = resample_to_monthly(df)
    
    # 6. Fama-French factors
    ff_factors = fetch_fama_french_factors(start_date, end_date)
    
    # 7. Factor betas (rolling OLS)
    data = compute_factor_betas(data, ff_factors, config['factor_window_months'])
    
    # 8. Initial clustering (on full sample latest betas)
    data = cluster_stocks(data, config['n_clusters'], config['kmeans_random_state'], config['kmeans_n_init'])
    
    # 9. Prepare returns panel for optimization
    returns_panel = (
        data.unstack('ticker')['adj close']
        .pct_change()
        .dropna(how='all', axis=1)
    )
    
    # 10. Walk-forward backtest
    portfolio_returns = run_walkforward_backtest(data, returns_panel, ff_factors, config)
    
    # 11. Benchmark
    benchmark_returns = fetch_benchmark_returns(
        config['benchmark_ticker'],
        portfolio_returns.index[0].strftime('%Y-%m-%d'),
        portfolio_returns.index[-1].strftime('%Y-%m-%d')
    )
    
    # 12. Performance metrics
    metrics, strat_cum, bench_cum = compute_performance_metrics(
        portfolio_returns['return'],
        benchmark_returns
    )
    
    # 13. Results
    print_metrics(metrics)
    plot_results(strat_cum, bench_cum, metrics, config)
    
    # 14. Save results
    if config['save_results']:
        import os
        os.makedirs(config['results_dir'], exist_ok=True)
        portfolio_returns.to_csv(f"{config['results_dir']}/portfolio_returns.csv")
        metrics_df = pd.DataFrame({
            'strategy': pd.Series(metrics['strategy']),
            'benchmark': pd.Series(metrics['benchmark']),
            'excess': pd.Series(metrics['excess'])
        })
        metrics_df.to_csv(f"{config['results_dir']}/metrics.csv")
        print(f"\nResults saved to {config['results_dir']}/")
    
    print("\nPipeline completed successfully!")
    return portfolio_returns, metrics


if __name__ == '__main__':
    portfolio_returns, metrics = main()
