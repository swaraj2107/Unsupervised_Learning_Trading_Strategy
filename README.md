# Quantitative Trading Strategy Pipeline

An end-to-end quantitative trading framework that combines technical analysis, Fama-French factor modeling, K-Means clustering, and mean-variance portfolio optimization to construct a systematic equity strategy on the S&P 500 universe.

---

## 📊 Overview

This project implements a complete quantitative investment pipeline:

1. **Data Ingestion** – Dynamic S&P 500 universe construction via Wikipedia + historical price data from Yahoo Finance
2. **Feature Engineering** – 8 technical indicators (volatility, momentum, trend, volume)
3. **Risk Factor Modeling** – Rolling Fama-French 5-factor regressions to estimate dynamic factor exposures
4. **Clustering** – K-Means grouping of stocks by factor betas for regime-aware allocation
5. **Portfolio Optimization** – Mean-variance optimization (PyPortfolioOpt) with turnover constraints
6. **Walk-Forward Backtest** – Monthly rebalancing with 12-month lookback windows
7. **Performance Attribution** – Benchmark comparison vs. SPY buy-and-hold
---

## 🏗️ Architecture

```
┌─────────────────┐
│  S&P 500 Tickers │  ← Wikipedia
└────────┬────────┘
         ▼
┌─────────────────┐
│  Price History   │  ← yfinance (13+ years)
└────────┬────────┘
         ▼
┌─────────────────┐
│ Technical Feats  │  ← Garman-Klass, RSI, BB, ATR, MACD, Dollar Vol
└────────┬────────┘
         ▼
┌─────────────────┐     ┌──────────────────┐
│ Monthly Resample │     │ Fama-French 5F   │  ← Ken French Data Library
└────────┬────────┘     └────────┬─────────┘
         ▼                       ▼
┌───────────────────────────────────────┐
│  Rolling OLS (60-month window)        │  → Factor Betas (Mkt, SMB, HML, RMW, CMA)
└───────────────────┬───────────────────┘
                    ▼
         ┌────────────────────┐
         │  K-Means (k=4)     │  → Cluster Assignments
         └────────┬───────────┘
                  ▼
         ┌────────────────────┐
         │ Mean-Variance Opt  │  ← PyPortfolioOpt (max_sharpe, L2 reg, turnover cap)
         └────────┬───────────┘
                  ▼
         ┌────────────────────┐
         │ Walk-Forward Test  │  ← Monthly rebalance, 12M lookback
         └────────┬───────────┘
                  ▼
         ┌────────────────────┐
         │ Performance Report │  ← Cumulative returns, SPY benchmark
         └────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Jupyter Notebook / JupyterLab

### Installation

```bash
# Clone the repository
git clone <https://github.com/swaraj2107/Unsupervised_Learning_Trading_Strategy>
cd quantitative-trading-pipeline

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Required Packages

```txt
yfinance
pandas
numpy
pandas-ta
statsmodels
pandas-datareader
scikit-learn
PyPortfolioOpt
matplotlib
jupyter
```

Or install via `pip install -r requirements.txt` (create this file from the list above).

---

## 📓 Usage

Open and run the main notebook:

```bash
jupyter notebook main_program.ipynb
```

The notebook executes sequentially through all pipeline stages:

| Section | Description |
|---------|-------------|
| **1. Data Ingestion** | Fetch S&P 500 symbols, download 13+ years of OHLCV data |
| **2. Technical Indicators** | Compute 8 features per ticker |
| **3. Monthly Resampling** | Aggregate to month-end frequency |
| **4. Fama-French Factors** | Download FF5 factors, run rolling 60M OLS |
| **5. K-Means Clustering** | Group stocks by factor betas (k=4) |
| **6. Portfolio Optimization** | Mean-variance with constraints per cluster |
| **7. Walk-Forward Backtest** | Monthly rebalance, out-of-sample returns |
| **8. Performance Evaluation** | Cumulative returns vs. SPY benchmark |
---

## 🔬 Methodology Details

### Technical Indicators

| Indicator | Formula | Purpose |
|-----------|---------|---------|
| Garman-Klass Vol | `0.5*(ln(H)-ln(L))² - (2ln2-1)*(ln(C)-ln(O))²` | Intraday volatility estimator |
| RSI(20) | `100 - 100/(1 + RS)` | Momentum oscillator |
| Bollinger Bands(20) | `MA ± 2σ` on log-prices | Mean reversion / volatility |
| ATR(14) | `EMA(TR, 14)` normalized | Volatility regime |
| MACD(12,26,9) | `EMA12 - EMA26` normalized | Trend / momentum |
| Dollar Volume | `Adj Close × Volume / 1e6` | Liquidity filter |

### Fama-French 5-Factor Model

```
R_i - R_f = α + β_MKT·MKT + β_SMB·SMB + β_HML·HML + β_RMW·RMW + β_CMA·CMA + ε
```

- **Rolling window**: 60 months
- **Frequency**: Monthly (aligned with rebalance)
- **Output**: Time-varying factor betas per ticker

### Clustering

- **Algorithm**: K-Means (k=4, `n_init=10`, `random_state=42`)
- **Features**: 5 factor betas (standardized)
- **Interpretation**: Regime-based grouping (e.g., Value, Growth, Defensive, Cyclical)

### Portfolio Optimization

```python
# PyPortfolioOpt configuration
ef = EfficientFrontier(mu, S)
ef.add_objective(objective_functions.L2_reg, gamma=0.1)  # Ridge regularization
ef.add_constraint(lambda w: w >= lower_bound)           # Min weight per asset
ef.add_constraint(lambda w: w <= upper_bound)           # Max weight per asset
ef.max_sharpe(risk_free_rate=0.02/12)
```

- **Objective**: Maximize Sharpe ratio
- **Regularization**: L2 (γ=0.1) for stability
- **Constraints**: Long-only, min/max position bounds
- **Turnover control**: Weight carry-forward on optimization failure

### Backtest Design

| Parameter | Value |
|-----------|-------|
| Rebalance Frequency | Monthly (month-end) |
| Lookback Window | 12 months |
| Factor Window | 60 months |
| Universe | S&P 500 (dynamic) |
| Benchmark | SPY Buy & Hold |
| Period | Nov 2019 – Nov 2026 |
---

## 📈 Results

The strategy generates monthly returns that are compared against SPY buy-and-hold. Key metrics (run the notebook to compute):

- **Cumulative Return** (Strategy vs. SPY)
- **Annualized Sharpe Ratio**
- **Maximum Drawdown**
- **Hit Rate / Win Month %**
- **Turnover Statistics**

![Performance Chart](docs/performance_chart.png)  <!-- Add chart after running -->

---

## 📁 Project Structure

```
quantitative-trading-pipeline/
├── main_program.ipynb          # Main analysis notebook
├── main_proram.py              # Exported Python script (typo in filename)
├── requirements.txt            # Python dependencies
├── .gitignore
├── .clinerules/                # Project-specific rules
│   ├── jupytext.toml
│   └── notebooks_clinerules_v1.md
└── README.md                   # This file
```

---

## ⚠️ Known Limitations

1. **Look-ahead Bias Mitigation**: All factor estimations use trailing 60-month windows; portfolio optimization uses only data available at rebalance date.
2. **Survivorship Bias**: S&P 500 list is current; historical constituents not reconstructed.
3. **Transaction Costs**: Not modeled (slippage, commissions, market impact).
4. **Short Selling**: Long-only constraint applied.
5. **Data Quality**: Yahoo Finance adjusted closes may have occasional errors.

---

## 🔮 Future Enhancements

- [ ] Transaction cost modeling (bid-ask, commissions)
- [ ] Historical S&P 500 reconstitution (survivorship bias correction)
- [ ] Alternative risk models (Hierarchical Risk Parity, Black-Litterman)
- [ ] Factor timing / dynamic factor allocation
- [ ] Walk-forward hyperparameter optimization (k, lookback, γ)
- [ ] Regime detection (HMM) for adaptive clustering
- [ ] Live trading integration (Interactive Brokers, Alpaca)
- [ ] Docker containerization for reproducibility

---

## 📚 References

- Fama, E. F., & French, K. R. (2015). *A five-factor asset pricing model*. Journal of Financial Economics.
- Garman, M. B., & Klass, M. J. (1980). *On the estimation of security price volatilities from historical data*. Journal of Business.
- Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance.
- Pedersen, L. H. (2015). *Efficiently Inefficient: How Smart Money Invests and Market Prices Are Determined*. Princeton University Press.
- PyPortfolioOpt Documentation: https://pyportfolioopt.readthedocs.io/

---

## 📄 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request with:

1. Clear description of the change
2. Tests (if applicable)
3. Updated documentation

---

## 👤 Author

**Swaraj** – Quantitative Researcher  
GitHub: [@swaraj2107](https://github.com/swaraj2107)

---

*Disclaimer: This project is for educational and research purposes only. It does not constitute financial advice. Past performance is not indicative of future results. Trade at your own risk.*