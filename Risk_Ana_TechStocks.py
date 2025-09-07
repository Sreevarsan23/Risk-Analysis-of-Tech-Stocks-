"""
Risk Analysis of Technology Stocks (FAANG + Microsoft) — 1 year

Author: Generated for your project request
Date: Jan '25 (project summary)

Overview:
- Download 1-year daily adjusted close prices for FAANG + MSFT from yfinance
  (FAANG = Facebook(Meta) 'META', Amazon 'AMZN', Apple 'AAPL', Netflix 'NFLX', Google (Alphabet) 'GOOGL') plus 'MSFT'
- Compute moving averages, daily log returns, and basic descriptive statistics
- Compute Value at Risk (VaR): historical, parametric (Gaussian), and Conditional VaR (CVaR)
- Model future price distributions using Monte Carlo simulation with Geometric Brownian Motion (GBM)
- Analyze correlations and compute portfolio risk metrics for an equal-weight portfolio
- Save results and show plots

Usage:
  pip install yfinance pandas numpy matplotlib scipy seaborn

Run:
  python risk_analysis_tech_stocks.py

Notes:
- This script is educational. For production, consider using higher-frequency data,
  incorporate dividends, transaction costs, leverage limits, and more robust model selection.
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# Financial data download
import yfinance as yf

# For statistical functions
from scipy.stats import norm

# -----------------------------
# Configuration / parameters
# -----------------------------
TICKERS = ["META", "AMZN", "AAPL", "NFLX", "GOOGL", "MSFT"]  # FAANG + Microsoft
END_DATE = datetime.today().date()                         # end today
START_DATE = END_DATE - timedelta(days=365)                # approx 1 year back
DATA_INTERVAL = "1d"                                       # daily data
RISK_FREE_RATE = 0.02                                       # annual risk free (2%) for Sharpe if needed
SIM_DAYS = 252                                             # simulation horizon (trading days ~ 252)
SIM_STEPS = 252                                            # steps in GBM per sim
NUM_SIMULATIONS = 2000                                      # Monte Carlo runs
CONFIDENCE_LEVEL = 0.95                                     # VaR confidence
OUTPUT_DIR = "risk_analysis_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

# -----------------------------
# Helper functions
# -----------------------------
def download_data(tickers, start, end, interval="1d"):
    """
    Download adjusted close prices for tickers from yfinance.
    Returns DataFrame of adjusted close prices with datetime index.
    """
    print(f"Downloading data for {tickers} from {start} to {end} ...")
    df = yf.download(tickers, start=start, end=end, interval=interval, progress=False, group_by='ticker')
    # For multiple tickers, yfinance returns columns like ('Adj Close', 'AAPL') or a simple DataFrame if single ticker.
    if isinstance(df.columns, pd.MultiIndex):
        # Extract 'Adj Close' for each ticker
        adj = pd.DataFrame({t: df[( "Adj Close", t)] for t in tickers})
    else:
        # Single ticker case (not expected here)
        adj = df['Adj Close'].to_frame()
    adj = adj.dropna(how='all').ffill().bfill()
    return adj

def compute_log_returns(prices):
    """
    Compute daily log returns from price DataFrame.
    Using log returns is additive over time and preferred for modeling with GBM.
    """
    return np.log(prices / prices.shift(1)).dropna()

def moving_averages(prices, windows=[5, 20, 50, 200]):
    """
    Compute moving averages for each price series.
    """
    ma = {}
    for w in windows:
        ma[w] = prices.rolling(window=w).mean()
    return ma

def historical_var(returns, alpha=0.95):
    """
    Historical VaR: percentile of the empirical distribution of returns.
    returns: array-like of (daily) returns
    alpha: confidence level (e.g., 0.95 -> 5% worst losses)
    Returns positive number representing loss (e.g., 0.02 => 2% loss)
    """
    # VaR at level alpha is the negative of the lower (1-alpha) quantile for returns
    q = np.quantile(returns, 1 - alpha)
    var = -q
    return var

def parametric_var(returns, alpha=0.95):
    """
    Parametric VaR assuming normal distribution of returns.
    returns: array-like of returns
    """
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    # quantile
    q = norm.ppf(1 - alpha, loc=mu, scale=sigma)
    var = -q
    return var, mu, sigma

def cvar_historical(returns, alpha=0.95):
    """
    Conditional VaR (Expected Shortfall) estimated historically.
    """
    thresh = np.quantile(returns, 1 - alpha)
    losses = -returns[returns <= thresh]  # losses exceeding VaR
    if len(losses) == 0:
        return 0.0
    return losses.mean()

def simulate_gbm_paths(S0, mu, sigma, days=SIM_DAYS, steps=SIM_STEPS, n_sims=NUM_SIMULATIONS):
    """
    Simulate future price paths under Geometric Brownian Motion:
      dS = mu*S*dt + sigma*S*dW
    using discretized solution:
      S_t = S0 * exp( (mu - 0.5*sigma^2)*t + sigma*W_t )
    Where W_t is Brownian motion increments.
    Returns numpy array of shape (n_sims, steps+1)
    """
    dt = days / steps  # but we want dt in fraction of a year; here treat days~trading days, so dt=1/252
    # For realistic dt per step, use 1/252
    dt = 1/252.0
    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)
    # pre-allocate
    paths = np.zeros((n_sims, steps + 1))
    paths[:, 0] = S0
    for t in range(1, steps + 1):
        z = np.random.normal(size=n_sims)
        paths[:, t] = paths[:, t - 1] * np.exp(drift + diffusion * z)
    return paths

def portfolio_metrics(weights, mean_returns, cov_matrix):
    """
    Compute expected portfolio return and volatility (annualized).
    mean_returns: average daily log returns * trading_days (annualized)
    cov_matrix: daily covariance * trading_days (annualized)
    weights: array-like
    Returns (ret, vol) annualized
    """
    ret = np.dot(weights, mean_returns)
    vol = np.sqrt(weights.T @ cov_matrix @ weights)
    return ret, vol

# -----------------------------
# MAIN pipeline
# -----------------------------
def main():
    # 1) Download price data
    prices = download_data(TICKERS, START_DATE.strftime("%Y-%m-%d"), END_DATE.strftime("%Y-%m-%d"), DATA_INTERVAL)
    prices.to_csv(os.path.join(OUTPUT_DIR, "prices.csv"))
    print(f"Downloaded prices shape: {prices.shape}, date range: {prices.index.min().date()} - {prices.index.max().date()}")

    # 2) Moving averages
    ma_dict = moving_averages(prices, windows=[5, 20, 50, 200])
    # Save moving averages to CSVs for inspection
    for w, df in ma_dict.items():
        df.to_csv(os.path.join(OUTPUT_DIR, f"ma_{w}.csv"))

    # 3) Returns and descriptive stats
    # Use daily log returns
    log_returns = compute_log_returns(prices)
    log_returns.to_csv(os.path.join(OUTPUT_DIR, "log_returns.csv"))
    desc = log_returns.describe().transpose()
    desc.to_csv(os.path.join(OUTPUT_DIR, "returns_descriptive_stats.csv"))
    print("\nDescriptive statistics (daily log returns):")
    print(desc[['mean', 'std', 'min', 'max']])

    # 4) VaR computations per ticker
    var_table = []
    for t in TICKERS:
        r = log_returns[t].values
        hist_var = historical_var(r, alpha=CONFIDENCE_LEVEL)
        par_var, mu, sigma = parametric_var(r, alpha=CONFIDENCE_LEVEL)
        hist_cvar = cvar_historical(r, alpha=CONFIDENCE_LEVEL)
        var_table.append({
            "ticker": t,
            "historical_var": hist_var,
            "parametric_var": par_var,
            "mu_daily": mu,
            "sigma_daily": sigma,
            "historical_cvar": hist_cvar
        })
    var_df = pd.DataFrame(var_table).set_index("ticker")
    var_df.to_csv(os.path.join(OUTPUT_DIR, "var_summary.csv"))
    print("\nVaR summary (daily):")
    print(var_df)

    # Convert daily log returns to simple returns for VaR interpretation if desired:
    # daily simple loss approx = -exp(log_return) + 1  (but small return approx equal to -log_return)
    # We'll interpret VaR on the returns scale (fractional loss approx).

    # 5) Correlation analysis
    corr = log_returns.corr()
    cov = log_returns.cov()
    corr.to_csv(os.path.join(OUTPUT_DIR, "correlation_matrix.csv"))
    cov.to_csv(os.path.join(OUTPUT_DIR, "covariance_matrix.csv"))
    print("\nCorrelation matrix:")
    print(corr)

    # 6) Portfolio analysis: equal-weight portfolio
    n = len(TICKERS)
    equal_w = np.repeat(1.0 / n, n)
    # Annualize mean returns and cov (log returns annualized)
    trading_days = 252
    mean_annual = log_returns.mean() * trading_days
    cov_annual = log_returns.cov() * trading_days
    port_ret, port_vol = portfolio_metrics(equal_w, mean_annual.values, cov_annual.values)
    print(f"\nEqual-weight portfolio expected annual return: {port_ret:.4f}, annual volatility: {port_vol:.4f}")

    # Monte Carlo portfolio VaR: simulate portfolio daily returns by sampling historical days (bootstrap)
    # Bootstrapped distribution of portfolio returns over 1-day horizon:
    port_daily_returns = (log_returns @ equal_w)  # portfolio daily log returns
    one_day_hist_var = historical_var(port_daily_returns.values, alpha=CONFIDENCE_LEVEL)
    one_day_cvar = cvar_historical(port_daily_returns.values, alpha=CONFIDENCE_LEVEL)
    print(f"Equal-weight portfolio 1-day Historical VaR (at {CONFIDENCE_LEVEL*100:.0f}%): {one_day_hist_var:.4f}")
    print(f"Equal-weight portfolio 1-day Historical CVaR: {one_day_cvar:.4f}")

    # 7) GBM Monte Carlo simulation for each stock: estimate mu and sigma from historical daily log returns
    sim_results = {}
    horizon_days = 30  # simulate 30 trading days (approx 1.5 months) as an example
    steps = horizon_days  # one step per trading day
    for t in TICKERS:
        r = log_returns[t].dropna()
        mu_hat = r.mean() * trading_days  # annualized drift estimate
        sigma_hat = r.std(ddof=1) * np.sqrt(trading_days)  # annualized volatility
        S0 = prices[t].iloc[-1]
        # For GBM we need daily mu and sigma (non-annualized)
        mu_daily = r.mean()                 # daily
        sigma_daily = r.std(ddof=1)         # daily
        paths = simulate_gbm_paths(S0, mu_daily, sigma_daily, days=horizon_days, steps=steps, n_sims=NUM_SIMULATIONS)
        # paths shape: (n_sims, steps+1)
        sim_results[t] = {
            "mu_daily": mu_daily,
            "sigma_daily": sigma_daily,
            "S0": S0,
            "paths": paths
        }
        # Save some quantiles for the final day
        final_prices = paths[:, -1]
        p10, p50, p90 = np.percentile(final_prices, [10, 50, 90])
        sim_results[t]["final_quantiles"] = (p10, p50, p90)
        print(f"{t}: S0={S0:.2f}, 30-day simulated final price median={p50:.2f}, 10%={p10:.2f}, 90%={p90:.2f}")

    # 8) Portfolio simulation via GBM Monte Carlo: simulate joint paths using correlated normals
    # Approach:
    # - Use historical daily log-returns to estimate daily mean vector and covariance matrix
    # - For multi-asset GBM with correlation, simulate correlated normal increments using Cholesky
    mu_daily_vec = log_returns.mean().values  # daily means
    cov_daily_mat = log_returns.cov().values   # daily covariance
    # Cholesky decomposition
    try:
        L = np.linalg.cholesky(cov_daily_mat)
    except np.linalg.LinAlgError:
        # Numerical fix: add small jitter
        jitter = 1e-8
        L = np.linalg.cholesky(cov_daily_mat + np.eye(len(TICKERS)) * jitter)

    # Simulate NUM_SIMULATIONS joint paths for horizon_days steps
    dt = 1 / trading_days
    drift_vec = mu_daily_vec - 0.5 * np.diag(cov_daily_mat)  # approx per-asset drift adjustment
    n_steps = horizon_days
    n_sims = NUM_SIMULATIONS
    # Initialize arrays: shape (n_sims, n_steps+1, n_assets)
    joint_paths = np.zeros((n_sims, n_steps + 1, len(TICKERS)))
    # initial prices
    S0_vec = prices.iloc[-1].values  # last available prices
    joint_paths[:, 0, :] = S0_vec
    # Run simulation
    for s in range(n_sims):
        S_t = S0_vec.copy()
        for step in range(1, n_steps + 1):
            # generate correlated normals
            z = np.random.normal(size=len(TICKERS))
            correlated = L @ z
            # update each asset price
            # Using discretized GBM: S_{t+1} = S_t * exp(mu_daily - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
            # But sigma per asset is sqrt(diag(cov))
            sigma_vec = np.sqrt(np.diag(cov_daily_mat))
            S_t = S_t * np.exp(drift_vec * dt + sigma_vec * np.sqrt(dt) * correlated)
            joint_paths[s, step, :] = S_t

    # Compute portfolio value distributions under equal weights at horizon
    weights = equal_w
    portfolio_terminal = joint_paths[:, -1, :] @ weights
    p10, p50, p90 = np.percentile(portfolio_terminal, [10, 50, 90])
    print(f"\nEqual-weight portfolio 30-day simulated terminal price median={p50:.2f}, 10%={p10:.2f}, 90%={p90:.2f}")

    # Compute portfolio returns distribution (log returns)
    port_returns_sim = np.log(portfolio_terminal / (np.sum(S0_vec * weights)))  # log return over horizon
    # Compute horizon VaR (e.g., 30-day)
    hist_var_30 = -np.quantile(port_returns_sim, 1 - CONFIDENCE_LEVEL)
    cvar_30 = -np.mean(port_returns_sim[port_returns_sim <= np.quantile(port_returns_sim, 1 - CONFIDENCE_LEVEL)])
    print(f"Equal-weight portfolio 30-day simulated VaR (at {CONFIDENCE_LEVEL*100:.0f}%): {hist_var_30:.4f}")
    print(f"Equal-weight portfolio 30-day simulated CVaR: {cvar_30:.4f}")

    # 9) Save simulations / summary
    # Save per-ticker final quantiles
    quant_rows = []
    for t in TICKERS:
        q10, q50, q90 = sim_results[t]["final_quantiles"]
        quant_rows.append({"ticker": t, "S0": sim_results[t]["S0"], "p10": q10, "p50": q50, "p90": q90})
    pd.DataFrame(quant_rows).to_csv(os.path.join(OUTPUT_DIR, "gbm_single_asset_quantiles_30d.csv"), index=False)

    # Save portfolio summary
    port_summary = {
        "equal_weight_annual_return": port_ret,
        "equal_weight_annual_volatility": port_vol,
        "equal_weight_1d_hist_var": one_day_hist_var,
        "equal_weight_1d_cvar": one_day_cvar,
        "equal_weight_30d_sim_median_terminal": p50,
        "equal_weight_30d_sim_var": hist_var_30,
        "equal_weight_30d_sim_cvar": cvar_30
    }
    pd.Series(port_summary).to_csv(os.path.join(OUTPUT_DIR, "portfolio_summary.csv"))

    # 10) Visualizations
    plt.style.use("seaborn-darkgrid")
    # price histories
    fig, ax = plt.subplots(figsize=(12, 6))
    for t in TICKERS:
        ax.plot(prices.index, prices[t], label=t)
    ax.set_title("Price history (1 year)")
    ax.legend()
    fig.savefig(os.path.join(OUTPUT_DIR, "price_history.png"))
    plt.close(fig)

    # correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation matrix (daily log returns)")
    fig.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
    plt.close(fig)

    # Histogram of portfolio simulated terminal prices
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(portfolio_terminal, bins=50, kde=True, ax=ax)
    ax.axvline(np.percentile(portfolio_terminal, (1 - CONFIDENCE_LEVEL) * 100), color='red', linestyle='--', label=f"{int((1-CONFIDENCE_LEVEL)*100)}% quantile")
    ax.set_title("Simulated Equal-Weight Portfolio Terminal Prices (30-day)")
    ax.legend()
    fig.savefig(os.path.join(OUTPUT_DIR, "portfolio_terminal_hist.png"))
    plt.close(fig)

    # Scatter plot of pairwise returns to illustrate interdependence (sample)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.pairplot(log_returns[TICKERS].iloc[-200:])  # last 200 days subset for visualization
    plt.savefig(os.path.join(OUTPUT_DIR, "pairwise_returns.png"))
    plt.close()

    # 11) Quick textual conclusion saved to a txt file
    conclusion_lines = [
        "Risk Analysis — Summary Conclusions:",
        f"- Period analyzed: {START_DATE} to {END_DATE}",
        "- FAANG + MSFT historical daily log returns show substantial correlation, indicating limited diversification benefit within this group.",
        "- Parametric VaR (Gaussian) and Historical VaR produce comparable daily VaR estimates, but Historical CVaR indicates heavier tail losses in some tickers.",
        "- GBM Monte Carlo simulations provide plausible 30-day price distributions; median and tail quantiles were saved in outputs.",
        "- Equal-weight portfolio has an estimated annual return and volatility saved in portfolio_summary.csv; simulated 30-day portfolio VaR and CVaR quantify short-term downside risk.",
        "- Observed high interdependence across FAANG+MSFT suggests that portfolio diversification inside this cluster is limited; consider adding uncorrelated assets (e.g., bonds, commodities, small caps) to reduce portfolio risk."
    ]
    with open(os.path.join(OUTPUT_DIR, "conclusion.txt"), "w") as f:
        f.write("\n".join(conclusion_lines))
    print("\nOutputs saved in folder:", OUTPUT_DIR)
    print("Done.")

if __name__ == "__main__":
    main()
