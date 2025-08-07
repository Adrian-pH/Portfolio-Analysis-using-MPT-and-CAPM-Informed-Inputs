# -*- coding: utf-8 -*-
"""
Created on Mon Aug  4 18:19:46 2025

@author: Adrian.ph689

Description
-----------
Compares portfolio performance of MPT optimised portfolios using EWMA and CAPM inputs from 2019-2023 with quarterly rebalancing.
"""

import datetime as dt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
from scipy.optimize import minimize

#%% Importing Stock Data

#Apple, Johnson & Johnson, Exxon Mobil, Nvidia, JPMorga Chase, S&P 500 ETF
tickers = ['AAPL', 'JNJ', 'XOM', 'NVDA', 'JPM', 'SPY']  # tickers for downloading
start = dt.datetime(2019, 1, 1)                         # start of period
end = dt.datetime(2023, 12, 31)                         # end of period
df = yf.download(tickers, start=start, end=end)

Close = df['Close'].copy()                              # getting close prices

#%% Defining functions

def Returns(S):
    """
    Calculates the log day-to-day return of an asset.

    Parameters
    ----------
    S : pd.Series
        Series of asset close prices.

    Returns
    -------
    pd.Series
        The day-to-day returns of the asset.

    """
    return np.log(S / S.shift(1))

# EWMA functions
def EWMA_Cov(R_df, a):
    """
    Calculates the EWMA covariance of an asset DataFrame.

    Parameters
    ----------
    R_df : pd.DataFrame
        DataFrame of asset returns.
    a : float
        EWMA smoothing factor.

    Returns
    -------
    np.ndarray
        EWMA covariance matrix.

    """
    cov_df = R_df.ewm(alpha=a).cov(pairwise=True)
    last_date = cov_df.index.get_level_values(0).max()
    cov_matrix = cov_df.loc[last_date]
    return cov_matrix.values

def EWMA_Drift(R, a):
    """
    Calculates the EWMA drift of a return series to date.

    Parameters
    ----------
    R : pd.Series
        Asset's returns.

    a : float
        EWMA smoothing factor.

    Returns
    -------
    pd.Series
        EWMA drift over time.

    """
    return R.ewm(alpha=a).mean()

def EWMA_Var(R, a):
    """
    Calculates the EWMA variance of a return series to date.

    Parameters
    ----------
    R : pd.Series
        Asset's returns.

    a : float
        EWMA smoothing factor.

    Returns
    -------
    pd.Series
        EWMA variance over time.

    """
    return R.ewm(alpha=a).var()

#CAPM functions
def CAPM_regression_series(R_i, R_M, alpha):
    """
    Performs WLS CAPM regression to compute time series of alpha, beta, and residual variance.

    Parameters
    ----------
    R_i : pd.Series
        Asset returns.
    R_M : pd.Series
        Market returns.
    alpha : float
        EWMA smoothing factor.

    Returns
    -------
    pd.DataFrame
        Time series DataFrame with columns ['Alpha', 'Beta', 'eVar'].
    """
    df = pd.concat([R_i, R_M], axis=1).dropna()
    df.columns = ['R_i', 'R_M']
    alphas, betas, e_vars = [], [], []

    for t in range(len(df)):
        sub_df = df.iloc[:t+1]
        X = sm.add_constant(sub_df['R_M'], has_constant='add')
        y = sub_df['R_i']
        weights = (1 - alpha) ** np.arange(t, -1, -1)[::-1]
        weights /= weights.sum()

        try:
            model = sm.WLS(y, X, weights=weights).fit()
            alpha_val = model.params.get('const', 0.0)
            beta_val = model.params.get('R_M', 0.0)
            residuals = y - model.predict(X)
            e_var_val = np.average(residuals**2, weights=weights)
        except Exception:
            alpha_val = np.nan
            beta_val = np.nan
            e_var_val = np.nan

        alphas.append(alpha_val)
        betas.append(beta_val)
        e_vars.append(e_var_val)

    return pd.DataFrame({
        'Alpha': alphas,
        'Beta': betas,
        'eVar': e_vars
    }, index=df.index)

def CAPM_Drift(alpha_df, beta_df, drift_M):
    """
    Calculates the CAPM drift of an asset DataFrame.

    Parameters
    ----------
    alpha_df : pd.DataFrame
        DataFrame of asset alphas.
    beta_df : pd.DataFrame
        DataFrame of asset betas.
    drift_M : pd.Series
        Series of index drifts.

    Returns
    -------
    pd.DataFrame
        DataFrame of asset drifts.

    """
    return alpha_df + beta_df.mul(drift_M, axis=0)

def CAPM_Var(beta_df, e_var_df, var_M):
    """
    Calculates the CAPM variance of an asset DataFrame.

    Parameters
    ----------
    beta_df : pd.DataFrame
        DataFrame of asset betas.
    e_var_df : pd.DataFrame
        DataFrame of asset e_vars.
    var_M : pd.Series
        Series of index variances.

    Returns
    -------
    pd.DataFrame
        DataFrame of asset variances.

    """
    return beta_df.pow(2).mul(var_M, axis=0) + e_var_df

def CAPM_Cov(beta_df, e_var_df, var_M):
    """
    Calculates the CAPM covariance of an asset DataFrame.

    Parameters
    ----------
    beta_s : pd.DataFrame
        DataFrame of asset betas.
    e_var_s : pd.DataFrame
        DataFrame of asset e_vars.
    var_M : pd.Series
        Series of index variances.

    Returns
    -------
    np.ndarray
        CAPM covariance matrix.

    """
    # Get latest date
    last_date = beta_df.index.max()

    # Get values at latest date
    betas = beta_df.loc[last_date].values
    e_vars = e_var_df.loc[last_date].values
    market_var = var_M.loc[last_date]

    # Outer product for systematic covariance: beta_i * beta_j * var_M
    systematic_cov = np.outer(betas, betas) * market_var

    # Diagonal matrix of idiosyncratic risk (e_var)
    idiosyncratic_cov = np.diag(e_vars)

    return systematic_cov + idiosyncratic_cov


def Optimise_Portfolio(drift, cov, r, mn_w, mx_w, objective, n_trial):
    """
    Optimizes a portfolio to find the weights that maximise the Sharpe Ratio.

    Parameters
    ----------
    drift : np.ndarray
        Array of expected asset returns.
    cov : np.ndarray
        Covariance matrix of assets.
    r : foat
        The risk-free interest rate.
    mn_w: float
        The minimum weight an asset can hold.
    mx_w: float
        The maximum weight an asset can hold.
    objective: str
        Objective of optimisation: max(Sharpe ratio) or min(Variance)
    n_trial : int
        The number of attempts to find the optimum

    Returns
    -------
    np.ndarray
        Array of weights that maximise teh Sharpe ratio.

    """
    def Sharpe_Ratio(mu, sigma, r):                     # Defining the Sharpe Ratio
        return (mu - r) / sigma
    
    def max_sharpe(w):                                  # optimal portfolio maximizes Sharpe ratio
        returns = np.dot(w, drift)
        volatility = np.sqrt(np.dot(w, np.dot(cov, w)))
        return -Sharpe_Ratio(returns, volatility, r)    # max Sharpe = - min Sharpe
    
    N = len(drift)
    
    bounds = [(mn_w,mx_w)] * N                                      # long only condition on w with max and min bounds
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]  # sum of w must equal 1
    
    # keeping track of best portfolio
    best_result = None
    low_var = np.inf
    high_sharpe = -np.inf
    
    for n in range(n_trial):
        
        # generating random guess that sums to 1
        w0 = np.random.uniform(mn_w, mx_w, size=N)
        w0 /= np.sum(w0)
        
        if objective == 'sharpe':
            # minimze(target_function (-Sharpe ratio), initial weights, bounds, constraints)
            opt_portfolio = minimize(max_sharpe, w0, bounds=bounds, constraints=constraints)
            
            # checks if best portfolio found
            if opt_portfolio.success:
                sharpe = -opt_portfolio.fun
                if sharpe > high_sharpe:
                    high_sharpe = sharpe
                    best_result = opt_portfolio
            
        elif objective == 'var':
            # minimze(target_function (Sharpe ratio), initial weights, bounds, constraints)
            opt_portfolio = minimize(lambda w: w @ cov @ w, w0, bounds=bounds, constraints=constraints)
            
            # checks if best portfolio found
            if opt_portfolio.success:
                var = opt_portfolio.fun
                if var < low_var:
                    low_var = var
                    best_result = opt_portfolio
                    
    return best_result.x

def Turnover(wealth_df, weights_df):
    """
    Finds the total turnover (wealth loss and recovery time) over a portfolio's lifetime.

    Parameters
    ----------
    wealth : pd.DataFrame
        The wealth growth of a portfolio.
    weight : pd.DataFrame
        The weight DataFrame of a portfolio.

    Returns
    -------
    Q_Turnover : pd.Series
        The quarterly turnovers over a portfolio's lifetime.
    Y_Turnover : pd.Series
        The annual turnovers over a portfolio's lifetime.
    """
    Q_Turnover = [0]
    
    for Q in range(1, len(weights_df)):
        # Getting dates in quarter
        current_Q = weights_df.index[Q]
        prev_Q = weights_df.index[Q-1]
        end_date = Dates[Q+1]
        
        portfolio_value = wealth_df.loc[:end_date].iloc[-1]            # getting portfolio value
        asset_value = portfolio_value * weights_df.loc[prev_Q].values  # getting value per asset
       
        weight_dif = weights_df.loc[current_Q].values - weights_df.loc[prev_Q].values  # Finding the change in weights after rebalancing
        
        turnover = np.sum(np.abs(asset_value * weight_dif))         # Calculating the turnover cash value
        
        Q_Turnover.append(turnover)   
    
    Q_Turnover = pd.Series(Q_Turnover, index=weights_df.index)      # Creating quarletly turnover Series
    Y_Turnover = Q_Turnover.groupby(Q_Turnover.index.year).sum()    # Creating yearly turnover Series
    
    return Q_Turnover, Y_Turnover

def Annual_Sharpe(wealth_df, r):
    """
    Calculates the annual Sharpe ratio for a portfolio

    Parameters
    ----------
    wealth : pd.DataFrame
        The wealth growth of a portfolio.
    r : float
        The risk-free interest rate.

    Returns
    -------
    Sharpe_df : pd.DataFrame
        DataFrame of a portfolio's annual Sharpe ratios.

    """
    # Calculating daily returns of portfolio
    daily_returns = np.log(wealth_df).diff().dropna()
 
    # Creating DataFrame for storage  
    start_year = daily_returns.index.min().year
    end_year = daily_returns.index.max().year
    Sharpe_df = pd.DataFrame(index=range(start_year, end_year+1), columns=['Annual Sharpe Ratio'])
    
    # Calculating annual Sharpe ratio
    for year in Sharpe_df.index:
        annual_return = daily_returns[daily_returns.index.year == year]     # getting returns for the year
        mu = annual_return.mean()
        sigma = annual_return.std()

        if sigma != 0:                                  # Avoid / 0 error
            Sharpe = (mu - r/252) / sigma * np.sqrt(252)    # annualised from 252 trading days
        else:
            Sharpe = np.nan
            
        Sharpe_df.loc[year] = Sharpe
        
    return Sharpe_df

def Drawdown(wealth_df):
    """
    Returns a time series of daily drawdowns for a portfolio

    Parameters
    ----------
    wealth_df : pd.DataFrame
        The wealth growth of a portfolio.

    Returns
    -------
    Daily_Drawdown : pd.Series
        Series of daily drawdowns.
    Max_Daily_Drawdown : pd.Series
        Series of max drawdowns.
        
    """
    Roll_Max = wealth_df.cummax()                   # finds the wealth accumulated to date
    Daily_Drawdown = 100 * (wealth_df/Roll_Max - 1) # calculates daily drawdown
    Max_Daily_Drawdown = Daily_Drawdown.cummin()    # calculates the maximum drawdown
    
    return Daily_Drawdown, Max_Daily_Drawdown

#%% Defining variables

# Dataframe variables
assets = tickers[:-1]   # asset list
alpha = 0.94            # EWMA smoothing factor

# Portfolio variables
initial_cash = 100      #(£)
min_weight = 0.0        # min weight an asset can hold
max_weight = 1.0        # max weight an asset can hold
objective = 'var'    #objective of optimisation          'var'   or    'sharpe
n_trial = 50            # num attempts to find optimum
Dates = pd.date_range(start='2019-1-1', end='2024-1-1', freq='QS')
Quarters = pd.period_range(start='2019Q1', end='2023Q4', freq='Q')

# Evaluation variables
r = 0.045               # Risk-free interest rate
    
#%% Creating benchmark portfolios

# Calculating DataFrame of returns
Returns_df = Returns(Close).dropna()

# S&P 500 portfolio
sp500_growth = Returns_df['SPY']
sp500_wealth = initial_cash * np.exp(sp500_growth.cumsum())

# Equal weights portfolio
equal_growth = Returns_df[assets].sum(axis=1) / len(assets)
equal_wealth = initial_cash * np.exp(equal_growth.cumsum())

#%% EWMA Portfolio

# EWMA calculated stock drift and variance
ewma_drift = EWMA_Drift(Returns_df[assets], alpha)
ewma_var = EWMA_Var(Returns_df[assets], alpha)

# Establishing equal weight period in 2019Q1
EWMA_growth = Returns_df[assets].loc[:Dates[1]].sum(axis=1) / len(assets)
EWMA_weights = pd.DataFrame(index=Quarters, columns=assets)
EWMA_weights.loc[Quarters[0]] = 1 / len(assets)

for Q in range(1, len(EWMA_weights)):
    # Getting dates in quarter
    start_date = Dates[Q]
    end_date = Dates[Q+1]
    
    # Getting daily returns from assets in the quarter    
    period_returns = Returns_df[assets].loc[start_date:end_date]
    
    # Getting the most recent drift and cov values for rebalancing
    drift = ewma_drift.loc[:Dates[Q+1]].iloc[-1].values
    cov = EWMA_Cov(Returns_df[assets].loc[:Dates[Q+1]], alpha)

    # Finding rebalanced weights
    w = np.round(Optimise_Portfolio(drift, cov, r, min_weight, max_weight, objective, n_trial), 3)
    
    # Storing reblanced weights and updating EWMA_growth
    EWMA_weights.loc[Quarters[Q]] = w
    portfolio_returns = period_returns.dot(w)
    EWMA_growth = pd.concat([EWMA_growth, portfolio_returns])
    
EWMA_wealth = initial_cash * np.exp(EWMA_growth.cumsum())

#%% CAPM Portfolio

# Index DataFrame
Index_df = pd.DataFrame({
    'Drift': EWMA_Drift(Returns_df['SPY'], alpha),
    'Var': EWMA_Var(Returns_df['SPY'], alpha)
})

# Establishing equal weight period in 2019Q1
CAPM_growth = Returns_df[assets].loc[:Dates[1]].sum(axis=1) / len(assets)
CAPM_weights = pd.DataFrame(index=Quarters, columns=assets)
CAPM_weights.loc[Quarters[0]] = 1 / len(assets)

lookback = int(252/12 * 3) # 6 months of data for regression 

for Q in range(1, len(CAPM_weights)):
    # Getting dates in quarter
    start_date = Dates[Q]
    end_date = Dates[Q+1]
    
    # Rolling window starts
    end_idx = Returns_df.index.get_loc(end_date, method='pad')
    start_idx = max(0, end_idx - lookback)
    lookback_start = Returns_df.index[start_idx]
    
    # CAPM time series
    capm_alpha = pd.DataFrame(index=Returns_df.index)
    capm_beta = pd.DataFrame(index=Returns_df.index)
    capm_e_var = pd.DataFrame(index=Returns_df.index)

    for stock in assets:
        capm_results = CAPM_regression_series(
            Returns_df[stock].loc[lookback_start:end_date],
            Returns_df['SPY'].loc[lookback_start:end_date], 
            alpha
        )
        capm_alpha[stock] = capm_results['Alpha']
        capm_beta[stock] = capm_results['Beta']
        capm_e_var[stock] = capm_results['eVar']

    # CAPM calculated stock drift and variance
    capm_drift = CAPM_Drift(capm_alpha, capm_beta, Index_df['Drift'])
    capm_var = CAPM_Var(capm_beta, capm_e_var, Index_df['Var'])
    
    # Getting daily returns from assets in the quarter    
    period_returns = Returns_df[assets].loc[start_date:end_date]
    
    # Getting the most recent drift and cov values for rebalancing
    drift = capm_drift.loc[:Dates[Q+1]].iloc[-1].values
    cov = CAPM_Cov(capm_beta.loc[:Dates[Q+1]], capm_e_var.loc[:Dates[Q+1]], Index_df['Var'].loc[:Dates[Q+1]])

    # Finding rebalanced weights
    w = np.round(Optimise_Portfolio(drift, cov, r, min_weight, max_weight, objective, n_trial), 3)
    
    # Storing reblanced weights and updating EWMA_growth
    CAPM_weights.loc[Quarters[Q]] = w
    portfolio_returns = period_returns.dot(w)
    CAPM_growth = pd.concat([CAPM_growth, portfolio_returns])
    
CAPM_wealth = initial_cash * np.exp(CAPM_growth.cumsum())

#%% Plotting portfolio growths

plt.figure(figsize=(8, 10))
plt.plot(sp500_wealth, label='S&P 500')
plt.plot(equal_wealth, label='Equal weights portfolio')
plt.plot(EWMA_wealth, label='EWMA-optimised portfolio')
plt.plot(CAPM_wealth, label='CAPM-optimised portfolio')
plt.title('Portfolio growths')
plt.ylabel('Wealth, £')
plt.xlabel('Date')
plt.legend()
plt.grid(True)
plt.show()

fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

# Plot CAPM weights
CAPM_weights.astype(float).plot(kind='bar', stacked=True, ax=axes[0])
axes[0].set_title("CAPM Portfolio Weights per Quarter")
axes[0].set_ylabel("Weight")
axes[0].grid(True)
axes[0].legend(loc='lower left')

# Plot EWMA weights
EWMA_weights.astype(float).plot(kind='bar', stacked=True, ax=axes[1])
axes[1].set_title("EWMA Portfolio Weights per Quarter")
axes[1].set_ylabel("Weight")
axes[1].grid(True)
axes[1].legend(loc='lower left')

plt.tight_layout()
plt.show()



#%% Evaluating and plotting portfolio drawdowns

# portfolio daily drawdown, portfolio max daily drawdown
sp500_dd, sp500_mdd = Drawdown(sp500_wealth)
equal_dd, equal_mdd = Drawdown(equal_wealth)
EWMA_dd, EWMA_mdd = Drawdown(EWMA_wealth)
CAPM_dd, CAPM_mdd = Drawdown(CAPM_wealth)

# plotting portfolio drawdowns 
fig, axes = plt.subplots(2, 1, figsize=(10, 10))

# CAPM drawdowns
axes[0].plot(CAPM_dd, color='black')
axes[0].plot(CAPM_mdd, color='red')
axes[0].set_title("CAPM Portfolio Drawdowns")
axes[0].set_xlabel("Date")
axes[0].set_ylabel("Drawdown, %")
axes[0].grid(True)

# EWMA drawdowns
axes[1].plot(EWMA_dd, color='black')
axes[1].plot(EWMA_mdd, color='red')
axes[1].set_title("EWMA Portfolio Drawdowns")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Drawdown, %")
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Creating drawdown DataFrame
drawdown_df = pd.DataFrame(index=['S&P 500', 'Equal Weights', 'CAPM', 'EWMA'], columns=['Max Drawdown', 'Num Drawdown > 10%'])
drawdown_df.loc['S&P 500', 'Max Drawdown'] = sp500_mdd.min()
drawdown_df.loc['S&P 500', 'Num Drawdown > 10%'] = (sp500_dd < -10).sum()
drawdown_df.loc['Equal Weights', 'Max Drawdown'] = equal_mdd.min()
drawdown_df.loc['Equal Weights', 'Num Drawdown > 10%'] = (equal_dd < -10).sum()
drawdown_df.loc['CAPM', 'Max Drawdown'] = CAPM_mdd.min()
drawdown_df.loc['CAPM', 'Num Drawdown > 10%'] = (CAPM_dd < -10).sum()
drawdown_df.loc['EWMA', 'Max Drawdown'] = EWMA_mdd.min()
drawdown_df.loc['EWMA', 'Num Drawdown > 10%'] = (EWMA_dd < -10).sum()

#%% Evaluating annual Sharpe ratios

# calculating annual Sharpe for each portfolio
sp500_Sharpe = Annual_Sharpe(sp500_wealth, r)
equal_Sharpe = Annual_Sharpe(equal_wealth, r)
capm_Sharpe = Annual_Sharpe(CAPM_wealth, r)
ewma_Sharpe = Annual_Sharpe(EWMA_wealth, r)

Sharpe_df = pd.concat([sp500_Sharpe, equal_Sharpe, capm_Sharpe, ewma_Sharpe], axis = 1)
Sharpe_df.columns = ['S&P 500', 'Equal Weights', 'CAPM', 'EWMA']
Sharpe_df = Sharpe_df.round(3)

#%% Evaluating and plotting turnovers

# calculating turnovers for each portfolio
capm_q_turnover, capm_y_turnover = Turnover(CAPM_wealth, CAPM_weights)
ewma_q_turnover, ewma_y_turnover = Turnover(EWMA_wealth, EWMA_weights)

# Create string labels for each quarter (e.g., "2023Q1")
capm_q_turnover.index = capm_q_turnover.index.to_series().astype(str)
ewma_q_turnover.index = ewma_q_turnover.index.to_series().astype(str)

# Bar Plot: Quarterly Turnover
plt.figure(figsize=(10, 5))
x = np.arange(len(capm_q_turnover))  # Numeric x-axis for grouped bars

bar_width = 0.4

plt.bar(x - bar_width/2, capm_q_turnover.values, width=bar_width, label='CAPM', alpha=0.8)
plt.bar(x + bar_width/2, ewma_q_turnover.values, width=bar_width, label='EWMA', alpha=0.8)

# Label setup
plt.xticks(x, capm_q_turnover.index, rotation=60)
plt.title('Quarterly Portfolio Turnover')
plt.xlabel('Quarter')
plt.ylabel('Turnover ($)')
plt.legend()
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()

# creating turnover Dataframe
Turnover_df = pd.DataFrame({
    'CAPM': capm_y_turnover,
    'EWMA': ewma_y_turnover
})

# Add a 'Total' row with the sum of turnovers
Turnover_df.loc['Total'] = Turnover_df.sum()

#%% Plotting Efficient Frontiers (Broken)

# I've tried extensively to get this to plot but the plots are very weirdly shaped and don't work well. I've left my code here but it doesn't work well.

#def Efficient_Frontier(drift, cov, r, n, n_trial):
#    """
#    Finds the Efficient Frontier of a portfolio  
#
#    Parameters
#    ----------
#    drift : np.ndarray
#        Array of expected asset returns.
#    cov : np.ndarray
#        Covariance matrix of assets.
#    r : float
#        Risk-free interest rate.
#    n : int
#        Number of points along frontier (resolution).
 #   n : int
#        Number of trials to find the global optimal
#
 #   Returns
#    -------
#    frontier : pd.DataFrame
#        DataFrame of volatility and expected returns which plot the Efficient Frontier.
#
#    """
#    N = len(drift)                                                       # num assets
#    initial_weights = np.ones(N) / N                                     # initial guess
#    bounds = [(0, 1)]*N                                                  # long only condition on w 
#    weight_constraint = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}   # sum of w must equal 1
#   
#    # findingg max possible rage
#    res_min = minimize(lambda w: np.dot(w, drift),
#                       initial_weights,
#                       bounds=bounds,
#                       constraints=[weight_constraint])
#    min_return = res_min.fun if res_min.success else np.min(drift)
#
#    res_max = minimize(lambda w: -np.dot(w, drift),
#                       initial_weights,
#                       bounds=bounds,
#                       constraints=[weight_constraint])
#    max_return = -res_max.fun if res_max.success else np.max(drift)
#    
#    expected_returns = np.linspace(min_return, max_return, n)    
#    frontier = []                                               # efficient frontier co-ordinate storage  
#    
#    
#    for target in expected_returns:
#        # keeping track of best portfolio
#        best_w = None
#        low_var = np.inf
#        
#        for n in range(n_trial):
#            
#            # generating random guess that sums to 1
#            w0 = np.random.uniform(0, 1, size=N)
#            w0 /= np.sum(w0)
#        
#            # setting contraints
#            constraints = [
#                weight_constraint, 
#                {'type': 'eq', 'fun': lambda w, target=target: np.dot(w, drift) - target}   # actual portfolio return must equal fixed portfolio return
#            ]
#                
#            # minimize(target function (variance), variable (weight), bounds, constraints)
#            opt_weights = minimize(lambda w: w @ cov @ w, w0, method='SLSQP', bounds=bounds, constraints=constraints)
#                
#            if opt_weights.success:
#                w = opt_weights.x
#                var = opt_weights.fun
#                if var < low_var:
#                    low_var = var
#                    best_w = w
#                    
#        if best_w is not None: 
#            mu = best_w @ drift                         # calculating expected return at the point
#            sigma = np.sqrt(best_w @ cov @ best_w)      # calculating volatility at point
#            sharpe = (mu - r) / sigma if sigma != 0 else np.nan
#            frontier.append((sigma, mu, sharpe, w))                                       # adding coordinate to storage
#    df = pd.DataFrame(frontier, columns=['Volatility', 'Returns', 'Sharpe ratio', 'Weights'])
#    df['Volatility'] = pd.to_numeric(df['Volatility'], errors='coerce')
#    df['Returns'] = pd.to_numeric(df['Returns'], errors='coerce')
#    df['Sharpe'] = pd.to_numeric(df['Sharpe'], errors='coerce') 
#    return df

#def Plot_Eff_Frontier(frontier_df, drift, cov, model, objective):
#    """
#    Function for plotting the efficient frontier along with individual assets and optimal portfolio.
#
#    Parameters
#    ----------
#    frontier_df : pd.DataFrame
#        Output from Efficient_Frontier().
#    drift : np.ndarray
#        Expected returns of the assets.
#    cov : np.ndarray
#        Covariance matrix of the assets.
#    model : str
#        CAPM or EWMA.
#    objective : str (sharpe / var)
#        Max Sharpe or Min Var
#    """
#    # Individual assets stats
#    asset_vols = np.sqrt(np.diag(cov))
#    asset_mu = drift
#    
#    # Optimal portfolio
#    if objective == 'sharpe':
#        optimal_idk = frontier_df['Sharpe'].idxmax()
#    elif objective == 'var':
#        optimal_idk = frontier_df['Volatility'].idxmin()
#    optimal_row = frontier_df.loc[optimal_idk]
#    
#    plt.figure(figsize=(10,6))
#    plt.plot(frontier_df['Volatility'], frontier_df['Returns'], label='Efficient Frontier')
#    plt.scatter(asset_vols, asset_mu, color='black', label='Assets')
#    plt.scatter(optimal_row['Volatility'], optimal_row['Returns'], color='red', label='Optimal Portfolio')
#    
#    for i, (x, y) in enumerate(zip(asset_vols, asset_mu)):
#        plt.annotate(assets[i], (x, y), textcoords="offset points", xytext=(5,5), ha='left')
#
#    plt.title(f'Efficient Frontier - {model}')
#    plt.xlabel('Volatility')
#    plt.ylabel('Expected Return')
#    plt.legend()
#    plt.grid(True)
#    plt.tight_layout()
#    plt.show()
