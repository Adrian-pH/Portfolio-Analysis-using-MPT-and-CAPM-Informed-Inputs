# Description

In this study, I benchmarked CAPM-infromed and EWMA-informed portfolio optimisation models with quarterly rebalancing using MPT against the S&P 500 and an equal weights portfolio from 2019-2023.
I also compared two different optimisation objectives: Sharpe ratio maximmisation and variance minimisaton. 
Performance was evaluated on cumulative growth, drawdown frequency and severity, turnovers and  annual Sharpe ratios.

##Features
- CAPM-infromed inputs for MPT
- EWMA-infromed inputs for MPT
- MPT portfolio optimisation with optional objective specification
- Plots of portfolio growth, asset allocation, drawdowns and quarterly turnonver.
- A pdf sharing and summarizing my findings of the study

##Dependencies
- Install a python environment
- Install; datetime, matplotlib, numpy, pandas, statsmodels.api, yfinance and scipy libraries