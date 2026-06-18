# Interest-Rate, FX & Multi-Asset Swap Pricing Platform

[![Live demo](https://img.shields.io/badge/live%20demo-streamlit-FF4B4B?logo=streamlit)](https://multi-asset-swap-pricing-platform-we2vbgkirfdom3eq5zrkyu.streamlit.app/)
[![CI](https://github.com/noamsamama/multi-asset-swap-pricing-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/noamsamama/multi-asset-swap-pricing-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit)
![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy)

Pricing platform for **13 swap structures across 6 asset classes**, built on real market curve data (OIS, EURIBOR, SOFR, inflation, default probabilities, commodity futures) with an interactive Streamlit interface for parameter input, cash-flow visualization, and curve plotting.

Each pricer implements the standard methodology for its instrument: curve loading and linear interpolation, leg projection, OIS discounting, and par-rate solving.


> 🔗 **Live demo:** https://multi-asset-swap-pricing-platform-we2vbgkirfdom3eq5zrkyu.streamlit.app/

## Instruments covered

| Asset class | Instruments | Pricing inputs |
|---|---|---|
| **Rates** | Interest Rate Swap (IRS), Overnight Index Swap (OIS), Basis Swap (3M/6M), Interest Rate Volatility Swap | OIS EUR, EURIBOR 3M/6M, realized volatility |
| **FX** | FX Swap, Quanto Swap | EUR/USD spot and 3M forward, OIS EUR/USD |
| **Inflation** | Year-on-Year Inflation Swap | OIS EUR, annual inflation curve |
| **Equity** | Total Return Swap (TRS), Single-Stock Dividend Swap | Forward prices, expected dividends, OIS discounting |
| **Credit** | Credit Default Swap (CDS), Loan CDS | Default probability curves (IG/HY baskets, syndicated loans) |
| **Commodities** | Commodity Swaps (gas, oil, metals, agri, power, EU ETS) | NYMEX, LME, EEX futures curves |

## How it works

```
ressources/futurs/*.csv ──► curve loading + linear interpolation
                                │
                                ▼
                    leg projection (fixed / floating / asset)
                                │
                                ▼
                    OIS discounting ──► NPV, par rate, cash-flow table
                                │
                                ▼
                    Streamlit UI: parameters, results, curve charts
```

- `streamlit_app.py` auto-discovers every pricer in `swaps/` at runtime: adding a new swap type only requires dropping a new module exposing a `run()` function.
- `ressources/update_curves.py` refreshes all futures curves (6-month horizon) and sorts them by asset class.
- Market data snapshots ship in `ressources/futurs/` so the app runs out of the box, offline.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the local URL Streamlit prints, pick a swap type, set notional / dates / frequency, and read the NPV, par rate, leg cash flows and the underlying curves.

## Project layout

```text
├── streamlit_app.py          # UI + dynamic pricer discovery
├── swaps/                    # one module per instrument (13 pricers)
├── ressources/
│   ├── update_curves.py      # market data refresh script
│   └── futurs/               # curve snapshots by asset class
└── requirements.txt
```

## Background

Built as a two-person 4th-year engineering project. Educational implementation: pricers use simplified market conventions (linear interpolation, single-curve discounting per currency) and are not intended for production use.

## License

MIT
