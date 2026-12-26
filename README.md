

\# Nexi | Equity Research \& Technical Analysis



\### TITOLI DEL GIORNO

\*Borsa · Società · Mercati\*



\## Project Overview



A quantitative equity research project focused on Nexi S.p.A. (NEXI.MI), combining historical performance analysis, financial risk modelling, technical analysis and systematic trading strategies.



The project is developed using Python and documented through a LaTeX research report.



\*\*Research period:\*\* April 2019 – December 2026



\## Research Report



\[Read the full equity research report (PDF)](report/main.pdf)



!\[Nexi Equity Research](report/cover.png)



\## Research Universe



| Instrument | Ticker | Role |

|---|---|---|

| Nexi | NEXI.MI | Primary asset |

| FTSE MIB | FTSEMIB.MI | Market benchmark |

| Adyen | ADYEN.AS | Peer comparison |

| Worldline | WLN.PA | Peer comparison |



\## Research Methodology



\- Data collection, validation and preprocessing

\- Historical performance and descriptive statistics

\- Risk-adjusted performance

\- Value at Risk and Expected Shortfall

\- Volatility modelling

\- Technical indicators

\- Price action and support/resistance levels

\- Volume and liquidity analysis

\- Relative strength and market correlation

\- Systematic trading strategies

\- Out-of-sample backtesting

\- Transaction cost sensitivity

\- Market outlook and risk-reward scenarios



\## Trading Strategies



\- Buy and Hold

\- SMA Crossover

\- SMA 200 Trend Following

\- RSI Mean Reversion

\- Donchian Breakout

\- Volume Breakout



The backtesting framework incorporates transaction costs, next-session execution and out-of-sample performance evaluation.



\## Selected Research Figures



\### Historical Performance



!\[Historical Performance](report/figures/01\_nexi\_historical\_price.png)



\### Historical Drawdowns



!\[Drawdowns](report/figures/05\_historical\_drawdowns.png)



\### Strategy Backtesting



!\[Backtesting](outputs/figures/nexi\_backtest\_equity\_curves.png)



\### Out-of-Sample Performance



!\[Out of Sample](outputs/figures/nexi\_backtest\_out\_of\_sample.png)



\## Project Structure



&#x20;   Nexi-Equity-Research/

&#x20;   ├── src/

&#x20;   ├── outputs/

&#x20;   │   ├── figures/

&#x20;   │   └── tables/

&#x20;   ├── report/

&#x20;   │   ├── main.tex

&#x20;   │   └── main.pdf

&#x20;   ├── requirements.txt

&#x20;   ├── .gitignore

&#x20;   └── README.md



\## Technologies



Python, pandas, NumPy, SciPy, statsmodels, ARCH, Matplotlib, mplfinance, yfinance, LaTeX and Git.



\## Reproducibility



Clone the repository:



&#x20;   git clone https://github.com/raazsecret10/Nexi-Equity-Research.git

&#x20;   cd Nexi-Equity-Research



Create a virtual environment and install the dependencies:



&#x20;   python -m venv .venv

&#x20;   .venv\\Scripts\\activate

&#x20;   python -m pip install -r requirements.txt



Run the data collection script:



&#x20;   python src/01\_data\_collection.py



Subsequent scripts cover data preprocessing, statistical analysis, risk modelling, technical analysis and strategy backtesting.



\## Data Source



Historical market data is obtained through Yahoo Finance using yfinance.



Raw and processed market datasets are excluded from the repository pending redistribution permission.



\## Disclaimer



This project is intended for educational and research purposes only. It does not constitute investment advice or a recommendation to buy or sell financial instruments.



\---



\*\*TITOLI DEL GIORNO\*\*



\*Borsa · Società · Mercati\*



