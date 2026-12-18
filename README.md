# Murphy Signals

A daily long-entry scanner built on the methods in John J. Murphy's *Technical Analysis of the Financial Markets*, with a static website that refreshes itself every weekday after the US close.

## How it updates daily
`.github/workflows/daily.yml` runs Mon–Fri at 22:30 UTC. It downloads about 2 years of daily prices (yfinance), runs `scripts/engine.py`, writes `site/data/signals.json`, and publishes `site/` to GitHub Pages.

## Set it up (about 5 minutes)
1. Create a GitHub repo and push this folder.
2. Repo **Settings → Pages → Source: GitHub Actions**.
3. **Actions → Daily signals → Run workflow** once. Your site URL appears in the run summary.

## Run locally
```
pip install -r requirements.txt
python scripts/build_signals.py          # live data
python scripts/build_signals.py --demo   # synthetic data, layout testing only
cd site && python -m http.server 8000    # open http://localhost:8000
```

## Customise
- Edit `UNIVERSE` in `scripts/build_signals.py` to change tickers.
- Rules, thresholds and scoring weights live in `scripts/engine.py` (`analyse`).

## Disclaimer
Educational use only; not investment advice. Mechanical signals fail often. Backtest before risking money.
