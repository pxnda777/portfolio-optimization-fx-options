# IEDA 4000H — FX Option Portfolio Risk-Management Study

Constructing an FX option portfolio and studying the risk-management effect of the
dependency-matrix penalty **α** from *Portfolio Optimisation with European Options*
(Chan, Huckle, Jacquier & Muguruza, 2026).

The project:
- prices a monthly buy-and-hold portfolio of 18 OTM FX options across 6 pairs,
- estimates the dependency matrix **Λ** (copula-based: Frank / Gumbel / Clayton,
  semi-parametric MLE + L2 selection) and expected returns E[R] on a rolling (or
  frozen) window,
- solves `min_w −w′E[R] + α·w′Λw` (plus a robust **κ‖w‖₂** variant and a
  **mean-CVaR** variant) with `0 ≤ w ≤ 0.25`, `w′1 = 1`,
- reports Sharpe, CRRA, skew/kurtosis, CVaR5, max drawdown, effective positions,
  and bootstrap confidence intervals,
- auto-generates an interactive **HTML report** after every run.

---

## Repository layout

```
fxopt/                        # core engine
  backtest.py                 # monthly backtest (FxOptionBacktest)
  run_backtest.py             # main runner (also writes report.html)
  report_html.py              # interactive HTML report generator
  dependency.py               # closed-form dependency matrix Λ
  copulas.py                  # Frank / Gumbel / Clayton copulas
  optimizer.py                # α-QP SLSQP optimiser
  fx_pricing.py               # option pricing from smile nodes
  loader.py                   # Bloomberg/CSV loading + cleaning
  synthetic.py                # synthetic data generator
  convert_bloomberg.py        # raw Bloomberg pull converter
  test_verify.py              # verification tests
  data/
    fx_real/                  # real daily data (6 FX pairs + rf)
    fx_synthetic/             # synthetic data for smoke tests
Testing/                      # experiment runners (source)
  run_frozen_backtest.py      # frozen 2020–2024 → 2025–2026 OOS test
  run_robust_backtest.py      # robust κ-sweep
  run_model_selection.py      # mean-CVaR vs robust, honest model selection
```

---

## How to run

```bash
# smoke test on synthetic data (fast)
python3 fxopt/run_backtest.py --mode synthetic --out-dir outputs_smoke

# main study on real data
python3 fxopt/run_backtest.py --mode real \
    --data-dir fxopt/data/fx_real --out-dir outputs

# alpha sweep (short / long windows)
python3 fxopt/run_backtest.py --mode real --data-dir fxopt/data/fx_real \
    --out-dir outputs_short --test-start 2025-01-01 --test-end 2026-11-13 \
    --alphas 0,0.5,1,2,3,5,8,10,15,20,30,50

# HTML report for any output directory (or auto-generated at the end of a run)
python3 fxopt/report_html.py --out-dir outputs

# out-of-sample / robustness experiments (from the project root)
python3 Testing/run_frozen_backtest.py      # frozen 2020-2024 -> 2025-2026
python3 Testing/run_robust_backtest.py      # robust optimisation sweep
python3 Testing/run_model_selection.py      # mean-CVaR vs robust + selection
```

Each runner writes its own `summary.json` (or `summary_*.json`), weight CSVs,
dependency-matrix samples, charts, and (for the main runner) `report.html`.

---

## Data caveats (as in the study)

- Vol smile is flat: Bloomberg standalone 25D/10D RR/BF tickers returned identical
  junk and were zeroed.
- 1M forwards approximated via CIP (`F ≈ S·e^{rf·T}`); single USD risk-free rate
  for all pairs.
- No transaction costs or bid/ask spreads.
- Option sleeve returns are lottery-like (most months expire worthless, rare
  jackpot months dominate) — report bootstrap CIs, treat point estimates as
  descriptive.

## Data

The `fxopt/data/fx_synthetic/` CSVs are a lawful, shareable example and run the
full workflow end to end.

Real FX data (`fxopt/data/fx_real/`) is **not** redistributed due to provider
licensing. To reproduce with real data: obtain the series from the licensed
provider, save CSVs with the same schema/filenames into `fxopt/data/fx_real/`,
then run `python fxopt/run_backtest.py`.

## Limitations

- Results in `Execution Evidence/` were produced with [synthetic / licensed] data;
  see `outputs/summary.json` for the run configuration.


---

## Credits / acknowledgements

- Reference paper: *Portfolio Optimisation with European Options* — Chan, Huckle,
  Jacquier & Muguruza (2026), DOI: 10.3934/fmf.2026007.
- This project was developed with the JiuwenSwarm agent platform.
  openJiuwen / JiuwenSwarm: https://github.com/openJiuwen-ai/jiuwenswarm
