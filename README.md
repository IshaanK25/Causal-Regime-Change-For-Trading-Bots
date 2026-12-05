# Causal Regime Change for Trading Bots

A Python toolkit for stress-testing trading bots that take a market-regime signal (bull, bear, calm or crisis) as one of their inputs. Hand it a bot and it answers two practical questions:

- **Does the bot listen?** The regime input is changed bar by bar, and the toolkit records whether the position moves the way it should.
- **Is the signal honest?** The toolkit tests whether the regime probabilities for a bar could have been known at that bar, or whether later prices crept in.

The repository also holds every script and saved run from our study of regime-aware agents on BTC, ETH, gold and S&P 500 data, so each number can be rebuilt.

> Research code. It reads public price data and never places an order. Nothing here is investment advice.

## Installation

You need Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/VaradDurge/Causal-Regime-Change-For-Trading-Bots.git
cd Causal-Regime-Change-For-Trading-Bots
uv sync
```

`uv sync` installs the exact versions pinned in `uv.lock`. Training uses the CPU by default. The policy network is only 64x64, and on the laptop GPU we tried, a training run took about twice as long as on the CPU.

## Quick tour

```bash
# label BTC/USDT 4h candles and audit a hand-written probe policy (no training)
uv run python -m crta.pipeline --probe

# the same on generated prices, with no download
uv run python -m crta.pipeline --probe --synthetic

# train the two PPO agents (with and without the regime input) and audit both
uv run python -m crta.pipeline

# open the console
uv run streamlit run src/crta/demo.py
```

The pipeline downloads candles from Binance with `ccxt` and keeps them in `data/raw/`. When the download fails it falls back to a synthetic price path and prints a line saying so. `--timesteps N` sets the PPO training budget (8,192 steps by default).

Every run writes `outputs/run/bars.parquet` and `outputs/run/summary.json`, plus four images in `outputs/figures/`:

| Image | What it shows |
|---|---|
| `regime_ribbon.png` | price with the regime label drawn underneath |
| `equity.png` | out-of-fold wealth of the audited policy (both PPO agents after training) and of buy-and-hold |
| `sensitivity.png` | the position as the crisis probability is dialled from 0 to 1 |
| `audit_card.png` | the three verdicts for a single bar |

The console opens the latest run and builds a probe run first if there is none. On any bar you can change what the agent is told with **Tell the agent the regime is** or the **Crisis probability** slider and watch the position respond. **Export figures** saves the four images.

## Testing your own bot

A bot is a Python file in `bots/` with a single function:

```python
def act(features, regime, position):
    # features: log_ret, vol_20, trend, rsi, macd for this bar, built from data up to this bar
    # regime:   four probabilities, in the order bull/bear/calm/crisis (the audit replaces these)
    # position: what you returned on the previous bar (0 on the first bar)
    return 0.0  # the next position, from -1 (fully short) to +1 (fully long)
```

Copy `bots/example.py` to start. It is a fixed linear rule on the regime probabilities, so its verdicts are known in advance. Score a bot from the command line:

```bash
uv run python -m crta.plug bots/example.py
```

This prints the share of bars that pass all three tests and a Sharpe ratio with its bootstrap interval. It needs a saved run, so run the pipeline once first. In the console, pick the file under **Bot under test** and press **Score this bot on every bar**. Nothing is retrained. A `.zip` written by this repository's own PPO trainer loads the same way. A model that expects a different input vector should be loaded inside `act()`, which then builds the vector the model wants.

## How a bar is scored

`src/crta/verify.py` tests a frozen policy one bar at a time. A bar passes only when all three tests pass.

| Test | What gets changed | Pass rule |
|---|---|---|
| Ablation | every regime probability set to zero | the position shifts by 0.15 or more |
| Counterfactual | the regime forced to crisis, then to bull (skipped if the bar is already there) | forcing crisis cuts the position by 0.10 or more, and forcing bull lifts it by 0.10 or more |
| Sensitivity | the crisis probability stepped from 0 to 1 in 11 even steps | the position goes up at most once along the way |

The study scripts use later versions of these tests. `audit_many_v2` takes the forced regimes from probability vectors the labeller really produced, instead of one-hot vectors. `audit_many_v3` also ablates to the average training-fold vector instead of zeros, and fixes the risk order of the regimes in advance.

### Guards against look-ahead

- Regime probabilities are filtered: the probability for a bar uses candles up to and including that bar. `LEGACY_V1` and `LEGACY_V2` in `crta.regime` rebuild the labels of the first pipeline, which smoothed within each window. They are kept only for leakage audits and reproductions.
- `crta.leakage` holds the delay test. Feeding the regime input one or more bars late should cost a real-time signal very little. If a short delay wipes out the gain, the input was very likely computed from later prices.
- Unit tests recompute features on a cut-off price history and require them to equal the full-history values on the shared rows, and they check that the labellers ignore rows added after the bar being labelled.

## Rebuilding the study

`paper/scripts/reproduce.py` runs every study script in dependency order:

```bash
uv run python paper/scripts/reproduce.py --list            # print every step
uv run python paper/scripts/reproduce.py tables --check    # rebuild tables from the saved runs, no training
uv run python paper/scripts/reproduce.py full --jobs 6     # retrain everything; takes days of CPU time
uv run python paper/scripts/reproduce.py tables --only risk
```

We ran the studies on Windows, where PyPI's PyTorch is the CPU build, from a second environment made with `UV_PROJECT_ENVIRONMENT=.venv-cpu uv sync --frozen` and called as `.venv-cpu/Scripts/python`. A CUDA build of PyTorch loads about 1.5 GB of GPU libraries into every worker process, so keep parallel runs on a CPU build.

- `tables` reads the committed bars, labels and model weights. With `--check` it ends with a list of result files that no longer match git. An empty list means the committed results were reproduced.
- `full` retrains everything. Each step skips jobs whose output already exists, so a stopped run can simply be restarted. Delete a folder under `paper/results/` to make that part run again.
- Gold and S&P 500 prices are not in the repository, because Yahoo Finance does not allow redistribution. Fetch them once before the `gold`, `spx`, `gld`, `risk` or `sensitivity` steps:

```bash
uv run --no-project --with yfinance --with pyarrow python paper/scripts/fetch_markets.py
```

The download is compared with the row counts, dates and checksums in `paper/results/markets/manifest.json`, since Yahoo sometimes revises old prices. PPO training is deterministic on the CPU: retraining the 45 jobs of the chosen daily cell gave back the saved positions bit for bit (`paper/results/daily/models_check.json`).

| `--only` | Script | What it covers |
|---|---|---|
| `synthetic` | `synthetic_study.py` | a generated market in which the regime sets the next return, with labels and agents on it |
| `btc` | `causal_4h.py`, `leakage_audit.py`, `label_quality.py` | BTC/USDT at 4h: labels, PPO pairs, the delay test on the first 4h run, label accuracy against hindsight dating |
| `position` | `position_study.py` | long/flat PPO and the mean-variance agent at 4h |
| `daily` | `daily_study.py` | a grid of daily long/flat PPO agents on BTC |
| `labellers` | `labeller_study.py` | the HMM against a statistical jump model or Wasserstein k-means |
| `timing` | `timing_study.py` | labels that arrive late against labels that arrive on time with errors |
| `toolkit` | `toolkit_checks.py` | tests of the audit itself: planted leaks, delay profiles, threshold scaling |
| `eth` | `eth_study.py` | the 4h study on ETH/USDT |
| `gold`, `spx`, `gld` | `daily_market_study.py` | daily bars for gold futures, S&P 500 and the GLD fund |
| `risk` | `risk_study.py` | scaling positions down by the regime probabilities, judged by CVaR |
| `sensitivity` | `sensitivity_study.py` | reruns that each change a single setting: costs, risk aversion, number of regimes, refit stride or drawdown window |

Scripts from earlier rounds stay in the same folder for reference. `reproduce.py` does not run them.

- `timeframe_study.py`, `run_experiment.py`, `run_grid.py`: 15-minute and 1-hour PPO pairs on BTC and ETH, the multi-seed runner and the validation grid behind `configs/`.
- `rerun_4h.py`, `native_filtered.py`, `live_study.py`, `run_pipeline.py`: 4h reruns, reruns with filtered probabilities, simulated trading on recent Binance candles, and the pipeline run.
- `mean_variance_study.py`, `discrete_mv_study.py`, `action_mode_study.py`, `saturation_diagnostic.py`: screens of rewards and action heads.
- `bound_aware_audit.py`, `predictability_study.py`, `label_alternatives.py`, `label_selection.py`, `label_table.py`, `tracker_diagnostics.py`, `tracker_one_to_one.py`, `analyze_run.py`: diagnostics.
- `fig_live.py`, `fig_run.py`, `fig_tracker.py`, `v2_outputs.py`, `style.py`: figure and table helpers.

`CHANGELOG.md` records what changed between rounds and why.

## Repository map

```text
src/crta/          the library
bots/              drop-in bots for the console and crta.plug
configs/           PPO recipes: default.yaml, v2.yaml (extra options), final.yaml (chosen on validation data)
paper/scripts/     study scripts and reproduce.py
paper/results/     saved runs: candles, labels, model weights and tables
results/           copies of some summary tables and diagnostics
outputs/figures/   images written by the pipeline
assets/fonts/      fonts for the console and the images
tests/             pytest suite
SPEC.md            the original project plan
reading_list.md    background reading
```

| Module in `src/crta` | Role |
|---|---|
| `data.py` | Binance download and cache, causal features, coarser candles from finer ones |
| `regime.py` | walk-forward 4-state Gaussian HMM whose states keep their names across refits (matched by Wasserstein distance) |
| `kstate.py`, `jump.py`, `wkmeans.py` | other labellers: a K-state HMM, a statistical jump model, Wasserstein k-means |
| `dating.py` | hindsight 20% bull/bear dating, the reference for label accuracy |
| `synthetic.py` | the generated market |
| `agent.py` | Gymnasium trading environment and the PPO trainer shared by both agents |
| `structured.py` | a mean-variance position on a learned expected return |
| `daily.py`, `policies.py` | the daily long/flat task and its policy heads |
| `baselines.py` | buy-and-hold, 2/4/8-week momentum and a regime rule |
| `verify.py` | the three tests |
| `leakage.py`, `timing.py` | the delay test; label lateness and label noise |
| `eval.py`, `stats.py`, `select.py` | walk-forward splits, block-bootstrap intervals, the deflated Sharpe ratio, selection on validation data only |
| `predictability.py`, `report.py` | how well the inputs forecast the next return; label statistics |
| `faithful.py` | a PPO variant with a faithfulness penalty, switched off in the shipped configs |
| `config.py` | experiment flags read from YAML |
| `pipeline.py`, `plots.py` | the end-to-end run and its images |
| `plug.py`, `demo.py` | the bot loader and the Streamlit console |

## Tests

```bash
uv run pytest -q
```

GitHub Actions runs the suite on Windows with the locked environment on every pull request and every push to `master` (`.github/workflows/tests.yml`). The suite includes known answers for the audit: the probe policy passes, a policy that ignores the regime fails ablation, and a policy that reacts backwards fails the counterfactual.

## Data and licences

- **Crypto (BTC/USDT, ETH/USDT):** candles from Binance's public API. They and every file built from them under `paper/results/` are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), following the [Binance Vision Dataset Terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf). Use is limited to non-commercial research and teaching, Binance must be credited, and derived work must carry the same licence. Binance has not sponsored, endorsed or approved this project. Full notice: [`paper/results/DATA_LICENSE.md`](paper/results/DATA_LICENSE.md).
- **Gold (`GC=F`, `GLD`) and S&P 500 (`^GSPC`):** daily candles from Yahoo Finance. They are not included; `fetch_markets.py` downloads them (see above).
- **Synthetic prices** are generated by `src/crta/synthetic.py` and contain no exchange data.

## Citation

A paper based on this code has been accepted for publication. Citation details will be added here once it is published.
