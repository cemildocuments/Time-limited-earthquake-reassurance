# Time limits on earthquake reassurance

Reproducible numerical experiments for sequential earthquake exceedance-probability bounds under a stated limit on upward drift. The repository contains fixed catalogue inputs, simulation generators, statistical methods, complete numerical results, mathematical checks and an automated reproduction comparison.

## Reproduce the results

Use Python 3.12 and the pinned numerical dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --backend cpu --workers 8
```

The runner verifies the archived file checksums, runs twelve mathematical and numerical tests, executes the primary and expanded experiments and compares the fresh outputs against `results/`. It writes a fresh run to `reproduced/`, including `verification.json`. A successful report has `"passed": true`. The primary experiment comprises 120,000 trajectories with 16,384 observed events each, plus the ten events needed to score the final forecast. On the recorded M3 Pro environment, the full calculation takes a few minutes and uses batches of 250 trajectories. No network access is needed after installing dependencies.

The optional Apple Metal backend performs the main simulation's integer decision comparisons on the GPU:

```bash
python -m pip install -r requirements-mps.txt
python run.py --backend mps --workers 8 --output reproduced-mps
```

CPU and Metal use the same random streams and double-precision CPU bounds. The primary simulation's saved per-trajectory metrics and aggregate summaries were reproduced exactly between these backends. Field likelihood fits use eight CPU processes by default; `--workers` adjusts that number. Thread limits keep each process from allocating another pool of numerical-library threads. `environment.json` records the tested Python, platform and package versions.

## Experiments

1. **Main simulation:** twelve scenarios with 10,000 independent trajectories each. Eight preserve the primary drift and observation assumptions; four examine abrupt change, erased labels, magnitude bias and a conservative magnitude guard. Comparison methods include empirical and Gutenberg–Richter point forecasts, pointwise exact binomial intervals, a Bonferroni scan, stationary confidence sequences and drift-aware confidence sequences. Alternative drift and confidence-error settings use paired observations.
2. **Historical replay:** all 15 processed catalogue slices, at three fixed magnitude offsets and four drift allowances. Parametric comparisons fit binned Gutenberg–Richter and tapered distributions and a BIC-weighted average. The analysis preserves source magnitude scales and cutoffs. Related slices may contain overlapping events.
3. **Best-case feasibility:** exact bounds with zero target exceedances, the optimal historical window on the prescribed grid and critical drift values for different forecast horizons.
4. **Stale evidence:** a secondary replay of the ramp, feedback and abrupt-change simulation streams at six evidence ages. It compares cached decisions with age-adjusted certificates.

5. **Independent operating-curve comparison:** 2,000 calibration and 3,000 test trajectories for each of eight scenarios. Each method receives one fixed cutoff calibrated against the known synthetic probabilities. The test set evaluates false reassurance and useful issuance separately. Never-issue and known-truth decisions provide interpretive reference points.
6. **Changing b values:** six Gutenberg–Richter processes, with floors 0.8, 1.2 and 1.6 and decline durations 2,048 and 8,192 events, each simulated 3,000 times. These compare a physically interpreted conditional drift bound with fixed and stationary assumptions. The expanded experiments bring the independent simulation total to 178,000 trajectories.
7. **Consecutive-block retrospective evaluation:** forecasts every ten selected events, with all following complete ten-event blocks scored. The six-site summary selects the largest released slice per location by sample count. Proper scores evaluate rolling GR, tapered, BIC-averaged, empirical and fixed-prefix GR point forecasts. Confidence bounds are assessed through issuance and subsequent outcome counts. Within-site circular-block resampling describes paired Brier-score variability.
8. **Prefix drift diagnostics:** four 256-event blocks in the first 1,024 events estimate point and uncertainty-expanded block-scale changes. The settings are frozen before later forecast evaluation. These diagnostics are not guarantees on future event-by-event changes.

`revision_config.json` fixes the expanded design, random streams and the documented amendment to consecutive outcome-block evaluation. New calibration, test and b-value experiments use disjoint PCG64 SeedSequence streams beginning with 20261130 and stage identifiers 9101, 9102 and 9201. New simulations and catalogue evaluation use the requested CPU worker count.

The primary settings are confidence error 0.05, next-ten-event probability tolerance 0.10, upward drift 0.000002 per catalogue event, window lengths 256–8,192, 64 candidate starts and 24 exponential parameters. Historical replay divides the confidence-error budget equally across its three magnitude targets. The numerical drift allowance is an assumed envelope; the historical replay does not estimate or validate it.

`config.json` is the fixed reproduction configuration. Scenario formulas and evaluation conventions are implemented in `src/simulations.py`. The scenario order and batch size determine the random streams and are held fixed. NumPy PCG64 uses SeedSequence entropy `[20260924, scenario_index, 7001]`. Pilot seeds 1923 and 2–5 are disjoint from these streams. The stale-evidence calculation reuses the corresponding primary streams rather than creating independent replications.

## Repository contents

| Path | Contents |
|---|---|
| `run.py` | Complete reproduction and comparison command |
| `config.json` | Primary experimental settings |
| `revision_config.json` | Expanded experiment settings and design amendment |
| `src/certificates.py` | Historical bounds, drift transfer, horizons and expiry ages |
| `src/simulations.py` | Seeded magnitude generators and paired method comparisons |
| `src/field_replay.py` | Catalogue replay and binned likelihood fits |
| `src/revision_experiments.py` | Independent calibration/test and changing-b experiments |
| `src/catalogue_validation.py` | Consecutive outcome scoring and prefix-only diagnostics |
| `src/feasibility.py` | Zero-exceedance resolution calculations |
| `src/stale_replay.py` | Age-adjusted and cached-statement comparisons |
| `src/verify.py` | Numerical comparison with reference outputs |
| `tests/test_validity.py` | Six primary mathematical and numerical checks |
| `tests/test_revision.py` | Six checks for drift mapping, scores and chronological evaluation |
| `data/catalogues/` | Fixed processed magnitude arrays |
| `data/catalogue_metadata.json` | Magnitude cutoffs, counts and input hashes |
| `data/source_provenance.json` | Original source identifiers and transformations |
| `data/ATTRIBUTION.md` | Source attribution and catalogue licence terms |
| `results/` | Complete reference results and run metadata |
| `checksums.json` | SHA-256 integrity manifest |
| `environment.json` | Tested software and hardware environment |
| `LICENSE` | MIT terms for the original software and documentation |

## Output definitions

`simulation_summary.json` contains one record per scenario and method. `false_probability` is the proportion of independent trajectories containing at least one statement whose true conditional future probability exceeds the tolerance. `false_ci` is its two-sided 95% Wilson interval. `certificate_fraction` is the mean fraction of checkpoints certified. `false_fraction` is the mean fraction with a false statement. `safe_certificate_fraction` is the mean fraction of below-limit checkpoints certified; in the two entirely unsafe stationary scenarios its stored zero is a computational sentinel for an undefined quantity. `certificate_se` is the standard error across trajectory-level certificate fractions.

`paths_CASE.npz` stores a 10,000-by-4 array for each method, with columns: any false certificate, certificate fraction, false-statement fraction, and below-limit certificate fraction. `trace_CASE.npz` stores the first generated trajectory, true future risks, checkpoint indices and all method decisions. Trace selection follows generation order.

`field_summary.json` records counts for every slice, target and drift. `field_CATALOGUE.npz` stores fitted parameters, model probabilities and chronological confidence traces. Arrays named `expiry` or `max_expiry` denote the **certified horizon**, in future events. Arrays named `lifetime` denote the **expiry age of evidence** for the fixed ten-event forecast. A lifetime of −1 means no admissible statement at age zero; −2 means an unlimited age under the zero-drift assumption. These are distinct quantities. Parametric `model_gr`, `model_tgr` and `model_bic` arrays contain single-event exceedance probabilities; the corresponding ten-event point forecast is `1 - (1 - p)**10`. A realised earthquake in a certified block does not identify a false probability statement, because the field's true conditional probability is unobserved.

`feasibility.npz` contains the complete drift-by-horizon grid, while `feasibility_summary.json` contains critical drift values and stationary minimum samples. `stale_summary.json` records trajectory-level false-statement frequencies and issuance fractions for each lag. All probabilities are fractions on [0, 1]; percentages are obtained by multiplying by 100. Runtime files describe execution time and backend and naturally vary by run.

`operating_calibration.json` stores the frozen method cutoffs. `operating_summary.json` and `operating_curves.json` report nominal and calibrated decisions and threshold curves. The calibration and test NPZ files contain trajectory-level minima and metrics; columns of each metric array are any false statement, issuance fraction, useful issuance fraction and false-statement fraction. A negative cutoff indicates complete abstention for nonnegative scores. `bvalue_summary.json` and `bvalue_CASE.npz` contain all six changing-b tests.

`dense_field_*.npz` and `dense_field_summary.json` contain the consecutive ten-event replay. `validation_*.npz`, `validation_scores.json`, `validation_decisions.json`, `validation_primary.json` and `validation_bootstrap.json` record forecasts, outcomes, proper scores, decisions, equal-site summaries and descriptive resampling intervals. `validation_selection.json` identifies the six primary slices. `bvalue_blocks.json` and `prefix_diagnostics.json` record block estimates, frozen prefix allowances and later outcomes. Stored historical arrays remain available for the original 64-event checkpoint grid.

Reproduction requires exact numerical equality for the main simulation, stale-evidence summaries and feasibility outputs. Field, validation and prefix-diagnostic numerical outputs allow absolute and relative tolerances of `1e-10` for platform-level optimiser differences. Every saved numerical array is checked; execution-time metadata is recorded separately.

## Interpretation and licences

The bound controls repeated probability statements conditional on its upward-drift and target-observation assumptions. It concerns the next specified number of selected catalogue events. It is not a calendar-time forecast, an injection-control policy or a probability of damage. Failure scenarios deliberately examine what happens when an assumption is violated.

Original software and documentation are MIT licensed. The CAPfr-derived catalogue files retain GPL-3.0-or-later terms and Basel/Decatur data retain their source CC0 terms, as detailed in `data/ATTRIBUTION.md`. Attribution, source hashes and the CAPfr licence accompany the processed data.
