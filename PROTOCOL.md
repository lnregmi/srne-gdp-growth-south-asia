<!-- Protocol of the study -->
# Analysis protocol (fixed before the confirmatory runs, 2026-12-25)

All settings below are fixed before any of the runs they govern. Anything not listed here, or changed later, is reported as exploratory.

## Families compared
- Nonparametric ensemble (NPE): equal-weight mean of nonparametric learners.
- Parametric ensemble (PE): equal-weight mean of parametric learners.
- Both families get the same features, the same training rows, the same scaling and the same evaluation.

## RQ1 Simulation (validation only, never used for training)
- Features x1..x5 i.i.d. N(0,1). Target y = 4 + f(x) + e, with noise SD 2.5 (Nepal residual scale).
- Signal f is rescaled so that SD(f) = 1.25 in every process (signal share of variance about 0.2, as in Nepal).
- Five processes:
  - L (linear): f proportional to 0.6x1 + 0.4x2 - 0.3x3
  - T (threshold): f proportional to 1[x1 > 0.5] - 0.5*1[x2 < -0.5]
  - U (inverted-U): f proportional to -(x1^2 - 1)
  - I (interaction): f proportional to x1*x2
  - S (shocks): the linear f, plus a shock of -8 with probability 0.08 added to the noise
- Training sizes: 30, 60, 300. Test set: 500 fresh draws. 200 replications. Seed = replication index.
- NPE: RF (200 trees, min leaf 3, max_features 0.6), ERT (same settings), kNN (k = max(3, n/10), distance weights), GPR (RBF + white noise).
- PE: OLS, RidgeCV (alphas 1e-2..1e3), LassoCV (5-fold), MLP (8 hidden units, alpha 1.0, early stopping off).
- Outcomes: test RMSE and MAE, the NPE/PE RMSE ratio, and the share of replications where NPE has the lower RMSE.
- Probabilistic scores are evaluated on real data only. They are not computed in the simulation: cross-validated predictive distributions would multiply the compute by five.

## RQ2 Global panel
- Data: World Bank WDI, December 2026 release. 214 countries.
- Features: as in global_panel.py.
- Expanding-window origins 1990-2025. Evaluation years 2000-2025.
- Learners and hyperparameters: as in global_panel.py, unchanged. Seeds 0-4 for the stochastic learners (RF, ERT, HGB, MLP, LASSO cross-validation folds).
- Loss: squared error and empirical CRPS (own-country past out-of-sample errors, at least 8; otherwise the global pool).
- Tests:
  - Diebold-Mariano on year-averaged loss differences (26 years), plain and with a Newey-West variance (lag 2, Driscoll-Kraay type).
  - Model confidence set (Hansen, Lunde and Nason 2011): T_max statistic, block bootstrap over years (block 3, 2000 draws), alpha 0.10.
- Reported overall, by World Bank region, and for South Asia (NPL, IND, BGD, LKA, PAK, BTN).

## RQ3 Transfer to Nepal
- At origin T, the global NPE and PE are trained only on country-years before T. Their Nepal forecast for T is the transferred input.
- Nepal nowcast features as in table20: y1, ind1, credit, m2, tour, fxdep, rain. Horizons 3, 6 and 9 months. Evaluation 2009-2025.
- Models:
  - Ridge with and without the transferred input
  - NPE (RF, ERT, kNN, GPR as in table20) with and without the transferred input
  - The transferred forecast on its own
  - AR, random walk, 10-year mean
- Tests: HLN Diebold-Mariano against AR and against the same model without transfer. Holm correction within each horizon.

## RQ4 Explanation
- Fitted on all data available at the 2025 origin.
- SHAP (TreeExplainer) for the global RF, if the shap package installs. Otherwise permutation importance.
- Partial dependence for the three most important features. Nepal nowcast RF: the same, on the 6-month features.

## RQ5 Addendum (added 2026-12-25 after RQ1-RQ4; fixed before its runs): head-to-head with Adewale et al. (2024)
- Their design: the GDP level of year t from same-year indicators (health expenditure, net migration, population, life expectancy, electricity access, internet use), 2000-2021, 22 years, 80/20 split.
- Countries: Nigeria (primary, their country) and Nepal (secondary).
- Target: GDP in constant 2015 US$ (primary) and in current US$ (secondary).
- Splits:
  - Chronological: train 2000-2017, test 2018-2021.
  - Random: 30 repetitions of an 18/4 split, seeds 0-29. The protocol first said 100; I cut it to 30 before any run for compute, because the leave-one-out gate refits the learners 18 times per split.
  - Random-split R^2 is the median over repetitions; a 4-point test set can give extreme single values.
- Their models: RF (100 trees), XGBoost (100 trees), and linear regression with scaled features.
- Proposed trend-aware hybrid ensemble (THE): a ridge model on log GDP with standardized indicators (penalty by leave-one-out); RF and ERT (100 trees, minimum leaf 2) and GPR fitted to its leave-one-out residuals; a gate weight lambda in [0,1], estimated by leave-one-out on the training years. Prediction = exp(base + lambda * mean correction).
- Ablations: the ridge base on log GDP alone; RF on log GDP.
- Metrics: R^2, RMSE, MAE and MAPE on the test years.

## RQ6 Addendum (added 2026-12-25 before any RQ6 run): score-driven, regime-weighted nonparametric density ensemble (SRNE)
Motivation: Longo, Riccaboni and Rungi (2022, JEDC) combine a score-driven time-varying mean with a nonlinear learner and ask for an ensemble that returns density forecasts.
- Data and origins: the global panel of RQ2 (global_panel_wdi2025.csv), origins 1990-2025, seed 0, evaluation 2000-2025.
- Step 1, time-varying mean (GAS local level, Student-t score, nu = 5):
  - alpha_{t+1} = alpha_t + gamma * w_t * e_t, with e_t = y_t - alpha_t and w_t = (nu + 1) / (nu + e_t^2 / s_t^2).
  - s_t: 1.4826 * MAD of the country's growth over t-10..t-1, floor 0.5.
  - Start: alpha = median of the country's first 5 observed years.
  - gamma: chosen at each origin from the grid 0.05..0.95 (step 0.05) by maximising the pooled Student-t log-likelihood of the one-step errors e_t on training years only.
  - With a Gaussian score this filter reduces to exponential smoothing; the t score down-weights shock years.
  - alpha_{t|t-1} uses growth up to t-1 only.
- Step 2, deviations: target d_t = y_t - alpha_{t|t-1}. Features: the RQ2 features plus alpha_{t|t-1} and y1 - alpha_{t|t-1}.
  - GAS-NPE: alpha + mean of RF, ERT, HGB, KNN fitted to d (RQ2 hyperparameters).
  - GAS-PE: alpha + mean of OLS, RIDGE, LASSO, BAYES, MLP fitted to d (RQ2 hyperparameters).
- Step 3, regime-weighted combination (SRNE): components GAS, GAS-NPE, GAS-PE, AR.
  - Weights: inverse mean squared error of each component over the k = 200 nearest past out-of-sample country-years (years < T).
  - State: wld1, the standardised surprise (y1 - alpha_{t-1|t-2}) / s, and sd10; standardised on the past pool.
  - Ablations: equal weights; global inverse-MSE over all past country-years of the last 10 years; country inverse-MSE (RQ2 combo rule).
- Step 4, densities: predictive sample = point forecast + the same model's errors at the k = 200 nearest past states. Also scored with the RQ2 rule (own-country errors, at least 8, else the global pool).
- Benchmarks: NPE, PE, AR, RW, MEAN10 from RQ2 seed 0.
- Metrics: RMSE, MAE, CRPS, 80 % interval coverage.
- Order of reporting: Nepal first (26 forecasts), then South Asia (NPL, IND, BGD, LKA, PAK, BTN), then the global panel.
- Tests:
  - Nepal: HLN-corrected Diebold-Mariano of SRNE against AR, PE and NPE, Holm within that family; Clark-West of SRNE against each component.
  - South Asia and global: DM on year-averaged loss differences (26 years), plain and Newey-West (lag 2).
  - Giacomini-Rossi fluctuation test (window m = 8 years), SRNE against PE and against AR, critical value simulated from Brownian motion (20 000 draws, 5 %).
- Deviation, added after the first scoring run, whose Nepal and South Asia results had been seen (the clip is not expected to change them, because their densities did not draw on the contaminated rows): the AR benchmark exploded for Nauru in 1992-93 (forecasts near -1e8 %), which contaminated pooled error distributions. Every point forecast of every model is now clipped to the 1st-99th percentile of growth observed before its year (the range to which training targets are already winsorised). Results of the unclipped run are kept in the variant log.
- Pre-stated hypotheses: H1, SRNE has lower RMSE and CRPS than PE in Nepal and South Asia; H2, the gain of GAS-NPE over GAS-PE is concentrated in shock years (fluctuation test). Both are reported whatever the outcome.

## RQ7 Addendum (added 2026-12-25 after RQ6, before any RQ7 run): AR-anchored designs, selected on development countries
Motivation: in RQ6, AR remained the best point forecaster for Nepal. RQ7 designs start from AR and let pooled learners correct it.
- Development sample: all countries except NPL, IND, BGD, LKA, PAK, BTN; evaluation years 2000-2025. Nepal and South Asia are not used for any choice.
- Candidates (all forecasts clipped as in RQ6):
  - ARC-NPE: AR + lambda * c, where c is the mean of RF, ERT, HGB, KNN fitted to past AR errors (y - AR) of all countries (years 1990..T-1, AR forecasts out of sample). Features: RQ2 features plus alpha (RQ6 level), gap1, AR, AR - alpha, AR - y1. Hyperparameters as RQ2.
  - ARC-PE: the same with the mean of OLS, RIDGE, LASSO, BAYES, MLP as the corrector (control).
  - lambda at origin T: least-squares slope of past errors on past corrections (years < T), clipped to [0, 1]; lambda = 0 until 500 past pairs exist.
  - SHR: combination of AR, GAS-NPE and NPE with country inverse-MSE weights shrunk to global (last 10 years) weights by n_c / (n_c + 10).
  - EQ3: equal-weight mean of AR, GAS-NPE and NPE.
  - EQ-ARC: equal-weight mean of ARC-NPE and GAS-NPE.
  - SRNE-EQ from RQ6, as reference.
- Selection rule: the lowest RMSE on the development sample; ties within 0.5 % go to the lower development CRPS (regime density, as in RQ6).
- Confirmation: the selected design only is scored on Nepal and South Asia: RMSE, MAE, CRPS, 80 % coverage; HLN-DM against AR (Nepal), DM on year averages with Newey-West (South Asia). All other candidates are reported too, marked as not selected.

## RQ8 Addendum (added 2026-12-25 after RQ7, before any RQ8 run): Nepal monthly-indicator SRNE
Motivation: RQ6-RQ7 showed that annual GDP history alone cannot beat AR for Nepal. RQ8 adds the monthly information of RQ3.
- Data, features and horizons: as RQ3 (y1, ind1, credit, m2, tour, fxdep, rain; h = 3, 6, 9 months; Nepal training years from 1999, at least 10; evaluation 2009-2025).
- Level alpha_{t|t-1}: the Nepal GAS level from RQ6 (out of sample, growth up to t-1 only).
- Deviation target d = y - alpha. Features: the RQ3 features plus gap1 = y1 - alpha, z-scored on training years and clipped at +-3 (as RQ3).
- Correction learners: NPE = mean of RF, ERT (300 trees, min leaf 3, max_features 0.5), kNN (k = 5, distance weights), GPR (RBF + white noise), as RQ3; control: RidgeCV.
- Shrinkage lambda: least-squares slope of the training deviations on their leave-one-out NPE predictions, clipped to [0, 1].
- Primary model (fixed now, no selection): N-SRNE = equal-weight mean of AR and (alpha + lambda * NPE correction).
- Secondary models, reported as ablations: alpha + lambda * NPE; alpha + lambda * ridge; mean of AR and (alpha + lambda * ridge); alpha alone; NPE_now and RIDGE_now from RQ3; MEAN10.
- Metrics: RMSE, MAE; CRPS with the predictive sample = point + the model's own earlier out-of-sample errors (at least 5; years without them are left out of CRPS).
- Tests: HLN-DM of N-SRNE against AR for each horizon, Holm over the three horizons; Clark-West of N-SRNE against AR (AR is nested). Sensitivity: shock years 2016, 2020, 2021 excluded.

## Robustness
- Exclude shock years: global 2009 and 2020; Nepal 2016, 2020 and 2021.
- Nowcast horizons 3, 6 and 9 months.
- Holm correction.
- Note on data revision: the 2026 vintage is used, not real-time data.
- A log of every model variant tried in this project.
