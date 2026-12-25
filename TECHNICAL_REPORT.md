# Validating the lower tail of quarterly bank deposit growth

Technical report · TreasuryShield-MRM

TreasuryShield estimates the fifth percentile of next-quarter deposit growth. A lower-tail forecast can reproduce exactly and still miss its nominal frequency. This study separates numerical reproduction, probabilistic calibration and the consequences of using the forecast in a stress model.

## Forecast origin and target

For bank deposits $D_t$, the one-quarter target is $\log(D_{t+1}/D_t)$ with positive deposits at both dates and continuous quarters. The main sample excludes material merger windows. Features must be available by the forecast origin. Peer groups and preprocessing are fitted within training partitions. Filtered regime probabilities use past observations. Some historical filing amendments cannot be reconstructed exactly.

The frozen B8 LightGBM quantile model entered a locked evaluation of 30,087 bank-origin rows from 4,017 banks over eight quarters. Its equal-bank fifth-percentile pinball loss was 0.004323. An exception occurs when observed growth falls below the predicted fifth percentile.

## Validation results

| Question | Result |
| --- | --- |
| Can the fitted recipe be reconstructed? | Zero maximum absolute difference over 30,087 rows and seven quantiles |
| Does the aligned exception frequency equal 5%? | 3.975%, with a whole-quarter 95% interval of 3.501% to 4.441% |
| How concentrated are severe misses? | Reviewing 10% captured 28.61% of severe misses |
| Where does miscalibration persist? | 19 material slices after exposure and multiplicity checks |

The v1.2 aligned rate sits 1.025 percentage points below nominal. Preserve the original v1 estimate of 3.995% separately. The review policy captures 2.86 times the share expected under random review but still misses most severe cases. Eight forecast quarters limit how much time variation resampling can represent.

## Stress translation

In the balanced peak-funding-need proxy experiment, scenario assumptions account for 83.22% of variance, model choice 11.27% and their interaction 5.51%. This partition depends on the scenarios included. Use the v1.2 manifest to reproduce the frozen recipe before comparing stress assumptions. The public filings do not identify individual deposit contracts or a bank's internal liquidity position.

## Source record

- [Project documentation at e312f2255](https://github.com/ReviveCoding/TreasuryShield-MRM/blob/e312f22558a72736f7a5189fb429b2c9864731c8/README.md)
- [data/manifests/target_registry.csv](https://github.com/ReviveCoding/TreasuryShield-MRM/blob/e312f22558a72736f7a5189fb429b2c9864731c8/data/manifests/target_registry.csv)
- [reports/v1_2/08_v1_2_reproducibility_manifest.md](https://github.com/ReviveCoding/TreasuryShield-MRM/blob/e312f22558a72736f7a5189fb429b2c9864731c8/reports/v1_2/08_v1_2_reproducibility_manifest.md)
- [reports/v1_2/02_panel_calibration_report.html](https://github.com/ReviveCoding/TreasuryShield-MRM/blob/e312f22558a72736f7a5189fb429b2c9864731c8/reports/v1_2/02_panel_calibration_report.html)
- [reports/v1_2/04_stress_engine_attribution_report.html](https://github.com/ReviveCoding/TreasuryShield-MRM/blob/e312f22558a72736f7a5189fb429b2c9864731c8/reports/v1_2/04_stress_engine_attribution_report.html)
