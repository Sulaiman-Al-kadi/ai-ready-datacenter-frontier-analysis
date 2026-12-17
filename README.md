# AI-Ready Data Center Infrastructure: Frontier Data Analysis

Code and results for the research paper **"AI-Ready Data Center Infrastructure: Reliability, Energy Management, and Advanced Cooling Evaluated on Frontier Supercomputer Operational Data."**

The paper compares five published studies against five evaluation criteria, with four comparison questions for each criterion (20 in total). This repository turns each of the 20 questions into one measurable question and answers it with one year of real operational data from the **Frontier** exascale supercomputer at Oak Ridge National Laboratory.

| # | Criterion | What is measured |
|---|---|---|
| 1 | Infrastructure coverage | Which subsystems are recorded, compute–cooling coupling, load level and variability |
| 2 | Evidence quality | Data completeness, cross-month generalization of a forecast model, physical validity checks |
| 3 | Energy management | 1-hour-ahead power forecast, high-load early warning, annual energy and PUE, monthly PUE |
| 4 | Advanced cooling | Sub-loop flow and heat shares, 1-hour-ahead coolant return-temperature forecast, behavior at high load, heat capture |
| 5 | Implementation feasibility | Annual energy cost, capacity headroom, abnormal operating events, recoverable waste heat |

## Key results

| Q | Result |
|---|---|
| 1.2 Compute power vs. waste heat correlation | r = 0.805 |
| 1.3 Peak compute load | 27.7 MW (mean 11.6 MW) |
| 2.2 Data completeness | 94.9% of 10-minute intervals |
| 2.4 Records passing validity checks | 99.2% |
| 3.1 1-hour-ahead total-power forecast | MAE 1.504 MW (6.3% better than persistence) |
| 3.3 Energy-weighted PUE | 1.052 |
| 4.2 1-hour-ahead return-temperature forecast | MAE 1.41 °C (6.7% better than persistence) |
| 4.4 Compute heat captured by the coolant | 78.5% |
| 5.1 Annual energy cost (assumed 0.10 USD/kWh) | 10.69 million USD |
| 5.4 Recoverable waste heat | about 80,190 MWh/year |

All 20 results, with the columns and method used for each, are in [`results/results_20_items.csv`](results/results_20_items.csv).

## Data

The dataset is not included in this repository. Download **Frontier HPC & Facility Data**, Version 2 (Excel, about 19 MB), from figshare:

https://doi.org/10.6084/m9.figshare.24391240.v2

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It contains 2023 measurements at a 10-minute step: compute, accessory and total power, PUE, coolant supply and return temperatures, coolant flow for three sub-loops, and waste heat.

## How to run

Requires Python 3.9 or later.

```bash
pip install -r requirements.txt
python frontier_criteria_analysis.py "Frontier HPC & Facility Data.xlsx"
```

Optional arguments:

| Argument | Default | Meaning |
|---|---|---|
| `--out` | `results` | Output folder |
| `--tariff` | `0.10` | Assumed electricity price in USD per kWh (question 5.1) |
| `--test-start` | `2023-10-01` | First day of the hold-out test period |

A run takes about half a minute and writes:

- `results_20_items.csv` / `.xlsx`: one row per question (question, columns used, method, result, details)
- `monthly_summary.csv`: energy, PUE and completeness per month
- `cleaned_data.csv`: the data with quality flags (not committed here because of its size)
- `fig_c1` … `fig_c5`: figures for each criterion

## Method in brief

1. **Load and clean**: rename columns, round timestamps to the 10-minute grid, remove duplicates, and flag zero coolant flow, return temperature below supply, and missing values.
2. **Measure**: compute one indicator for each of the 20 questions (statistics, correlation, energy totals, event counts).
3. **Forecast**: gradient-boosting models (`HistGradientBoostingRegressor`) predict total power and coolant return temperature one hour ahead, using only information available at forecast time. They are trained on January–September, tested on October–December, and compared with a persistence baseline. A leave-one-month-out test checks generalization.
4. **Report**: write the results table, the monthly summary and the figures.

## Figures

| | |
|---|---|
| ![Compute power and waste heat](results/fig_c1_compute_power_and_waste_heat.png) | ![Completeness and generalization](results/fig_c2_completeness_and_generalization.png) |
| ![Monthly PUE](results/fig_c3_monthly_pue.png) | ![Power forecast](results/fig_c3_power_forecast.png) |
| ![Return temperature prediction](results/fig_c4_return_temperature_prediction.png) | ![Load duration curve](results/fig_c5_load_duration_curve.png) |

## Citation

Research paper: A. R. Alsharif, A. M. Dhamri, S. A. Alkadi, F. I. BinSaleh, A. K. Sanferi, and I. M. Alfadli, "AI-Ready Data Center Infrastructure: Reliability, Energy Management, and Advanced Cooling Evaluated on Frontier Supercomputer Operational Data," submitted to *Sakarya University Journal of Computer and Information Sciences*, 2026.

Dataset: D. Grant, Z. Gao, S. Kowalski, et al., "Frontier HPC & facility data, version 2," figshare dataset, 19 Jul. 2024. https://doi.org/10.6084/m9.figshare.24391240.v2

Dataset description: J. Sun, Z. Gao, D. Grant, K. Nawaz, P. Wang, C.-M. Yang, P. Boudreaux, S. Kowalski, and S. Huff, "Energy dataset of Frontier supercomputer for waste heat recovery," *Scientific Data*, vol. 11, Art. no. 1077, 2024. https://doi.org/10.1038/s41597-024-03913-w

## License

The code is released under the [MIT License](LICENSE). The dataset belongs to its authors and is released under CC BY 4.0.

## Tested environment

All results in this repository and in the paper were reproduced with Python 3.13.18, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, Matplotlib 3.11.2 and openpyxl 3.1.5.
