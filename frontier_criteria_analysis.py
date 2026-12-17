"""
Frontier HPC & Facility Data (2023) - measurement of the five evaluation criteria
=================================================================================

Research paper: "AI-Ready Data Center Infrastructure: Reliability, Energy
Management, and Advanced Cooling".

The algorithm turns each of the 20 comparison questions (Table 1.3, five
criteria x four questions) into one measurement on the Frontier dataset [6],
using the columns selected in Table 1.6. It writes a results table (question,
columns used, method, result), a monthly summary, a cleaned copy of the data,
and figures for each criterion.

Dataset [6]: J. Sun et al., "Energy dataset of Frontier supercomputer for waste
heat recovery," Scientific Data, vol. 11, Art. no. 1077, 2024,
doi: 10.1038/s41597-024-03913-w.

Usage
-----
    pip install pandas numpy matplotlib scikit-learn openpyxl
    python frontier_criteria_analysis.py Frontier_HPC__Facility_Data.xlsx

Optional arguments
    --out results          output folder (default: results)
    --tariff 0.10          assumed electricity price in USD per kWh (question 5.1)
    --test-start 2023-10-01  first day of the hold-out test period

Outputs (inside the output folder)
    results_20_items.csv / .xlsx   one row per question
    monthly_summary.csv            energy, PUE, completeness per month
    cleaned_data.csv               data with quality flags
    fig_c1 ... fig_c5 (.png)       one or more figures per criterion
"""

import argparse
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
STEP_MIN = 10                      # dataset time step (minutes)
STEP_H = STEP_MIN / 60             # time step in hours (MW x h = MWh)
YEAR_START = "2023-01-01 00:00"
YEAR_END = "2023-12-31 23:50"
SHEET = "Frontier2023"
HORIZON = 6                        # forecast horizon in steps (6 x 10 min = 1 hour)
RANDOM_STATE = 42

# Figure style (validated categorical slots 1-2, recessive grid and text)
C_BLUE, C_ORANGE = "#2a78d6", "#eb6834"
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
    "font.family": "DejaVu Sans", "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8,
})

# Original column names (normalised) -> short names used in the code
COLUMN_MAP = {
    "date/time": "time",
    "subloop1-coolant return temp": "ret1",
    "subloop1-coolant flow": "flow1",
    "subloop2-coolant return temp": "ret2",
    "subloop2-coolant flow": "flow2",
    "subloop3-coolant return temp": "ret3",
    "subloop3-coolant flow": "flow3",
    "overall-average coolant return temp": "ret_avg",
    "overall coolant supply temp": "supply",
    "overall coolant flow": "flow_total",
    "subloop1_wasteheat": "heat1",
    "subloop2_wasteheat": "heat2",
    "subloop3_wasteheat": "heat3",
    "overall_wasteheat": "heat_total",
    "frontier compute power": "p_compute",
    "frontier facility accessory power": "p_accessory",
    "frontier total power": "p_total",
    "power usage effectiveness": "pue",
}
LOOPS = (1, 2, 3)


def normalise(name):
    """Lower-case a header and remove non-breaking and repeated spaces."""
    return re.sub(r"\s+", " ", str(name).replace("\xa0", " ")).strip().lower()


# --------------------------------------------------------------------------
# 1. Load and clean
# --------------------------------------------------------------------------
def load_data(path):
    # Row 1 = names, row 2 = units (skipped)
    raw = pd.read_excel(path, sheet_name=SHEET, header=0, skiprows=[1])
    raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed")]
    raw.columns = [COLUMN_MAP.get(normalise(c), normalise(c)) for c in raw.columns]
    missing = [c for c in COLUMN_MAP.values() if c not in raw.columns]
    if missing:
        sys.exit(f"Columns not found in the file: {missing}")

    df = raw[list(COLUMN_MAP.values())].copy()
    df["time"] = pd.to_datetime(df["time"])
    for c in df.columns.drop("time"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Derived columns are Excel formulas; recompute them if the cached
    # values are missing (same formulas as the source workbook).
    if df["flow_total"].isna().any():
        df["flow_total"] = df[["flow1", "flow2", "flow3"]].sum(axis=1)
    for i in LOOPS:
        if df[f"heat{i}"].isna().any():
            dt = (df[f"ret{i}"] - df["supply"]).clip(lower=0)
            df[f"heat{i}"] = 1060 * 3.5 * dt * df[f"flow{i}"] * 3.785 / 60 / 1e6
    if df["heat_total"].isna().any():
        df["heat_total"] = df[["heat1", "heat2", "heat3"]].sum(axis=1)
    if df["pue"].isna().any():
        df["pue"] = df["p_total"] / df["p_compute"]
    return df


def clean_data(df):
    df = df.copy()
    n_raw = len(df)
    off_grid = int(((df["time"].dt.minute % STEP_MIN != 0)
                    | (df["time"].dt.second != 0)
                    | (df["time"].dt.microsecond != 0)).sum())
    df["time"] = df["time"].dt.round(f"{STEP_MIN}min")
    dups = int(df["time"].duplicated().sum())
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)

    # Quality flags
    df["flag_zero_flow"] = (df[["flow1", "flow2", "flow3"]] <= 0).any(axis=1)
    df["flag_return_below_supply"] = pd.concat(
        [df[f"ret{i}"] < df["supply"] for i in LOOPS], axis=1).any(axis=1)
    df["flag_missing_value"] = df[list(COLUMN_MAP.values())[1:]].isna().any(axis=1)
    df["valid_cooling"] = ~(df["flag_zero_flow"] | df["flag_return_below_supply"]
                            | df["flag_missing_value"])
    info = {"n_raw": n_raw, "off_grid": off_grid, "duplicates": dups}
    return df, info


# --------------------------------------------------------------------------
# 2. Prediction helpers (used in questions 2.3, 3.1, 3.2 and 4.2)
# --------------------------------------------------------------------------
def on_grid(df):
    """Place the records on the full 10-minute grid of 2023.

    Missing intervals become empty rows, so a lag that falls in a gap stays
    empty and that row is not used for training or testing.
    """
    grid = pd.date_range(YEAR_START, YEAR_END, freq=f"{STEP_MIN}min")
    return df.set_index("time").reindex(grid), grid


def forecast_frame(df, target, horizon=HORIZON, exog=(), valid_only=False):
    """Features for a forecast of `target`, `horizon` steps (10 min each) ahead.

    Only information available at forecast time is used: past values of the
    target and past changes of the exogenous columns. The model learns the
    change from the last known value ("base"), which is also the persistence
    baseline the model is compared with.
    """
    g, grid = on_grid(df)
    if valid_only:
        g.loc[~g["valid_cooling"].fillna(False).astype(bool)] = np.nan
    s = g[target]
    f = pd.DataFrame({"y": s, "base": s.shift(horizon)})
    for k in (1, 2, 3, 6, 12, 36, 144):             # 10 min ... 24 h before base
        f[f"step_{k}"] = f["base"] - s.shift(horizon + k)
    f["dev_mean_1h"] = f["base"] - s.shift(horizon).rolling(6).mean()
    f["dev_mean_6h"] = f["base"] - s.shift(horizon).rolling(36).mean()
    for c in exog:
        x = g[c].shift(horizon)
        f[f"{c}_chg_10min"] = x - x.shift(1)
        f[f"{c}_chg_1h"] = x - x.shift(6)
        f[f"{c}_dev_6h"] = x - x.rolling(36).mean()
    f["hour"] = grid.hour
    f["dayofweek"] = grid.dayofweek
    return f.dropna()


def fit_predict(train, test):
    """Fit on the change y - base (absolute-error loss) and return predictions of y."""
    feats = [c for c in train.columns if c not in ("y", "base")]
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300,
                                          learning_rate=0.05, random_state=RANDOM_STATE)
    model.fit(train[feats], train["y"] - train["base"])
    return model.predict(test[feats]) + test["base"].values


def mape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    mask = np.abs(y) > 1e-9
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)


# --------------------------------------------------------------------------
# 3. The algorithm: one data measurement for each of the 20 questions
# --------------------------------------------------------------------------
def count_events(mask, index):
    """Number of separate events (consecutive flagged 10-minute records)."""
    grid = pd.date_range(YEAR_START, YEAR_END, freq=f"{STEP_MIN}min")
    m = pd.Series(mask.values, index=index).reindex(grid, fill_value=False)
    return int((m & ~m.shift(1, fill_value=False)).sum())


def measure(df, info, tariff, test_start):
    rows = []

    def add(crit, q, question, data_q, columns, method, value, unit, details):
        rows.append({"Criterion": crit, "Q": q, "Question (paper)": question,
                     "Question applied to the data": data_q, "Columns used": columns,
                     "Method": method, "Result": value, "Unit": unit, "Details": details})

    grid = pd.date_range(YEAR_START, YEAR_END, freq=f"{STEP_MIN}min")
    expected, n = len(grid), len(df)
    v = df[df["valid_cooling"]]
    annual_factor = expected / n                  # power columns: all records
    annual_factor_cool = expected / len(v)        # cooling columns: valid records
    test_start = pd.Timestamp(test_start)
    pc, pt = df["p_compute"], df["p_total"]

    # Shared models (1-hour-ahead forecasts, chronological hold-out)
    fpow = forecast_frame(df, "p_total")
    ptr, pte = fpow[fpow.index < test_start], fpow[fpow.index >= test_start]
    ppred = fit_predict(ptr, pte)
    fcool = forecast_frame(df, "ret_avg", exog=("supply", "p_compute", "flow_total"),
                           valid_only=True)
    ctr, cte = fcool[fcool.index < test_start], fcool[fcool.index >= test_start]
    cpred = fit_predict(ctr, cte)

    # ======================= Criterion 1: Infrastructure coverage =======================
    c = "1. Infrastructure coverage"
    present = ["compute (IT) power", "facility accessory power", "liquid cooling (3 sub-loops)"]
    absent = ["networking", "storage"]
    add(c, "1.1", "Which infrastructure components does each study cover?",
        "Which infrastructure components does the dataset cover?",
        "all columns", "Map each column to a subsystem group; count groups present out of five",
        round(len(present) / 5 * 100, 1), "% of groups",
        f"{len(present)} of 5 groups present ({', '.join(present)}); not recorded: {', '.join(absent)}")

    r = v["p_compute"].corr(v["heat_total"])
    add(c, "1.2", "Do the studies evaluate infrastructure components together?",
        "Are compute and cooling recorded together and do they move together?",
        "Frontier Compute Power; Overall_WasteHeat", "Pearson correlation on valid 10-minute records",
        round(r, 3), "r", f"{len(v):,} records with compute and cooling values at the same timestamp")

    add(c, "1.3", "How directly does the evidence address high-density AI workloads?",
        "What compute load level does the data represent?",
        "Frontier Compute Power", "Mean, 95th percentile, peak, and share of time above 20 MW",
        round(pc.max(), 2), "MW (peak)",
        f"mean {pc.mean():.2f} MW; P95 {pc.quantile(.95):.2f} MW; time above 20 MW "
        f"{(pc > 20).mean() * 100:.1f}%")

    add(c, "1.4", "What should be measured to establish infrastructure readiness?",
        "How variable is the load the infrastructure must be ready for?",
        "Frontier Compute Power", "Peak-to-mean ratio and coefficient of variation",
        round(pc.max() / pc.mean(), 2), "peak/mean",
        f"coefficient of variation {pc.std() / pc.mean() * 100:.1f}%")

    # ======================= Criterion 2: Evidence quality =======================
    c = "2. Evidence quality"
    add(c, "2.1", "What type of evidence supports each study?",
        "What type of evidence does the dataset provide?",
        "Date/Time; all variables", "Classify source and resolution",
        "Measured", "-",
        f"operational measurements, {STEP_MIN}-minute step, one facility, "
        f"{df['time'].min():%d %b %Y} to {df['time'].max():%d %b %Y}, {len(COLUMN_MAP) - 1} variables")

    month_comp = (df.groupby(df["time"].dt.month).size()
                  / pd.Series(grid.month).value_counts().sort_index() * 100)
    worst = month_comp.nsmallest(2)
    add(c, "2.2", "Are reported outcomes comparable across the five studies?",
        "Is the data complete enough to compare results across months?",
        "Date/Time", "Records available versus expected 10-minute intervals, overall and by month",
        round(n / expected * 100, 1), "% complete",
        f"{n:,} of {expected:,} intervals; lowest: "
        + ", ".join(f"{pd.Timestamp(2023, m, 1):%b} {p:.0f}%" for m, p in worst.items())
        + f"; {int((month_comp >= 95).sum())} of 12 months at least 95% complete")

    month_mae, month_base = {}, {}
    for m in range(1, 13):
        tr, te = fpow[fpow.index.month != m], fpow[fpow.index.month == m]
        if len(te):
            month_mae[m] = mean_absolute_error(te["y"], fit_predict(tr, te))
            month_base[m] = mean_absolute_error(te["y"], te["base"])
    mm, mb = pd.Series(month_mae), pd.Series(month_base)
    add(c, "2.3", "How widely can the findings be generalized?",
        "Does a model trained on some months work on a month it has not seen?",
        "Frontier Total Power", "Leave-one-month-out test of the 1-hour-ahead power forecast",
        round(mm.mean(), 3), "MW (mean MAE)",
        f"best {pd.Timestamp(2023, mm.idxmin(), 1):%b} {mm.min():.3f} MW, worst "
        f"{pd.Timestamp(2023, mm.idxmax(), 1):%b} {mm.max():.3f} MW; beats persistence in "
        f"{int((mm < mb).sum())} of {len(mm)} months")

    add(c, "2.4", "What validation would strengthen the evidence?",
        "How many records pass physical validity checks?",
        "sub-loop flows; return and supply temperatures", "Flag zero flow, return below supply, and missing values",
        round(df["valid_cooling"].mean() * 100, 1), "% valid",
        f"zero sub-loop flow {int(df['flag_zero_flow'].sum())}; return below supply "
        f"{int(df['flag_return_below_supply'].sum())}; missing value "
        f"{int(df['flag_missing_value'].sum())} records")

    # ======================= Criterion 3: Energy management =======================
    c = "3. Energy management"
    mae_m = mean_absolute_error(pte["y"], ppred)
    mae_p = mean_absolute_error(pte["y"], pte["base"])
    add(c, "3.1", "How is energy consumption predicted or analyzed?",
        "How accurately can total power be predicted one hour ahead?",
        "Frontier Total Power", "Gradient-boosting forecast trained Jan-Sep, tested Oct-Dec, versus persistence",
        round(mae_m, 3), "MW (MAE)",
        f"MAPE {mape(pte['y'], ppred):.2f}%; persistence MAE {mae_p:.3f} MW; "
        f"improvement {(1 - mae_m / mae_p) * 100:.1f}%; {len(pte):,} test records")

    thr = ptr["y"].quantile(0.90)
    actual_hi = pte["y"] > thr

    def pr(pred_hi):
        tp = int((pred_hi & actual_hi).sum())
        return tp / max(int(pred_hi.sum()), 1) * 100, tp / max(int(actual_hi.sum()), 1) * 100

    prec_m, rec_m = pr(pd.Series(ppred > thr, index=pte.index))
    prec_p, rec_p = pr(pte["base"] > thr)
    add(c, "3.2", "How can prediction inform energy-management decisions?",
        "Can the forecast warn one hour ahead of high-load periods?",
        "Frontier Total Power", f"Flag forecasts above the training 90th percentile ({thr:.1f} MW)",
        round(rec_m, 1), "% of high-load records detected",
        f"model precision {prec_m:.1f}%, recall {rec_m:.1f}%; persistence precision "
        f"{prec_p:.1f}%, recall {rec_p:.1f}%")

    e_total, e_comp, e_acc = (df[col].sum() * STEP_H for col in ("p_total", "p_compute", "p_accessory"))
    add(c, "3.3", "Are facility-wide energy savings comparable across studies?",
        "What is the facility-wide energy use and efficiency?",
        "Frontier Total Power; Frontier Compute Power", "Annualised energy and energy-weighted PUE",
        round(e_total / e_comp, 3), "PUE",
        f"annualised {e_total * annual_factor:,.0f} MWh/year (measured {e_total:,.0f} MWh); "
        f"interval PUE {df['pue'].min():.3f}-{df['pue'].max():.3f}")

    g = df.groupby(df["time"].dt.month)
    monthly = pd.DataFrame({
        "records": g.size(),
        "completeness_%": month_comp.round(1),
        "energy_total_MWh": (g["p_total"].sum() * STEP_H).round(0),
        "energy_compute_MWh": (g["p_compute"].sum() * STEP_H).round(0),
        "energy_accessory_MWh": (g["p_accessory"].sum() * STEP_H).round(0),
    })
    monthly["PUE_energy_weighted"] = (monthly["energy_total_MWh"] / monthly["energy_compute_MWh"]).round(4)
    monthly["accessory_share_%"] = (monthly["energy_accessory_MWh"] / monthly["energy_total_MWh"] * 100).round(2)
    monthly.index = [f"{pd.Timestamp(2023, m, 1):%b}" for m in monthly.index]
    monthly.index.name = "month"
    pue_m = monthly["PUE_energy_weighted"]
    add(c, "3.4", "Which indicators should measure energy-management performance?",
        "How do PUE and accessory-power share change by month?",
        "Frontier Total Power; Frontier Compute Power; Frontier accessory Power",
        "Monthly energy-weighted PUE and accessory share",
        round(pue_m.max() - pue_m.min(), 4), "PUE range",
        f"best {pue_m.idxmin()} {pue_m.min():.3f}, worst {pue_m.idxmax()} {pue_m.max():.3f}; "
        f"accessory share {monthly['accessory_share_%'].min():.1f}-{monthly['accessory_share_%'].max():.1f}%")

    # ======================= Criterion 4: Advanced cooling =======================
    c = "4. Advanced cooling"
    flow_share = [v[f"flow{i}"].sum() / v["flow_total"].sum() * 100 for i in LOOPS]
    heat_share = [v[f"heat{i}"].sum() / v["heat_total"].sum() * 100 for i in LOOPS]
    add(c, "4.1", "Which cooling technologies are addressed?",
        "Which cooling configuration does the data describe?",
        "sub-loop flows; sub-loop waste heat", "Share of coolant flow and waste heat by sub-loop",
        3, "liquid-cooling sub-loops",
        "flow share " + "/".join(f"{x:.0f}" for x in flow_share) + "%, waste-heat share "
        + "/".join(f"{x:.0f}" for x in heat_share) + "% (loops 1/2/3)")

    c_mae = mean_absolute_error(cte["y"], cpred)
    c_base = mean_absolute_error(cte["y"], cte["base"])
    add(c, "4.2", "How does AI support thermal prediction and cooling control?",
        "How accurately can coolant return temperature be predicted one hour ahead?",
        "Overall-average Coolant Return Temp; supply temp; compute power; coolant flow",
        "Gradient-boosting forecast trained Jan-Sep, tested Oct-Dec, versus persistence",
        round(c_mae, 3), "deg C (MAE)",
        f"R2 {r2_score(cte['y'], cpred):.3f}; persistence MAE {c_base:.3f} deg C; improvement "
        f"{(1 - c_mae / c_base) * 100:.1f}%; {len(cte):,} test records")

    hi = v["p_compute"] > v["p_compute"].quantile(0.90)
    lift_all = (v["ret_avg"] - v["supply"]).mean()
    lift_hi = (v.loc[hi, "ret_avg"] - v.loc[hi, "supply"]).mean()
    add(c, "4.3", "Do the studies validate cooling for a complete high-density AI facility?",
        "Does the cooling system keep the same behavior at high compute load?",
        "supply and return temperatures; Frontier Compute Power",
        "Temperature lift and return temperature in the top 10% of compute load versus all records",
        round(lift_hi, 2), "deg C lift at high load",
        f"lift all records {lift_all:.2f} deg C; return temperature high load "
        f"{v.loc[hi, 'ret_avg'].mean():.1f} vs all {v['ret_avg'].mean():.1f} deg C; "
        f"max return {v['ret_avg'].max():.1f} deg C")

    ratio = v["heat_total"].sum() / v["p_compute"].sum()
    lifts = {i: (v[f"ret{i}"] - v["supply"]).mean() for i in LOOPS}
    add(c, "4.4", "Which indicators should measure advanced-cooling performance?",
        "How much compute heat is captured by the coolant, and with what temperature lift?",
        "Overall_WasteHeat; Frontier Compute Power; sub-loop return temperatures",
        "Waste heat divided by compute energy; mean lift per sub-loop",
        round(ratio * 100, 1), "% of compute energy",
        "lift per loop " + ", ".join(f"{i}: {x:.2f}" for i, x in lifts.items()) + " deg C")

    # ======================= Criterion 5: Implementation feasibility =======================
    c = "5. Implementation feasibility"
    annual_mwh = e_total * annual_factor
    add(c, "5.1", "Is a complete deployment cost established?",
        "What is the annual energy cost of operation?",
        "Frontier Total Power", f"Annualised energy x assumed tariff ({tariff:.3f} USD/kWh)",
        round(annual_mwh * 1000 * tariff / 1e6, 2), "million USD/year",
        f"{annual_mwh:,.0f} MWh/year; energy cost only, capital cost not in the data")

    add(c, "5.2", "Has scaling beyond the original setting been demonstrated?",
        "How much capacity headroom exists between typical and peak load?",
        "Frontier Total Power", "Peak, 99th percentile, and headroom (peak - mean) / peak",
        round((pt.max() - pt.mean()) / pt.max() * 100, 1), "% of peak",
        f"peak {pt.max():.2f} MW; P99 {pt.quantile(.99):.2f} MW; mean {pt.mean():.2f} MW; "
        f"time above 80% of peak {(pt > .8 * pt.max()).mean() * 100:.2f}%")

    pue_spike = df["pue"] > 1.2
    add(c, "5.3", "Are integration and operational safeguards jointly assessed?",
        "How often do abnormal operating events occur?",
        "sub-loop flows; PUE", "Count separate events of zero coolant flow and PUE above 1.2",
        count_events(df["flag_zero_flow"], df["time"]) + count_events(pue_spike, df["time"]),
        "events",
        f"zero-flow events {count_events(df['flag_zero_flow'], df['time'])} "
        f"({int(df['flag_zero_flow'].sum())} records); PUE>1.2 events "
        f"{count_events(pue_spike, df['time'])} ({int(pue_spike.sum())} records)")

    heat_mwh = v["heat_total"].sum() * STEP_H * annual_factor_cool
    add(c, "5.4", "Which indicators should measure implementation feasibility?",
        "How much waste heat could be recovered per year?",
        "Overall_WasteHeat; Overall-average Coolant Return Temp", "Annualised waste heat and its temperature range",
        round(heat_mwh, 0), "MWh/year",
        f"return temperature P5-P95 {v['ret_avg'].quantile(.05):.1f}-{v['ret_avg'].quantile(.95):.1f} deg C")

    forecast_plot = pd.DataFrame({"actual": pte["y"], "predicted": ppred}, index=pte.index)
    cooling_plot = pd.DataFrame({"actual": cte["y"], "predicted": cpred}, index=cte.index)
    return pd.DataFrame(rows), monthly, forecast_plot, cooling_plot, mm


# --------------------------------------------------------------------------
# 4. Figures (one per criterion)
# --------------------------------------------------------------------------
def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)



def first_week(plot_df):
    """First 7 days of the test period on the 10-minute grid (gaps stay empty)."""
    start = plot_df.index.min().normalize()
    grid = pd.date_range(start, start + pd.Timedelta(days=7), freq=f"{STEP_MIN}min",
                         inclusive="left")
    return plot_df.reindex(grid)


def day_axis(ax):
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def make_figures(df, monthly, forecast_plot, cooling_plot, month_mae, out):
    v = df[df["valid_cooling"]]

    # C1: daily mean compute power and waste heat (same unit, one axis)
    daily = v.set_index("time")[["p_compute", "heat_total"]].resample("D").mean()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(daily.index, daily["p_compute"], color=C_BLUE, label="Compute power")
    ax.plot(daily.index, daily["heat_total"], color=C_ORANGE, label="Overall waste heat")
    ax.set_ylabel("MW (daily mean)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    save(fig, out / "fig_c1_compute_power_and_waste_heat.png")

    # C2: completeness per month and leave-one-month-out forecast error
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].bar(monthly.index, monthly["completeness_%"], color=C_BLUE, width=0.7)
    axes[0].axhline(100, color=TEXT_2, linewidth=1, linestyle="--")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Records available (%)")
    axes[0].set_title("(a) Data completeness by month", loc="left", color=TEXT)
    months = [f"{pd.Timestamp(2023, m, 1):%b}" for m in month_mae.index]
    axes[1].bar(months, month_mae.values, color=C_BLUE, width=0.7)
    axes[1].set_ylabel("MAE (MW)")
    axes[1].set_title("(b) Forecast error on an unseen month", loc="left", color=TEXT)
    for a in axes:
        a.tick_params(axis="x", labelrotation=45)
    save(fig, out / "fig_c2_completeness_and_generalization.png")

    # C3a: monthly energy-weighted PUE
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(monthly.index, monthly["PUE_energy_weighted"], color=C_BLUE,
            marker="o", markersize=6)
    for x, y in zip(monthly.index, monthly["PUE_energy_weighted"]):
        if y in (monthly["PUE_energy_weighted"].min(), monthly["PUE_energy_weighted"].max()):
            ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=9, color=TEXT_2)
    ax.set_ylabel("PUE")
    save(fig, out / "fig_c3_monthly_pue.png")

    # C3b: forecast vs actual total power, first test week
    wk = first_week(forecast_plot)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(wk.index, wk["actual"], color=C_BLUE, label="Actual")
    ax.plot(wk.index, wk["predicted"], color=C_ORANGE, linewidth=1.2, label="Predicted")
    ax.set_ylabel("Total power (MW)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    day_axis(ax)
    save(fig, out / "fig_c3_power_forecast.png")

    # C4: return-temperature prediction, first test week
    wk = first_week(cooling_plot)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(wk.index, wk["actual"], color=C_BLUE, label="Actual")
    ax.plot(wk.index, wk["predicted"], color=C_ORANGE, linewidth=1.2, label="Predicted")
    ax.set_ylabel("Return temperature (deg C)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    day_axis(ax)
    save(fig, out / "fig_c4_return_temperature_prediction.png")

    # C5: load duration curve of total power
    pt = np.sort(df["p_total"].values)[::-1]
    share = np.arange(1, len(pt) + 1) / len(pt) * 100
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(share, pt, color=C_BLUE)
    ax.axhline(df["p_total"].mean(), color=TEXT_2, linewidth=1, linestyle="--")
    ax.annotate(f"mean {df['p_total'].mean():.1f} MW", (100, df["p_total"].mean()),
                xytext=(-4, 5), textcoords="offset points", ha="right",
                fontsize=9, color=TEXT_2)
    ax.annotate(f"peak {pt[0]:.1f} MW", (0, pt[0]), xytext=(6, -2),
                textcoords="offset points", fontsize=9, color=TEXT_2)
    ax.set_xlabel("Share of time (%)")
    ax.set_ylabel("Total power (MW)")
    save(fig, out / "fig_c5_load_duration_curve.png")


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("excel", help="path to Frontier_HPC__Facility_Data.xlsx")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--tariff", type=float, default=0.10,
                    help="assumed electricity price, USD per kWh (default 0.10)")
    ap.add_argument("--test-start", default="2023-10-01",
                    help="first day of the hold-out test period")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    df, info = clean_data(load_data(args.excel))
    print(f"  {len(df):,} records, {df['valid_cooling'].sum():,} valid for cooling metrics")

    print("Running the algorithm on the 20 questions ...")
    results, monthly, fplot, cplot, month_mae = measure(df, info, args.tariff, args.test_start)

    results.to_csv(out / "results_20_items.csv", index=False)
    monthly.to_csv(out / "monthly_summary.csv")
    with pd.ExcelWriter(out / "results_20_items.xlsx") as xw:
        results.to_excel(xw, sheet_name="Results_20_items", index=False)
        monthly.to_excel(xw, sheet_name="Monthly_summary")
    df.to_csv(out / "cleaned_data.csv", index=False)

    print("Drawing figures ...")
    make_figures(df, monthly, fplot, cplot, month_mae, out)

    pd.set_option("display.width", 200, "display.max_colwidth", 70)
    print("\nRESULTS")
    for crit, block in results.groupby("Criterion", sort=False):
        print(f"\n{crit}")
        for _, r in block.iterrows():
            print(f"  Q{r['Q']}  {r['Question applied to the data']}")
            print(f"        -> {r['Result']} {r['Unit']}  |  {r['Details']}")
    print(f"\nFiles written to: {out.resolve()}")


if __name__ == "__main__":
    main()
