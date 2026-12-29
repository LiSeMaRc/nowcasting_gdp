"""
Evaluation: metrics, Diebold-Mariano tests, validation.
"""

#=================================================================
# IMPORTS
#=================================================================
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from scripts.config import OUTPUT_DIR, SEED

#=================================================================
# SETTINGS
#=================================================================
NOWCAST_DIR = OUTPUT_DIR / "nowcasts"  # one file per model

BASELINE = "AR(1)"
MODELS = ["AR(1)", "DFM", "Random forest", "LSTM", "SPF"]  # display order

# Crises: first and last quarters. All other quarters are normal times.
CRISES = {
    "Great Recession": ("2008Q1", "2009Q2"),
    "Covid": ("2020Q1", "2021Q4"),
}

# Diebold-Mariano tests: (A, B), where H1 is "B is more accurate than A"
PAIRS = [
    ("AR(1)", "DFM"),
    ("AR(1)", "Random forest"),
    ("AR(1)", "LSTM"),
    ("DFM", "Random forest"),
    ("Random forest", "LSTM"),
]

#=================================================================
# NOWCASTS: COMMON FORMAT
#=================================================================
def check_nowcasts(nowcasts: pd.DataFrame, targets: pd.DataFrame) -> None:
    """
    Check that each model has exactly one nowcast per forecast date (R1 only for the SPF).

    Parameters
    ----------
    nowcasts : pd.DataFrame
        One row per nowcast, with columns model, quarter, forecast and nowcast.
    targets : pd.DataFrame
        Content of targets.parquet.
    """
    for model, df in nowcasts.groupby("model"):
        expected = targets[targets["forecast"] == "R1"] if model == "SPF" else targets
        dates = pd.MultiIndex.from_frame(df[["quarter", "forecast"]])
        expected_dates = pd.MultiIndex.from_frame(expected[["quarter", "forecast"]])
        if dates.has_duplicates:
            raise ValueError(f"{model}: several nowcasts for the same date")
        if len(dates.symmetric_difference(expected_dates)) > 0:
            raise ValueError(f"{model}: missing or unexpected dates")
        if df["nowcast"].isna().any():
            raise ValueError(f"{model}: missing nowcasts")


def save_nowcasts(nowcasts: pd.DataFrame, model: str, targets: pd.DataFrame) -> Path:
    """
    Check and save the nowcasts of one model in NOWCAST_DIR.

    Parameters
    ----------
    nowcasts : pd.DataFrame
        One row per forecast date, with columns quarter, forecast and nowcast.
    model : str
        Name of the model, also used as file name, e.g. "DFM".
    targets : pd.DataFrame
        Content of targets.parquet.

    Returns
    -------
    Path
        Path of the saved file.
    """
    df = nowcasts.assign(model=model)[["model", "quarter", "forecast", "nowcast"]]
    check_nowcasts(df, targets)
    NOWCAST_DIR.mkdir(parents=True, exist_ok=True)
    path = NOWCAST_DIR / f"{model}.parquet"
    df.to_parquet(path, index=False)
    return path


def spf_nowcasts(targets: pd.DataFrame) -> pd.DataFrame:
    """
    Put the SPF in the common format, at R1 only.

    Parameters
    ----------
    targets : pd.DataFrame
        Content of targets.parquet.

    Returns
    -------
    pd.DataFrame
        One row per quarter, with columns model, quarter, forecast and nowcast.
    """
    return (targets[targets["forecast"] == "R1"]
        .assign(model="SPF", nowcast=lambda d: d["spf"])
        [["model", "quarter", "forecast", "nowcast"]]
    )


def load_nowcasts(targets: pd.DataFrame) -> pd.DataFrame:
    """
    Stack the saved nowcasts of MODELS and the SPF. Models without a file yet are skipped.

    Parameters
    ----------
    targets : pd.DataFrame
        Content of targets.parquet.

    Returns
    -------
    pd.DataFrame
        One row per nowcast, with columns model, quarter, forecast and nowcast.
    """
    tables = []
    for model in MODELS:
        path = NOWCAST_DIR / f"{model}.parquet"
        if path.exists():
            tables.append(pd.read_parquet(path))
    tables.append(spf_nowcasts(targets))
    nowcasts = pd.concat(tables, ignore_index=True)
    check_nowcasts(nowcasts, targets)
    return nowcasts


def simulate_nowcasts(targets: pd.DataFrame, noise: dict[str, float], seed: int = SEED) -> pd.DataFrame:
    """
    Simulate nowcasts (target + random noise), only to test the functions. Never save them with the real results.

    Parameters
    ----------
    targets : pd.DataFrame
        Content of targets.parquet.
    noise : dict of str to float
        Standard deviation of the error of each model at R1. It is 20% lower at R2 and 40% lower at R3.
    seed : int, default SEED
        Seed of the random draws.

    Returns
    -------
    pd.DataFrame
        One row per nowcast, with columns model, quarter, forecast and nowcast.
    """
    rng = np.random.default_rng(seed)
    scale = targets["forecast"].map({"R1": 1, "R2": 0.8, "R3": 0.6})
    tables = []
    for model, sd in noise.items():
        errors = sd * scale * rng.standard_normal(len(targets))
        tables.append(targets.assign(model=model, nowcast=targets["target"] + errors))
    return pd.concat(tables, ignore_index=True)[["model", "quarter", "forecast", "nowcast"]]

#=================================================================
# ERRORS
#=================================================================
def previous_growth(gdp: pd.DataFrame) -> pd.Series:
    """
    Last GDP growth displayed on each forecast date.

    This is the growth of the previous quarter, except on 22 February 2019: 2018Q4 was not yet published because of
    the shutdown, so 2018Q3 is used.

    Parameters
    ----------
    gdp : pd.DataFrame
        Content of gdp.parquet, with columns date, period and growth.

    Returns
    -------
    pd.Series
        Growth rates, indexed by forecast date.
    """
    return gdp.sort_values(["date", "period"]).groupby("date")["growth"].last()


def add_outcomes(nowcasts: pd.DataFrame, targets: pd.DataFrame, gdp: pd.DataFrame) -> pd.DataFrame:
    """
    Add the outcome, the regime, the previous growth and the error to each nowcast.

    Parameters
    ----------
    nowcasts : pd.DataFrame
        One row per nowcast, with columns model, quarter, forecast and nowcast.
    targets : pd.DataFrame
        Content of targets.parquet.
    gdp : pd.DataFrame
        Content of gdp.parquet.

    Returns
    -------
    pd.DataFrame
        Same rows, with the additional columns date, target, previous (see previous_growth), error (nowcast minus
        target) and regime ("Normal times" or a key of CRISES).
    """
    results = (nowcasts
        .merge(targets[["quarter", "forecast", "date", "target"]], on=["quarter", "forecast"], validate="many_to_one")
        .assign(
            previous=lambda d: d["date"].map(previous_growth(gdp)),
            error=lambda d: d["nowcast"] - d["target"],
            regime="Normal times",
        )
    )
    for crisis, (first, last) in CRISES.items():
        in_crisis = (results["quarter"] >= first) & (results["quarter"] <= last)
        results.loc[in_crisis, "regime"] = crisis
    return results

#=================================================================
# METRICS
#=================================================================
def accuracy_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    Accuracy of each model by regime and forecast date.

    Parameters
    ----------
    results : pd.DataFrame
        Output of add_outcomes.

    Returns
    -------
    pd.DataFrame
        One row per regime (and "All quarters"), model and forecast date, with columns:
        - n: number of quarters;
        - rmsfe, mae: root mean squared error and mean absolute error;
        - mean_error: mean of nowcast minus target, positive if the model is too optimistic;
        - directional: share of quarters where the nowcast and the target are on the same side of previous growth.
    """
    all_quarters = results.assign(regime="All quarters")
    return (pd.concat([results, all_quarters])
        .assign(
            squared=lambda d: d["error"] ** 2,
            absolute=lambda d: d["error"].abs(),
            same_direction=lambda d: (
                np.sign(d["nowcast"] - d["previous"]) == np.sign(d["target"] - d["previous"])
            ),
        )
        .groupby(["regime", "model", "forecast"], sort=False)
        .agg(
            n=("error", "size"),
            rmsfe=("squared", "mean"),
            mae=("absolute", "mean"),
            mean_error=("error", "mean"),
            directional=("same_direction", "mean"),
        )
        .assign(rmsfe=lambda d: np.sqrt(d["rmsfe"]))
        .loc[["Normal times", *CRISES, "All quarters"]]  # one block per regime
    )


def relative_rmsfe(accuracy: pd.DataFrame, baseline: str = BASELINE) -> pd.DataFrame:
    """
    RMSFE of each model divided by the RMSFE of the baseline, for the same regime and forecast date.

    Parameters
    ----------
    accuracy : pd.DataFrame
        Output of accuracy_table.
    baseline : str, default BASELINE
        Reference model.

    Returns
    -------
    pd.DataFrame
        One row per regime and model, one column per forecast date. Below 1, the model is better than the baseline.
        NaN if the model has no nowcast on that date (SPF at R2 and R3).
    """
    rmsfe = accuracy["rmsfe"].unstack("forecast", sort=False)
    reference = rmsfe.xs(baseline, level="model")
    return rmsfe.div(reference, level="regime")

#=================================================================
# DIEBOLD-MARIANO TESTS
#=================================================================
def dm_test(d: pd.Series) -> dict:
    """
    One-sided Diebold-Mariano test, for quarters that are not always consecutive.

    The long-run variance uses Bartlett weights 1 - k / (K + 1) for lags k = 1 to K, with K = n^(1/4) rounded (3 for
    60 or 74 quarters). Each lag only uses pairs of quarters that are really k quarters apart: excluded quarters
    are put back in the calendar with a deviation of 0, so their products disappear from the sums.

    Parameters
    ----------
    d : pd.Series
        Squared error of A minus squared error of B, indexed by quarter (PeriodIndex), in chronological order.

    Returns
    -------
    dict
        - n: number of quarters;
        - mean_difference: mean of d, positive if B is more accurate;
        - statistic: DM statistic with the correction of Harvey et al. (1997), sqrt((n - 1) / n);
        - p_value: Student distribution with n - 1 degrees of freedom, H1: B is more accurate.
    """
    n = len(d)
    calendar = pd.period_range(d.index[0], d.index[-1], freq="Q")
    deviations = (d - d.mean()).reindex(calendar, fill_value=0).to_numpy()

    n_lags = round(n ** (1 / 4))
    variance = (deviations ** 2).sum() / n
    for k in range(1, n_lags + 1):
        autocovariance = (deviations[k:] * deviations[:-k]).sum() / n
        variance += 2 * (1 - k / (n_lags + 1)) * autocovariance

    statistic = d.mean() / np.sqrt(variance / n) * np.sqrt((n - 1) / n)
    return {"n": n, "mean_difference": d.mean(), "statistic": statistic, "p_value": student.sf(statistic, n - 1)}


def dm_table(results: pd.DataFrame, pairs: list[tuple[str, str]] = PAIRS) -> pd.DataFrame:
    """
    Diebold-Mariano tests for each pair and forecast date, in normal times, then on all quarters.

    Parameters
    ----------
    results : pd.DataFrame
        Output of add_outcomes.
    pairs : list of tuple of str, default PAIRS
        Pairs (A, B). Pairs with a model absent from results are skipped.

    Returns
    -------
    pd.DataFrame
        One row per sample, pair and forecast date, with the output of dm_test. Dates are never pooled.
    """
    samples = {"Normal times": results[results["regime"] == "Normal times"], "All quarters": results}
    rows = []
    for sample, df in samples.items():
        squared = (df
            .assign(squared=lambda d: d["error"] ** 2)
            .pivot(index=["forecast", "quarter"], columns="model", values="squared")
        )
        for a, b in pairs:
            if a not in squared or b not in squared:
                continue
            for forecast in ["R1", "R2", "R3"]:
                d = (squared[a] - squared[b]).loc[forecast].sort_index()
                rows.append({"sample": sample, "A": a, "B": b, "forecast": forecast, **dm_test(d)})
    index = ["sample", "A", "B", "forecast"]
    columns = ["n", "mean_difference", "statistic", "p_value"]
    return pd.DataFrame(rows, columns=index + columns).set_index(index)


def dm_rejection_rate(quarters: pd.PeriodIndex, n_simulations: int = 5000, level: float = 0.05,
                      seed: int = SEED) -> float:
    """
    Share of rejections of dm_test when the two models are equally accurate. It should be close to level.

    Parameters
    ----------
    quarters : pd.PeriodIndex
        Quarters of the test, possibly with gaps.
    n_simulations : int, default 5000
        Number of simulated samples.
    level : float, default 0.05
        Level of the test.
    seed : int, default SEED
        Seed of the random draws.

    Returns
    -------
    float
        Share of p-values below level. The errors of both models are independent standard normal draws.
    """
    rng = np.random.default_rng(seed)
    rejections = 0
    for _ in range(n_simulations):
        errors_a = rng.standard_normal(len(quarters))
        errors_b = rng.standard_normal(len(quarters))
        d = pd.Series(errors_a ** 2 - errors_b ** 2, index=quarters)
        rejections += dm_test(d)["p_value"] < level
    return rejections / n_simulations

#=================================================================
# ACCURACY OVER TIME
#=================================================================
def cumulative_differences(results: pd.DataFrame, baseline: str = BASELINE) -> pd.DataFrame:
    """
    Cumulative sum of the squared error of the baseline minus the squared error of each model.

    The Covid quarters are cumulated separately, starting from 0: otherwise they would hide all the other quarters.

    Parameters
    ----------
    results : pd.DataFrame
        Output of add_outcomes.
    baseline : str, default BASELINE
        Reference model.

    Returns
    -------
    pd.DataFrame
        One row per model (without the baseline), quarter and forecast date, with columns model, quarter, forecast
        and cumulative. The curve rises when the model is more accurate than the baseline.
    """
    squared = results.assign(squared=lambda d: d["error"] ** 2, is_covid=lambda d: d["regime"] == "Covid")
    reference = (squared[squared["model"] == baseline]
        [["quarter", "forecast", "squared"]]
        .rename(columns={"squared": "squared_baseline"})
    )
    return (squared[squared["model"] != baseline]
        .merge(reference, on=["quarter", "forecast"], validate="many_to_one")
        .sort_values("quarter", kind="stable")
        .assign(
            difference=lambda d: d["squared_baseline"] - d["squared"],
            cumulative=lambda d: d.groupby(["model", "forecast", "is_covid"])["difference"].cumsum(),
        )
        [["model", "quarter", "forecast", "cumulative"]]
    )

#=================================================================
# VALIDATION
#=================================================================
def validation_snapshot(monthly: pd.DataFrame, gdp: pd.DataFrame, targets: pd.DataFrame, quarter: str,
                        forecast: str) -> tuple[pd.DataFrame, pd.Series, float]:
    """
    Cut the first snapshot (22 February 2007) to what would be known at R1, R2 or R3 of a validation quarter.

    The number of months known for each series is the one observed on the same forecast date of 2007Q1. Only the
    publication pattern of these dates is used, never their values.

    Parameters
    ----------
    monthly, gdp, targets : pd.DataFrame
        Contents of monthly.parquet, gdp.parquet and targets.parquet.
    quarter : str
        Validation quarter, from "2000Q1" to "2006Q4".
    forecast : str
        "R1", "R2" or "R3".

    Returns
    -------
    tuple
        - monthly indicators, indexed by month, NaN if not yet published;
        - GDP growth of the quarters before the validation quarter, for training;
        - GDP growth of the validation quarter, for scoring (from the first snapshot, not the second release).
    """
    first_day = targets["date"].min()
    is_pattern = (targets["quarter"] == "2007Q1") & (targets["forecast"] == forecast)
    pattern_day = targets.loc[is_pattern, "date"].item()
    n_months = 3 * (pd.Period("2007Q1") - pd.Period(quarter)).n  # months between the validation quarter and 2007Q1

    snapshot = monthly[monthly["date"] == first_day].set_index("period").drop(columns="date")
    pattern = monthly[monthly["date"] == pattern_day].set_index("period").drop(columns="date")
    cut = snapshot.copy()
    for series_id in snapshot:
        last_month = pattern[series_id].last_valid_index() - n_months
        cut[series_id] = snapshot[series_id].where(snapshot.index <= last_month)
    cut = cut.loc[:cut.last_valid_index()]  # drop the last months, unknown for all series

    growth = gdp[gdp["date"] == first_day].set_index("period")["growth"]
    return cut, growth[growth.index < quarter], growth[quarter]
