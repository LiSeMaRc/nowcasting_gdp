"""
Data: download, forecast calendar, real-time snapshots, preprocessing.
"""

#=================================================================
# IMPORTS
#=================================================================
import io
import json
import os
import warnings
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

import scripts.config  # loads .env, hence FRED_API_KEY

#=================================================================
# SERIES
#=================================================================
# ALFRED code: block. Documentation of each series: https://fred.stlouisfed.org/series/<code>
SERIES = {
    "GDPC1": "Target",                       # real GDP, quarterly
    "CPIAUCSL": "Deflator",                  # consumer price index
    "PCEPI": "Deflator",                     # price index of consumption, for PCE only
    "PAYEMS": "Labour",                      # payrolls
    "UNRATE": "Labour",                      # unemployment rate
    "AWHI": "Labour",                        # total hours
    "CIVPART": "Labour",                     # participation rate
    "CE16OV": "Labour",                      # household employment
    "PCE": "Consumption",                    # nominal consumption, to deflate by PCEPI
    "RSAFS": "Consumption",                  # retail sales, to deflate
    "ALTSALES": "Consumption",               # vehicle sales
    "PSAVERT": "Consumption",                # saving rate
    "UMCSENT": "Consumption",                # consumer sentiment
    "INDPRO": "Production and inventories",  # industrial production
    "TCU": "Production and inventories",     # capacity utilisation
    "NEWORDER": "Production and inventories",  # core capital goods orders, to deflate
    "ISRATIO": "Production and inventories",   # inventories-to-sales ratio
    "HOUST": "Housing",                      # housing starts
    "PERMIT": "Housing",                     # building permits
    "BOPGEXP": "Trade",                      # exports of goods, to deflate
    "BOPGIMP": "Trade",                      # imports of goods, to deflate
}

# Short names of the 18 indicators, for tables and figures
NAMES = {
    "PAYEMS": "Payrolls",
    "UNRATE": "Unemployment rate",
    "AWHI": "Total hours",
    "CIVPART": "Participation rate",
    "CE16OV": "Household employment",
    "PCE": "Real consumption",
    "RSAFS": "Real retail sales",
    "ALTSALES": "Vehicle sales",
    "PSAVERT": "Saving rate",
    "UMCSENT": "Consumer sentiment",
    "INDPRO": "Industrial production",
    "TCU": "Capacity utilisation",
    "NEWORDER": "Real capital goods orders",
    "ISRATIO": "Inventories-to-sales ratio",
    "HOUST": "Housing starts",
    "PERMIT": "Building permits",
    "BOPGEXP": "Real exports of goods",
    "BOPGIMP": "Real imports of goods",
}

#=================================================================
# DOWNLOAD
#=================================================================
FRED_URL = "https://api.stlouisfed.org/fred/"
MAX_ROWS = 100_000  # maximum number of rows the API returns per request


def fred_request(endpoint: str, series_id: str, **params) -> dict:
    """
    Call one endpoint of the FRED API for one series, over all vintages.

    Parameters
    ----------
    endpoint : str
        End of the API address, e.g. "series/observations".
    series_id : str
        ALFRED code of the series, e.g. "GDPC1".
    **params
        Other parameters of the endpoint, e.g. limit=1000.

    Returns
    -------
    dict
        Content of the API response.
    """
    params = {
        "series_id": series_id,
        "realtime_start": "1776-07-04",  # earliest and latest dates of the API: all vintages
        "realtime_end": "9999-12-31",
        "file_type": "json",
        "api_key": os.environ["FRED_API_KEY"],
        **params,
    }
    # urllib uses the certificates of the operating system (those bundled with requests can be rejected)
    with urlopen(f"{FRED_URL}{endpoint}?{urlencode(params)}", timeout=60) as response:
        return json.load(response)


def download_vintages(series_id: str) -> pd.DataFrame:
    """
    Download every value ever displayed by ALFRED for one series, with its display period.

    Parameters
    ----------
    series_id : str
        ALFRED code of the series, e.g. "GDPC1".

    Returns
    -------
    pd.DataFrame
        One row per observation date and displayed value, sorted by date then realtime_start, with columns:
        - date: first day of the period described (month or quarter);
        - realtime_start: first day the value was displayed;
        - realtime_end: last day the value was displayed, NaT if it is still displayed today;
        - value: value of the series in the units of that vintage, NaN if ALFRED displays it as missing.
    """
    # https://fred.stlouisfed.org/docs/api/fred/series_observations.html
    content = fred_request("series/observations", series_id, limit=MAX_ROWS)
    if content["count"] > MAX_ROWS:
        raise ValueError(f"{series_id}: {content['count']} rows, but only {MAX_ROWS} were returned")

    return (pd.DataFrame(content["observations"])
        .replace({"value": {".": None}, "realtime_end": {"9999-12-31": None}})
        .assign(
            date=lambda d: pd.to_datetime(d["date"]),
            realtime_start=lambda d: pd.to_datetime(d["realtime_start"]),
            realtime_end=lambda d: pd.to_datetime(d["realtime_end"]),
            value=lambda d: pd.to_numeric(d["value"]),
        )
        .sort_values(["date", "realtime_start"], ignore_index=True)
        [["date", "realtime_start", "realtime_end", "value"]]
    )


def download_info(series_id: str) -> pd.DataFrame:
    """
    Download the description of one series, as displayed by ALFRED over time.

    Parameters
    ----------
    series_id : str
        ALFRED code of the series, e.g. "GDPC1".

    Returns
    -------
    pd.DataFrame
        One row per version of the description, from the oldest to the current one, with columns realtime_start,
        realtime_end (NaT for the current version), title, units, frequency ("M" or "Q") and
        seasonal_adjustment ("SA", "SAAR" or "NSA").
    """
    # https://fred.stlouisfed.org/docs/api/fred/series.html
    content = fred_request("series", series_id)
    return (pd.DataFrame(content["seriess"])  # "seriess" is the spelling of the API
        .replace({"realtime_end": {"9999-12-31": None}})
        .assign(
            realtime_start=lambda d: pd.to_datetime(d["realtime_start"]),
            realtime_end=lambda d: pd.to_datetime(d["realtime_end"]),
        )
        .sort_values("realtime_start", ignore_index=True)
        [["realtime_start", "realtime_end", "title", "units", "frequency_short", "seasonal_adjustment_short"]]
        .rename(columns=lambda c: c.removesuffix("_short"))
    )


# Source: Philadelphia Fed, https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters
SPF_URL = ("https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/"
           "survey-of-professional-forecasters/data-files/files/median_rgdp_growth.xlsx")


def download_spf() -> pd.DataFrame:
    """
    Download the median nowcast of real GDP growth of the Survey of Professional Forecasters (SPF).

    Returns
    -------
    pd.DataFrame
        One row per survey, with columns:
        - quarter: quarter of the survey, which is also the quarter nowcast;
        - spf: median nowcast, in % at an annual rate, converted from a compounded rate g to a log growth rate
          with 100 x ln(1 + g / 100), like our target.
    """
    request = Request(SPF_URL, headers={"User-Agent": "Mozilla/5.0"})  # the site refuses requests without a browser name
    with urlopen(request, timeout=60) as response:
        content = response.read()
    return (pd.read_excel(io.BytesIO(content))
        .assign(
            quarter=lambda d: pd.PeriodIndex.from_fields(year=d["YEAR"], quarter=d["QUARTER"], freq="Q"),
            spf=lambda d: 100 * np.log(1 + d["DRGDP2"] / 100),  # DRGDP2: growth in the quarter of the survey
        )
        [["quarter", "spf"]]
    )

#=================================================================
# COVERAGE
#=================================================================
def displayed_on(df: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """
    Keep the rows displayed by ALFRED on a given day.

    Parameters
    ----------
    df : pd.DataFrame
        Output of download_vintages or download_info.
    day : pd.Timestamp
        Day on which we look at the data.

    Returns
    -------
    pd.DataFrame
        Rows of df such that realtime_start <= day <= realtime_end (NaT: still displayed today).
    """
    still_displayed = (df["realtime_end"] >= day) | df["realtime_end"].isna()
    return df[(df["realtime_start"] <= day) & still_displayed]


def coverage(vintages: pd.DataFrame, info: pd.DataFrame, first_day: pd.Timestamp, last_day: pd.Timestamp) -> dict:
    """
    Summarise the units and the coverage of one series on the first and last forecast dates.

    Parameters
    ----------
    vintages : pd.DataFrame
        Output of download_vintages.
    info : pd.DataFrame
        Output of download_info.
    first_day, last_day : pd.Timestamp
        First and last forecast dates.

    Returns
    -------
    dict
        - title, units, frequency, seasonal_adjustment: current description;
        - n_units: number of different units displayed between first_day and last_day;
        - first_vintage, last_vintage: first and last vintage dates;
        - covered: whether vintages start before first_day;
        - max_wait: longest time between two vintages from first_day to last_day, in days;
        - start_<year>, end_<year>, gaps_<year>: first and last periods displayed on first_day and on last_day,
          and number of missing periods between them.
    """
    current = info.iloc[-1]
    dates = vintages["realtime_start"].drop_duplicates().sort_values()
    summary = {
        **current[["title", "units", "frequency", "seasonal_adjustment"]],
        "n_units": info.query("realtime_start <= @last_day and not realtime_end < @first_day")["units"].nunique(),
        "first_vintage": dates.min(),
        "last_vintage": dates.max(),
        "covered": dates.min() <= first_day,
        "max_wait": dates[dates.between(first_day, last_day)].diff().dt.days.max(),
    }
    for day in [first_day, last_day]:
        periods = (displayed_on(vintages, day)
            .dropna(subset=["value"])["date"]
            .dt.to_period(current["frequency"])
        )
        start, end = periods.min(), periods.max()
        expected = 0 if periods.empty else len(pd.period_range(start, end))
        summary |= {
            f"start_{day.year}": start,
            f"end_{day.year}": end,
            f"gaps_{day.year}": expected - len(periods),
        }
    return summary

#=================================================================
# CALENDAR
#=================================================================
def forecast_calendar(first_quarter: str, last_quarter: str) -> pd.DataFrame:
    """
    Build the calendar of forecast dates: three per target quarter, on the 22nd of the month.

    Parameters
    ----------
    first_quarter, last_quarter : str
        First and last target quarters, e.g. "2007Q1".

    Returns
    -------
    pd.DataFrame
        One row per forecast date, in chronological order, with columns:
        - quarter: target quarter;
        - forecast: "R1" (month 2 of the quarter), "R2" (month 3) or "R3" (month after the quarter);
        - date: the 22nd of that month, or the following Monday if it falls on a weekend.
    """
    months_after_start = {"R1": 1, "R2": 2, "R3": 3}  # months between the first month of the quarter and the forecast
    quarters = pd.period_range(first_quarter, last_quarter, freq="Q")
    return (pd.MultiIndex.from_product([quarters, months_after_start], names=["quarter", "forecast"])
        .to_frame(index=False)
        .assign(
            month=lambda d: d["quarter"].dt.asfreq("M", how="start") + d["forecast"].map(months_after_start),
            date=lambda d: d["month"].dt.to_timestamp() + pd.Timedelta(days=21) + pd.offsets.BDay(0),  # BDay(0): weekend -> Monday
        )
        .drop(columns="month")
    )

#=================================================================
# SNAPSHOTS
#=================================================================
def snapshot(vintages: dict[str, pd.DataFrame], day: pd.Timestamp, start: str, frequency: str = "M") -> pd.DataFrame:
    """
    Build the table of the values displayed by ALFRED on a given day, for series of the same frequency.

    Parameters
    ----------
    vintages : dict of str to pd.DataFrame
        Output of download_vintages for each series, by ALFRED code.
    day : pd.Timestamp
        Forecast date.
    start : str
        First period to keep, e.g. "1978-12".
    frequency : str, default "M"
        Frequency of the series: "M" (monthly) or "Q" (quarterly).

    Returns
    -------
    pd.DataFrame
        One row per period and one column per series, in the units displayed on that day. A value not yet
        published on that day is NaN.
    """
    columns = {}
    for series_id, df in vintages.items():
        columns[series_id] = displayed_on(df, day).set_index("date")["value"]
    return (pd.DataFrame(columns)  # aligns the series on their dates
        .sort_index()
        .to_period(frequency)
        .loc[start:]
        .rename_axis("period")
    )

#=================================================================
# PREPROCESSING
#=================================================================
# Nominal series: price index used to deflate it
DEFLATORS = {
    "PCE": "PCEPI",
    "RSAFS": "CPIAUCSL",
    "NEWORDER": "CPIAUCSL",
    "BOPGEXP": "CPIAUCSL",
    "BOPGIMP": "CPIAUCSL",
}


def deflate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the nominal series of one monthly snapshot into real terms.

    Each nominal series is divided by the price index displayed on the same day (base 100). If the last months of
    the price index are not yet published, its last value is carried forward.

    Parameters
    ----------
    df : pd.DataFrame
        Output of snapshot, with the nominal series and the price indices of DEFLATORS.

    Returns
    -------
    pd.DataFrame
        Same table, where the nominal series are replaced by real ones (same column names) and the price indices
        are dropped.
    """
    real = df.copy()
    for nominal, price in DEFLATORS.items():
        real[nominal] = 100 * df[nominal] / df[price].ffill()
    return real.drop(columns=set(DEFLATORS.values()))


# Transformation codes: 2 = first difference, 4 = log, 5 = log difference
# Source: McCracken and Ng (2016), "FRED-MD: A Monthly Database for Macroeconomic Research", appendix
TRANSFORMATIONS = {
    "PAYEMS": 5,
    "UNRATE": 2,
    "AWHI": 5,      # not in the appendix, our choice: volume, like employment
    "CIVPART": 2,   # not in the appendix, our choice: rate, like unemployment
    "CE16OV": 5,
    "PCE": 5,       # real consumption, code of DPCERA3M086SBEA
    "RSAFS": 5,     # code of RETAILx (nominal in the paper, real here)
    "ALTSALES": 5,  # not in the appendix, our choice: volume, like retail sales
    "PSAVERT": 2,   # not in the appendix, our choice: rate
    "UMCSENT": 2,   # code of UMCSENTx
    "INDPRO": 5,
    "TCU": 2,       # code of CUMFNS (manufacturing only)
    "NEWORDER": 5,  # code of ANDENOx (includes aircraft)
    "ISRATIO": 2,   # code of ISRATIOx
    "HOUST": 4,
    "PERMIT": 4,
    "BOPGEXP": 5,   # not in the appendix, our choice: volume
    "BOPGIMP": 5,   # not in the appendix, our choice: volume
}


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the code of TRANSFORMATIONS to each series of one deflated snapshot.

    Parameters
    ----------
    df : pd.DataFrame
        Output of deflate.

    Returns
    -------
    pd.DataFrame
        Same table without its first month, lost to differencing. Units: change in the units of the series (code 2),
        log (code 4), monthly growth in % (code 5: log difference x 100).
    """
    transformed = df.copy()
    for series_id, code in TRANSFORMATIONS.items():
        if code == 2:
            transformed[series_id] = df[series_id].diff()
        elif code == 4:
            transformed[series_id] = np.log(df[series_id])
        elif code == 5:
            transformed[series_id] = 100 * np.log(df[series_id]).diff()
        else:
            raise ValueError(f"{series_id}: unknown code {code}")
    return transformed.iloc[1:]


def stationarity_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Test the stationarity of each series with the ADF and KPSS tests (with a constant).

    Parameters
    ----------
    df : pd.DataFrame
        One column per series; missing values are dropped.

    Returns
    -------
    pd.DataFrame
        One row per series, with the number of observations and the p-values:
        - adf: H0 = unit root, a low p-value supports stationarity;
        - kpss: H0 = stationarity, a low p-value rejects it (statsmodels bounds it between 0.01 and 0.10).
    """
    rows = []
    for series_id in df:
        values = df[series_id].dropna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # warning displayed when the KPSS p-value reaches its bounds
            rows.append({
                "series": series_id,
                "n": len(values),
                "adf": adfuller(values)[1],
                "kpss": kpss(values, nlags="auto")[1],
            })
    return pd.DataFrame(rows).set_index("series")


# Series starting in 1992: older source (ALFRED code) and the vintage of this source that we use
EARLY_SOURCES = {
    "RSAFS": ("RETAIL", "2001-05-11"),             # last vintage of the discontinued series
    "NEWORDER": ("NEWORDER", "2001-05-02"),        # last vintage before the change of classification
    "ISRATIO": ("ISRATIO", "2001-05-14"),          # last vintage before the change of classification
    "BOPGEXP": ("XTEXVA01USM667S", "2013-06-03"),  # first vintage available
    "BOPGIMP": ("XTIMVA01USM667S", "2013-06-03"),  # first vintage available
}


def fill_early_history(df: pd.DataFrame, raw: pd.DataFrame, early: pd.DataFrame) -> pd.DataFrame:
    """
    Fill the first months of the series of EARLY_SOURCES in one transformed snapshot, with an older source.

    The older source is deflated (by the price index of the same snapshot) and transformed like the current series.
    We join growth rates (or changes), never levels. Only the months before the first value of the current series
    are filled: no value of the snapshot is replaced, and unpublished recent months stay missing.

    Parameters
    ----------
    df : pd.DataFrame
        Transformed snapshot, output of transform.
    raw : pd.DataFrame
        Same snapshot before deflation, output of snapshot.
    early : pd.DataFrame
        Levels of the older sources, one column per series, named after the current series.

    Returns
    -------
    pd.DataFrame
        Transformed snapshot with a complete early history.
    """
    old = transform(deflate(raw.assign(**early)))  # same snapshot, with the older sources instead of the current series
    filled = df.copy()
    for series_id in early:
        is_before = df.index < df[series_id].first_valid_index()
        filled[series_id] = df[series_id].mask(is_before, old[series_id])
    return filled

#=================================================================
# GDP
#=================================================================
# Quarters for which one "initial" estimate replaced the first two releases (shutdown of December 2018 - January 2019)
SINGLE_RELEASE = [pd.Period("2018Q4")]


def gdp_growth(levels: pd.Series) -> pd.Series:
    """
    Quarterly growth of GDP at an annual rate, in %: 400 x (ln Y_q - ln Y_q-1).

    Parameters
    ----------
    levels : pd.Series
        GDP levels displayed on the same day, one per quarter.

    Returns
    -------
    pd.Series
        Growth rates; the first quarter is lost.
    """
    return 400 * np.log(levels).diff().iloc[1:]


def gdp_releases(vintages: pd.DataFrame, quarters: pd.PeriodIndex) -> pd.DataFrame:
    """
    Growth of each quarter in its first, second and third releases, and in the latest vintage.

    The first release is the first vintage that displays the quarter, the second and third releases are the next two
    vintages. Both levels of a growth rate come from the same vintage. For SINGLE_RELEASE, the "initial" estimate is
    used as first and second release, and the next vintage is the third release.

    Parameters
    ----------
    vintages : pd.DataFrame
        Output of download_vintages for GDP.
    quarters : pd.PeriodIndex
        Quarters of interest.

    Returns
    -------
    pd.DataFrame
        One row per quarter, with columns first_date, second_date, third_date, first, second (our target), third
        and latest.
    """
    df = vintages.dropna(subset=["value"])
    release_dates = df["realtime_start"].drop_duplicates().sort_values()
    first_dates = df.groupby("date")["realtime_start"].min().to_period("Q")

    rows = []
    for quarter in quarters:
        next_dates = release_dates[release_dates >= first_dates[quarter]]
        positions = [0, 0, 1] if quarter in SINGLE_RELEASE else [0, 1, 2]
        first, second, third = next_dates.iloc[positions]
        row = {"quarter": quarter, "first_date": first, "second_date": second, "third_date": third}
        for name, day in {"first": first, "second": second, "third": third, "latest": release_dates.iloc[-1]}.items():
            levels = snapshot({"GDPC1": df}, day, str(quarter - 1), "Q")["GDPC1"]
            row[name] = gdp_growth(levels)[quarter]
        rows.append(row)
    return pd.DataFrame(rows).set_index("quarter")

#=================================================================
# DESCRIPTIVE STATISTICS
#=================================================================
def publication_delays(vintages: dict[str, pd.DataFrame], first_month: str, last_month: str) -> pd.DataFrame:
    """
    Number of days between the end of each month and the first day its value was displayed by ALFRED.

    Parameters
    ----------
    vintages : dict of str to pd.DataFrame
        Output of download_vintages for each monthly series, by ALFRED code.
    first_month, last_month : str
        First and last months used, e.g. "2007-01".

    Returns
    -------
    pd.DataFrame
        One row per series, with the median delay and its 10th and 90th percentiles (columns median, p10, p90).
    """
    rows = []
    for series_id, df in vintages.items():
        first_day = (df.dropna(subset=["value"])
            .groupby("date")["realtime_start"].min()
            .to_period("M")
            .loc[first_month:last_month]
        )
        delay = (first_day - first_day.index.to_timestamp(how="end").normalize()).dt.days
        rows.append({"series": series_id, "median": delay.median(), "p10": delay.quantile(0.1), "p90": delay.quantile(0.9)})
    return pd.DataFrame(rows).set_index("series")


def first_and_latest_growth(vintages: pd.DataFrame, first_month: str, last_month: str) -> pd.DataFrame:
    """
    Monthly growth of one series (%), as first published and as displayed today.

    Parameters
    ----------
    vintages : pd.DataFrame
        Output of download_vintages for one monthly series.
    first_month, last_month : str
        First and last months, e.g. "2007-01".

    Returns
    -------
    pd.DataFrame
        One row per month, with columns first and latest. Both levels of a growth rate come from the same vintage.
    """
    df = vintages.dropna(subset=["value"])
    first_days = df.groupby("date")["realtime_start"].min().to_period("M")
    rows = []
    for month in pd.period_range(first_month, last_month, freq="M"):
        row = {"period": month}
        for name, day in {"first": first_days[month], "latest": df["realtime_start"].max()}.items():
            levels = snapshot({"level": df}, day, str(month - 1))["level"]
            row[name] = 100 * np.log(levels[month] / levels[month - 1])
        rows.append(row)
    return pd.DataFrame(rows).set_index("period")


def quarterly_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average of the three months of each quarter; a quarter with a missing month is missing.

    Parameters
    ----------
    df : pd.DataFrame
        One column per monthly series, indexed by month (PeriodIndex).

    Returns
    -------
    pd.DataFrame
        Same columns, indexed by quarter (PeriodIndex).
    """
    return df.groupby(df.index.asfreq("Q")).agg(lambda values: values.mean(skipna=False))


def lead_lag_correlations(indicators: pd.DataFrame, gdp: pd.Series, max_lag: int = 4) -> pd.DataFrame:
    """
    Correlation of GDP growth with each indicator, from max_lag quarters earlier to max_lag quarters later.

    Parameters
    ----------
    indicators : pd.DataFrame
        One column per quarterly indicator. All quarters must be present (NaN if excluded).
    gdp : pd.Series
        GDP growth, with the same index as indicators.
    max_lag : int, default 4
        Maximum number of quarters.

    Returns
    -------
    pd.DataFrame
        One row per indicator and one column per shift k: correlation between GDP growth in quarter q and the
        indicator in quarter q + k. A high correlation for k < 0 means that the indicator moves before GDP.
    """
    correlations = {}
    for k in range(-max_lag, max_lag + 1):
        correlations[k] = indicators.shift(-k).corrwith(gdp)
    return pd.DataFrame(correlations)


def phase_statistics(indicators: pd.DataFrame, gdp: pd.Series, recession: pd.Series) -> pd.DataFrame:
    """
    Correlation and slope between GDP growth and each indicator, in expansions and in recessions.

    Parameters
    ----------
    indicators : pd.DataFrame
        One column per quarterly indicator.
    gdp : pd.Series
        GDP growth, with the same index as indicators.
    recession : pd.Series
        1 during recessions and 0 otherwise, with the same index as indicators.

    Returns
    -------
    pd.DataFrame
        One row per indicator. Slopes are in points of GDP growth for a rise of the indicator by one standard
        deviation (computed over all quarters), so that they can be compared across indicators.
    """
    standardised = (indicators - indicators.mean()) / indicators.std()
    rows = []
    for series_id in indicators:
        row = {"series": series_id}
        for phase, value in {"expansion": 0, "recession": 1}.items():
            both = pd.DataFrame({"x": standardised[series_id], "y": gdp})[recession == value].dropna()
            row[f"corr_{phase}"] = both["x"].corr(both["y"])
            row[f"slope_{phase}"] = np.polyfit(both["x"], both["y"], 1)[0]
        rows.append(row)
    return pd.DataFrame(rows).set_index("series")[["corr_expansion", "corr_recession", "slope_expansion", "slope_recession"]]
