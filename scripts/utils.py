"""
This file contains general helpers for the different steps of the projects, to plot and save results. 
"""

#=================================================================
# IMPORTS
#=================================================================
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

from scripts.config import COLORWAY, DIV, OUTPUT_DIR

#=================================================================
# SAVE RESULTS
#=================================================================
def save_fig(
        fig: go.Figure,
        name: str,
        subfolder: str | None = None,
        width: int | None = None,
        height: int | None = None,
        scale: float = 2,
    ) -> Path:
    """
    Save a plotly figure as a PNG file in OUTPUT_DIR or one of its subfolders.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure to save.
    name : str
        File name, without extension.
    subfolder : str or None, default None
        Subfolder of OUTPUT_DIR where the file is written; created if it does not exist. If None, the file is written directly in OUTPUT_DIR.
    width : int or None, default None
        Export width in pixels. If None, the figure's own width is used (template default).
    height : int or None, default None
        Export height in pixels. If None, the figure's own height is used (template default).
    scale : float, default 2
        Resolution multiplier: the PNG has (scale * width) x (scale * height) pixels, with an unchanged layout.

    Returns
    -------
    Path
        Path of the saved PNG file.
    """
    folder = Path(OUTPUT_DIR) / subfolder if subfolder else Path(OUTPUT_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.write_image(path, width=width, height=height, scale=scale)
    return path

def save_latex_table(
        df: pd.DataFrame,
        name: str,
        caption: str,
        subfolder: str | None = None,
        label: str | None = None,
        formats: dict[str, str] | None = None,
        col_names: dict[str, str] | None = None,
        index: bool = True,
        position: str = "htbp",
        print_code: bool = True,
    ) -> Path:
    """
    Export a DataFrame as a ready-to-paste LaTeX table (booktabs style).

    Parameters
    ----------
    df : pd.DataFrame
        Table to export.
    name : str
        File name, without extension; also used as the default label.
    caption : str
        Caption of the LaTeX table.
    subfolder : str or None, default None
        Subfolder of OUTPUT_DIR where the file is written; created if it does not exist. If None, the file is written directly in OUTPUT_DIR.
    label : str or None, default None
        LaTeX label, written as "tab:<label>". If None, `name` is used.
    formats : dict or None, default None
        Format string for each column, using the original column names, e.g. {"share": "{:.1%}", "n": "{:,.0f}"}.
    col_names : dict or None, default None
        Displayed name for each column, e.g. {"share_zeros": "Zeros"}.
    index : bool, default True
        Whether to keep the DataFrame index as the first column(s).
    position : str, default "htbp"
        LaTeX float placement specifier.
    print_code : bool, default True
        Whether to print the LaTeX code in the output.

    Returns
    -------
    Path
        Path of the saved .tex file.
    """
    folder = Path(OUTPUT_DIR) / subfolder if subfolder else Path(OUTPUT_DIR)
    folder.mkdir(parents=True, exist_ok=True)

    # Rename columns for display; map formats to the new names
    col_names = col_names or {}
    df_display = df.rename(columns=col_names)
    formats_display = {col_names.get(col, col): fmt for col, fmt in (formats or {}).items()}

    # Format values and escape LaTeX special characters (_, &, ...)
    styler = df_display.style.format(formats_display, escape="latex", na_rep="--")
    styler = styler.format_index(escape="latex", axis=0).format_index(escape="latex", axis=1)
    if not index:
        styler = styler.hide(axis="index")

    tex = styler.to_latex(
        caption=caption,
        label=f"tab:{label or name}",
        position=position,
        position_float="centering",
        hrules=True,                       # \toprule, \midrule, \bottomrule
        multirow_align="t",
    )
    # Escape % signs produced by percentage formats, without double-escaping
    tex = tex.replace("%", r"\%").replace(r"\\%", r"\%")

    path = folder / f"{name}.tex"
    path.write_text(tex, encoding="utf-8")
    if print_code:
        print(tex)
    return path


#=================================================================
# PLOT RESULTS
#=================================================================
def add_recessions(fig: go.Figure, recessions: pd.Series) -> None:
    """
    Shade the recessions in grey in all the panels of a figure.

    Parameters
    ----------
    fig : go.Figure
        Figure to modify, with dates on the horizontal axis.
    recessions : pd.Series
        1 during recessions and 0 otherwise, indexed by month (PeriodIndex).
    """
    in_recession = recessions == 1
    spells = (~in_recession).cumsum()[in_recession]  # same number for the consecutive months of one recession
    for _, months in spells.groupby(spells):
        fig.add_vrect(x0=months.index[0].start_time, x1=months.index[-1].end_time, row="all", col="all",
                      fillcolor="#8c8c8c", opacity=0.25, line_width=0, layer="below")

def plot_series(df: pd.DataFrame, recessions: pd.Series, title: str, n_cols: int = 3) -> go.Figure:
    """
    Plot each column of a table in its own panel, with recessions shaded in grey.

    Parameters
    ----------
    df : pd.DataFrame
        One column per series, indexed by month (PeriodIndex). Column names are used as panel titles.
    recessions : pd.Series
        1 during recessions and 0 otherwise, indexed by month (PeriodIndex).
    title : str
        Title of the figure.
    n_cols : int, default 3
        Number of panels per row.

    Returns
    -------
    go.Figure
        Figure with one panel per series, each with its own vertical scale.
    """
    n_rows = -(-df.shape[1] // n_cols)  # division rounded up
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=list(df.columns),
                        vertical_spacing=0.4 / n_rows, horizontal_spacing=0.06)
    dates = df.index.to_timestamp()
    for i, name in enumerate(df.columns):
        fig.add_trace(
            go.Scatter(x=dates, y=df[name], name=name, mode="lines", line=dict(color=COLORWAY[0], width=1.2)),
            row=i // n_cols + 1, col=i % n_cols + 1,
        )

    add_recessions(fig, recessions.loc[df.index[0]:df.index[-1]])
    fig.update_xaxes(range=[dates[0], dates[-1]])
    fig.update_layout(title=title, showlegend=False, height=180 * n_rows + 100)
    return fig

def plot_releases(df: pd.DataFrame, recessions: pd.Series, covid: tuple[str, str] = ("2020Q1", "2021Q4")) -> go.Figure:
    """
    Plot the successive estimates of GDP growth, with the Covid quarters in a separate panel (different scale).

    Parameters
    ----------
    df : pd.DataFrame
        Output of gdp_releases, with columns first, second, third and latest, indexed by quarter (PeriodIndex).
    recessions : pd.Series
        1 during recessions and 0 otherwise, indexed by month (PeriodIndex).
    covid : tuple of str, default ("2020Q1", "2021Q4")
        First and last quarters of the separate panel.

    Returns
    -------
    go.Figure
        Figure with the latest estimate as a line and the three releases as markers.
    """
    is_covid = (df.index >= covid[0]) & (df.index <= covid[1])
    panels = [df[~is_covid].reindex(df.index), df[is_covid]]  # Covid quarters are left empty in the first panel
    styles = {
        "latest": dict(name="Latest estimate", mode="lines", line=dict(color=COLORWAY[0], width=2)),
        "first": dict(name="First release", mode="markers", marker=dict(color=COLORWAY[1], symbol="circle", size=7)),
        "second": dict(name="Second release (target)", mode="markers",
                       marker=dict(color=COLORWAY[2], symbol="diamond", size=7)),
        "third": dict(name="Third release", mode="markers",
                      marker=dict(color="#2b2b2b", symbol="x-thin-open", size=6, line_width=1.5)),
    }
    fig = make_subplots(rows=1, cols=2, column_widths=[0.78, 0.22], horizontal_spacing=0.07,
                        subplot_titles=["Without Covid quarters", f"Covid ({covid[0][:4]}-{covid[1][:4]})"])
    for col, panel in enumerate(panels, start=1):
        dates = panel.index.to_timestamp() + pd.Timedelta(days=45)  # middle of the quarter
        for release, style in styles.items():
            fig.add_trace(go.Scatter(x=dates, y=panel[release], showlegend=col == 1, legendgroup=release, **style),
                          row=1, col=col)
        fig.update_xaxes(range=[panel.index[0].start_time, panel.index[-1].end_time], row=1, col=col)

    fig.update_xaxes(dtick="M12", tickformat="%Y", row=1, col=2)  # one label per year
    add_recessions(fig, recessions.loc[df.index[0].start_time.to_period("M"):df.index[-1].end_time.to_period("M")])
    fig.update_yaxes(title_text="% at an annual rate", row=1, col=1)
    fig.update_layout(title="Real GDP growth: three releases and latest estimate", width=1000, height=480,
                      margin_t=90, hovermode="x unified")
    return fig

def plot_ragged_edge(snapshots: dict[str, pd.DataFrame], months: pd.PeriodIndex, title: str) -> go.Figure:
    """
    Show which months are known on successive forecast dates, with one panel per date.

    Parameters
    ----------
    snapshots : dict of str to pd.DataFrame
        Monthly snapshots in chronological order, by panel title. The first one is not plotted: it is only used to
        find what is new on the second one.
    months : pd.PeriodIndex
        Months to show.
    title : str
        Title of the figure.

    Returns
    -------
    go.Figure
        Figure with one row per series and one column per month in each panel.
    """
    colors = {"Not yet published": "#eeeeec", "Already known": COLORWAY[1], "New since the previous date": COLORWAY[0]}
    known = [df.reindex(months).notna().astype(int) for df in snapshots.values()]
    names = list(snapshots)[1:]
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, shared_yaxes=True, horizontal_spacing=0.03)
    for col in range(1, len(known)):
        state = known[col] + (known[col] > known[col - 1])  # 0: not published, 1: already known, 2: new
        fig.add_trace(
            go.Heatmap(z=state.T, x=months.strftime("%b"), y=state.columns, zmin=0, zmax=2, showscale=False,
                       colorscale=list(colors.values()), xgap=2, ygap=2),
            row=1, col=col,
        )
    for name, color in colors.items():  # empty points, only used for the legend
        fig.add_trace(go.Scatter(x=[None], y=[None], name=name, mode="markers",
                                 marker=dict(color=color, symbol="square", size=12)), row=1, col=1)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", showline=False)
    fig.update_xaxes(ticks="", showline=False)
    fig.update_layout(title=title, height=560, margin=dict(l=190, t=90), legend_y=-0.08)
    return fig


def plot_delays(df: pd.DataFrame, title: str, forecast_day: int = 22) -> go.Figure:
    """
    Plot the publication delay of each series, sorted, with a line on the forecast day.

    Parameters
    ----------
    df : pd.DataFrame
        Output of publication_delays (index used as labels).
    title : str
        Title of the figure.
    forecast_day : int, default 22
        Day of the month of our forecast dates.

    Returns
    -------
    go.Figure
        Figure with the median as a point and the 10th-90th percentiles as a bar.
    """
    df = df.sort_values("median", ascending=False)
    fig = go.Figure(go.Scatter(
        x=df["median"], y=df.index, mode="markers", marker=dict(color=COLORWAY[0], size=9),
        error_x=dict(array=df["p90"] - df["median"], arrayminus=df["median"] - df["p10"],
                     color=COLORWAY[1], thickness=2, width=0),
    ))
    fig.add_vline(x=forecast_day, annotation_text="Forecast date (22nd)", annotation_position="top")
    fig.update_xaxes(title_text="Days after the end of the month")
    fig.update_layout(title=title, height=560, margin=dict(l=190, t=90))
    return fig


def plot_first_latest(tables: dict[str, pd.DataFrame], recessions: pd.Series, title: str) -> go.Figure:
    """
    Compare the first published growth of several series with today's value, with one panel per series.

    Parameters
    ----------
    tables : dict of str to pd.DataFrame
        Output of first_and_latest_growth for each series, by panel title.
    recessions : pd.Series
        1 during recessions and 0 otherwise, indexed by month (PeriodIndex).
    title : str
        Title of the figure.

    Returns
    -------
    go.Figure
        Figure with two lines per panel.
    """
    fig = make_subplots(rows=1, cols=len(tables), subplot_titles=list(tables), horizontal_spacing=0.06)
    for col, df in enumerate(tables.values(), start=1):
        for column, name, color in [("latest", "Latest value", COLORWAY[0]), ("first", "First published", COLORWAY[1])]:
            fig.add_trace(go.Scatter(x=df.index.to_timestamp(), y=df[column], name=name, mode="lines",
                                     line=dict(color=color), showlegend=col == 1, legendgroup=name), row=1, col=col)
    add_recessions(fig, recessions.loc[df.index[0]:df.index[-1]])
    fig.update_yaxes(title_text="Monthly growth (%)", row=1, col=1)
    fig.update_layout(title=title, width=1000, height=400, margin_t=90)
    return fig


def plot_correlations(df: pd.DataFrame, title: str, x_title: str) -> go.Figure:
    """
    Heatmap of correlations, with the values written in the cells.

    Parameters
    ----------
    df : pd.DataFrame
        Correlations, one row per series.
    title : str
        Title of the figure.
    x_title : str
        Title of the horizontal axis.

    Returns
    -------
    go.Figure
        Heatmap with a diverging colour scale from -1 to 1, centred on 0.
    """
    fig = go.Figure(go.Heatmap(z=df, x=df.columns, y=df.index, colorscale=DIV, zmin=-1, zmax=1, xgap=2, ygap=2,
                               texttemplate="%{z:.2f}", colorbar=dict(title="Correlation", thickness=12, outlinewidth=0)))
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", showline=False)
    fig.update_xaxes(title_text=x_title, dtick=1, ticks="", showline=False)
    fig.update_layout(title=title, height=620, margin_l=190)
    return fig


def plot_phases(indicators: pd.DataFrame, gdp: pd.Series, recession: pd.Series, title: str) -> go.Figure:
    """
    Plot GDP growth against each indicator, with one fitted line for expansions and one for recessions.

    Parameters
    ----------
    indicators : pd.DataFrame
        One column per quarterly indicator (column names are used as axis titles).
    gdp : pd.Series
        GDP growth, with the same index as indicators.
    recession : pd.Series
        1 during recessions and 0 otherwise, with the same index as indicators.
    title : str
        Title of the figure.

    Returns
    -------
    go.Figure
        Figure with one panel per indicator, two per row.
    """
    n_rows = -(-indicators.shape[1] // 2)
    fig = make_subplots(rows=n_rows, cols=2, vertical_spacing=0.3 / n_rows, horizontal_spacing=0.1)
    styles = [("Expansion", 0, COLORWAY[1], "circle"), ("Recession", 1, COLORWAY[0], "diamond")]
    for i, name in enumerate(indicators):
        position = dict(row=i // 2 + 1, col=i % 2 + 1)
        for phase, value, color, symbol in styles:
            both = pd.DataFrame({"x": indicators[name], "y": gdp})[recession == value].dropna().sort_values("x")
            slope, intercept = np.polyfit(both["x"], both["y"], 1)
            fig.add_trace(go.Scatter(x=both["x"], y=both["y"], name=phase, mode="markers", showlegend=i == 0,
                                     text=both.index.astype(str), legendgroup=phase,
                                     marker=dict(color=color, symbol=symbol, size=7)), **position)
            fig.add_trace(go.Scatter(x=both["x"], y=intercept + slope * both["x"], mode="lines", showlegend=False,
                                     legendgroup=phase, line=dict(color=color)), **position)
        fig.update_xaxes(title_text=name, **position)
    fig.update_yaxes(title_text="GDP growth (%)", col=1)
    fig.update_layout(title=title, height=330 * n_rows + 60, legend_y=-0.14)
    return fig
