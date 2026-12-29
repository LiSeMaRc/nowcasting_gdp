"""
Comparison across models: tables and figures.
"""

#=================================================================
# IMPORTS
#=================================================================
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scripts.config import COLORWAY, DIV
from scripts.evaluation import BASELINE, CRISES
from scripts.utils import add_recessions

#=================================================================
# SETTINGS
#=================================================================
# One fixed style per model, in all figures
STYLES = {
    "Outcome": dict(color="#2b2b2b", width=2.5),
    "AR(1)": dict(color=COLORWAY[4], width=1.5, dash="dot"),
    "DFM": dict(color=COLORWAY[0], width=1.5),
    "Random forest": dict(color=COLORWAY[1], width=1.5),
    "LSTM": dict(color=COLORWAY[2], width=1.5),
    "SPF": dict(color=COLORWAY[3], width=1.5, dash="dash"),
}
GAIN_SCALE = DIV[::-1]  # teal = better than the baseline, burgundy = worse

#=================================================================
# ACCURACY BY DATE AND REGIME
#=================================================================
def plot_relative_rmsfe(relative: pd.DataFrame, title: str, baseline: str = BASELINE) -> go.Figure:
    """
    Heatmap of the gain over the baseline (1 - relative RMSFE), with one panel per regime.

    Parameters
    ----------
    relative : pd.DataFrame
        Output of relative_rmsfe.
    title : str
        Title of the figure.
    baseline : str, default BASELINE
        Reference model, not shown.

    Returns
    -------
    go.Figure
        One row per model and one column per forecast date. Positive (teal) = lower RMSFE than the baseline.
        Empty cell = no nowcast on that date.
    """
    gains = 1 - relative.drop(index=baseline, level="model")
    bound = gains.abs().max().max()
    regimes = ["Normal times", *CRISES]
    fig = make_subplots(rows=1, cols=len(regimes), subplot_titles=regimes, shared_yaxes=True, horizontal_spacing=0.03)
    for col, regime in enumerate(regimes, start=1):
        df = gains.loc[regime]
        fig.add_trace(go.Heatmap(z=df, x=df.columns, y=df.index, coloraxis="coloraxis", xgap=2, ygap=2,
                                 texttemplate="%{z:.0%}", hoverongaps=False), row=1, col=col)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", showline=False)
    fig.update_xaxes(ticks="", showline=False)
    fig.update_layout(title=title, height=350, margin=dict(l=120, t=90),
                      coloraxis=dict(colorscale=GAIN_SCALE, cmin=-bound, cmax=bound, colorbar_tickformat=".0%"))
    return fig

#=================================================================
# ACCURACY OVER TIME
#=================================================================
def plot_by_date(df: pd.DataFrame, value: str, recessions: pd.Series, panel_titles: dict[str, str], title: str,
                 y_title: str) -> go.Figure:
    """
    Plot one line per model, with one row per forecast date and the Covid quarters in a separate column.

    Parameters
    ----------
    df : pd.DataFrame
        Columns model, quarter, forecast and value.
    value : str
        Column to plot.
    recessions : pd.Series
        1 during recessions and 0 otherwise, indexed by month (PeriodIndex).
    panel_titles : dict of str to str
        Title of the row of each forecast date ("R1", "R2", "R3").
    title, y_title : str
        Titles of the figure and of the vertical axes.

    Returns
    -------
    go.Figure
        Figure with a vertical scale common to the three dates, but different for the Covid quarters.
    """
    quarters = pd.period_range(df["quarter"].min(), df["quarter"].max(), freq="Q")
    first, last = CRISES["Covid"]
    is_covid = (quarters >= first) & (quarters <= last)

    titles = []
    for panel_title in panel_titles.values():
        titles += [panel_title, "Covid (2020-2021)"]
    fig = make_subplots(rows=len(panel_titles), cols=2, column_widths=[0.78, 0.22], horizontal_spacing=0.07,
                        vertical_spacing=0.09, shared_yaxes="columns", subplot_titles=titles)

    in_legend = set()
    for row, forecast in enumerate(panel_titles, start=1):
        table = (df[df["forecast"] == forecast]
            .pivot(index="quarter", columns="model", values=value)
            .reindex(quarters)
        )
        panels = [table[~is_covid].reindex(quarters), table[is_covid]]  # Covid quarters are left empty in the first panel
        for col, panel in enumerate(panels, start=1):
            dates = panel.index.to_timestamp() + pd.Timedelta(days=45)  # middle of the quarter
            for model in STYLES:
                if model not in panel:
                    continue
                fig.add_trace(go.Scatter(x=dates, y=panel[model], name=model, mode="lines", line=STYLES[model],
                                         legendgroup=model, showlegend=model not in in_legend), row=row, col=col)
                in_legend.add(model)
            fig.update_xaxes(range=[panel.index[0].start_time, panel.index[-1].end_time], row=row, col=col)

    fig.update_xaxes(dtick="M12", tickformat="%Y", col=2)  # one label per year
    fig.update_yaxes(title_text=y_title, col=1)
    add_recessions(fig, recessions.loc[quarters[0].asfreq("M", "start"):quarters[-1].asfreq("M", "end")])
    fig.update_layout(title=title, width=1000, height=950, margin_t=100, legend_y=-0.05, hovermode="x unified")
    return fig


def plot_nowcasts(results: pd.DataFrame, accuracy: pd.DataFrame, relative: pd.DataFrame, recessions: pd.Series,
                  title: str) -> go.Figure:
    """
    Plot the nowcasts of all models against the outcome, with one row per forecast date.

    Parameters
    ----------
    results : pd.DataFrame
        Output of add_outcomes.
    accuracy : pd.DataFrame
        Output of accuracy_table.
    relative : pd.DataFrame
        Output of relative_rmsfe.
    recessions : pd.Series
        1 during recessions and 0 otherwise, indexed by month (PeriodIndex).
    title : str
        Title of the figure.

    Returns
    -------
    go.Figure
        Above each row: relative RMSFE and directional accuracy of each model in normal times.
    """
    outcome = (results
        .drop_duplicates(["quarter", "forecast"])
        .assign(model="Outcome", nowcast=lambda d: d["target"])
    )
    panel_titles = {}
    for forecast in ["R1", "R2", "R3"]:
        scores = []
        for model, share in accuracy["directional"].xs(("Normal times", forecast), level=("regime", "forecast")).items():
            ratio = relative.loc[("Normal times", model), forecast]
            scores.append(f"{model} {ratio:.2f} / {share:.0%}")
        panel_titles[forecast] = f"{forecast}<br><sup>{'  |  '.join(scores)}</sup>"

    fig = plot_by_date(pd.concat([outcome, results]), "nowcast", recessions, panel_titles, title, "% at an annual rate")
    fig.update_layout(title_subtitle_text="Above each panel: relative RMSFE / directional accuracy, in normal times",
                      margin_t=130)
    return fig


def plot_cumulative_differences(cumulative: pd.DataFrame, recessions: pd.Series, title: str) -> go.Figure:
    """
    Plot the cumulative squared error differences with the baseline, with one row per forecast date.

    Parameters
    ----------
    cumulative : pd.DataFrame
        Output of cumulative_differences.
    recessions : pd.Series
        1 during recessions and 0 otherwise, indexed by month (PeriodIndex).
    title : str
        Title of the figure.

    Returns
    -------
    go.Figure
        A curve rises when the model is more accurate than the baseline. The Covid quarters restart from 0.
    """
    panel_titles = {"R1": "R1", "R2": "R2", "R3": "R3"}
    fig = plot_by_date(cumulative, "cumulative", recessions, panel_titles, title, "Cumulative difference")
    fig.add_hline(y=0, row="all", col="all")
    return fig
