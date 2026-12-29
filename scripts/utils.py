"""
This file contains general helpers for the different steps of the projects, to plot and save results. 
"""

#=================================================================
# IMPORTS
#=================================================================
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

from scripts.config import COLORWAY, OUTPUT_DIR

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

    # One grey band per recession: consecutive months equal to 1
    in_recession = recessions.reindex(df.index).fillna(0) == 1
    for _, months in df.index[in_recession].to_series().groupby((~in_recession).cumsum()[in_recession]):
        fig.add_vrect(x0=months.iloc[0].start_time, x1=months.iloc[-1].end_time, row="all", col="all",
                      fillcolor="#8c8c8c", opacity=0.25, line_width=0, layer="below")

    fig.update_xaxes(range=[dates[0], dates[-1]])
    fig.update_layout(title=title, showlegend=False, height=180 * n_rows + 100)
    return fig
