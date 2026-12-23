"""Plotly helpers with one consistent visual style."""
from __future__ import annotations

import plotly.graph_objects as go

TEAL, RUST, GREY, INK = "#0f7b8f", "#b3541e", "#aab3b7", "#1a1d1f"
MUTED, GRID = "#8a9296", "rgba(26,29,31,0.08)"
COLORWAY = [TEAL, RUST, "#5b6469", "#7fb3bf", "#d9a47f", "#aab3b7"]


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    """One look for every chart: quiet hairline grid, muted ticks, left-aligned 14px title, accent only where it carries meaning."""
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=44, b=8), plot_bgcolor="white", paper_bgcolor="white", colorway=COLORWAY,
                      font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=12),
                      title=dict(font=dict(size=14, color=INK), x=0, xanchor="left"),
                      legend=dict(orientation="h", y=-0.22, font=dict(size=11, color=MUTED)),
                      hoverlabel=dict(font=dict(family="IBM Plex Sans, sans-serif", size=12), bgcolor="white", bordercolor=GRID))
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED, size=11), title_font=dict(color=MUTED, size=11), zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED, size=11), title_font=dict(color=MUTED, size=11))
    return fig


AUC_NOTE = "AUC = mean fitted viability over the screened dose range; lower = more sensitive (experimental, in vitro)."
