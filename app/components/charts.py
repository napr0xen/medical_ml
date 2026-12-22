"""Plotly helpers with one consistent visual style."""
from __future__ import annotations

import plotly.graph_objects as go

TEAL, RUST, GREY, INK = "#0f7b8f", "#b3541e", "#9db4ba", "#10242b"


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family="IBM Plex Sans, sans-serif", color=INK), title_font_size=15, legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(showgrid=False, linecolor="#c9d6da")
    fig.update_yaxes(gridcolor="#e8eff1", zeroline=False)
    return fig


AUC_NOTE = "AUC = mean fitted viability over the screened dose range; lower = more sensitive (experimental, in vitro)."
