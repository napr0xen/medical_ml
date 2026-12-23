"""Custom visual elements (pure SVG + CSS, no JavaScript). All text is HTML-escaped.

The product's core object is the dose-response curve, so it is also the visual motif: every page header carries a
deterministic, animated set of curves, the sidebar mark is a single curve, and the predictor shows a purpose-built
"sensitivity scale" instrument.
"""
from __future__ import annotations

import html
import random
import zlib

import numpy as np
import streamlit.components.v1 as components

from src.analysis.curves import viability

TEAL, TEAL_2, RUST, INK, MUTED = "#0f7b8f", "#7fb3bf", "#b3541e", "#1a1d1f", "#8a9296"


def _path(xs: np.ndarray, ys: np.ndarray) -> str:
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys))


def curve_art(seed: str, w: int = 300, h: int = 84) -> str:
    """Five fitted-curve glyphs, deterministic per `seed`, drawn on load; hovering one thickens it."""
    rnd = random.Random(zlib.crc32(seed.encode()))
    lx = np.linspace(-3.2, 1.0, 60)
    xs = (lx + 3.2) / 4.2 * (w - 8) + 4
    paths = []
    for i in range(5):
        ec, slope, lo = rnd.uniform(-1.8, 0.8), rnd.uniform(1.0, 3.4), rnd.uniform(0.05, 0.55)
        v = np.clip(viability(10 ** lx, 1.0, lo, slope, 10 ** ec), 0, 1.05)
        ys = 8 + (1 - v) * (h - 30)  # viability 1 -> top, 0 -> just above the axis
        col, wd = (RUST, 2.4) if i == 2 else (TEAL if i % 2 == 0 else TEAL_2, 1.8)
        paths.append(f'<path class="cv" pathLength="1" d="{_path(xs, ys)}" stroke="{col}" stroke-width="{wd}" fill="none" '
                     f'stroke-linecap="round" style="animation-delay:{i * 0.12:.2f}s"/>')
    dose_x = (np.log10(10 / 4.0 ** np.arange(7, -1, -1)) + 3.2) / 4.2 * (w - 8) + 4
    ticks = "".join(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{h - 8}" y2="{h - 3}" stroke="{MUTED}" stroke-width="1"/>' for x in dose_x)
    return (f'<svg class="art" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Decorative dose-response curves">'
            f'<line x1="4" x2="{w - 4}" y1="{h - 12}" y2="{h - 12}" stroke="rgba(26,29,31,.12)"/>{"".join(paths)}{ticks}</svg>')


def logo_mark(size: int = 28) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 32 32" role="img" aria-label="Logo"><rect x="1" y="1" width="30" height="30" rx="8" fill="#1e2427" stroke="#323a3e"/>'
            f'<path d="M6 9 C13 9 12 23 26 23" fill="none" stroke="{TEAL_2}" stroke-width="2.2" stroke-linecap="round"/>'
            f'<circle cx="16" cy="16" r="2.6" fill="none" stroke="#e8eaea" stroke-width="1.6"/></svg>')


def page_header_html(title: str, subtitle: str) -> str:
    return f'<div class="ph"><div><h1 class="page-title">{html.escape(title)}</h1><p class="page-sub">{html.escape(subtitle)}</p></div></div>'


def kpi(label: str, value: str, hint: str = "", delay: float = 0.0) -> str:
    h = f'<div class="kpi-hint">{html.escape(hint)}</div>' if hint else ""
    return (f'<div class="kpi" style="animation-delay:{delay:.2f}s"><div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>{h}<span class="kpi-bar"></span></div>')


def kpi_row(items: list[tuple[str, str, str]]) -> str:
    return '<div class="kpi-row">' + "".join(kpi(a, b, c, 0.06 * i) for i, (a, b, c) in enumerate(items)) + "</div>"


def sensitivity_scale(predicted: float, interval: tuple[float, float] | None, measured: float | None, ref: dict | None,
                      lo: float = 0.0, hi: float = 1.8) -> str:
    """Horizontal instrument: AUC axis (low = more sensitive), training-distribution bands, conformal interval, markers."""
    W, H, L, R, Y = 720, 150, 24, 696, 78

    def x(v: float) -> float:
        return L + (min(max(v, lo), hi) - lo) / (hi - lo) * (R - L)

    parts = [f'<defs><linearGradient id="trk" x1="0" x2="1"><stop offset="0" stop-color="{TEAL}" stop-opacity=".9"/><stop offset=".5" stop-color="#d9e4e6"/>'
             f'<stop offset="1" stop-color="{RUST}" stop-opacity=".75"/></linearGradient></defs>',
             f'<rect x="{L}" y="{Y - 6}" width="{R - L}" height="12" rx="6" fill="url(#trk)" opacity=".55"/>']
    if ref:
        parts.append(f'<g><title>Training AUC distribution: 5-95% {ref["q5"]:.2f} to {ref["q95"]:.2f}; 25-75% {ref["q25"]:.2f} to {ref["q75"]:.2f}; median {ref["q50"]:.2f}</title>'
                     f'<rect x="{x(ref["q5"]):.1f}" y="{Y - 14}" width="{x(ref["q95"]) - x(ref["q5"]):.1f}" height="28" rx="8" fill="#1a1d1f" opacity=".07"/>'
                     f'<rect x="{x(ref["q25"]):.1f}" y="{Y - 14}" width="{x(ref["q75"]) - x(ref["q25"]):.1f}" height="28" rx="8" fill="#1a1d1f" opacity=".12"/>'
                     f'<line x1="{x(ref["q50"]):.1f}" x2="{x(ref["q50"]):.1f}" y1="{Y - 18}" y2="{Y + 18}" stroke="#1a1d1f" stroke-dasharray="2 3" opacity=".5"/></g>')
    for t in np.arange(0, hi + 1e-9, 0.2):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{Y + 22}" y2="{Y + 27}" stroke="{MUTED}"/>'
                     f'<text x="{x(t):.1f}" y="{Y + 42}" text-anchor="middle" font-size="11" fill="{MUTED}">{t:.1f}</text>')
    if interval:
        a, b = x(interval[0]), x(interval[1])
        parts.append(f'<g class="iv"><title>90% prediction interval {interval[0]:.2f} to {interval[1]:.2f}</title>'
                     f'<line x1="{a:.1f}" x2="{b:.1f}" y1="{Y - 34}" y2="{Y - 34}" stroke="{TEAL}" stroke-width="2"/>'
                     f'<line x1="{a:.1f}" x2="{a:.1f}" y1="{Y - 40}" y2="{Y - 28}" stroke="{TEAL}" stroke-width="2"/>'
                     f'<line x1="{b:.1f}" x2="{b:.1f}" y1="{Y - 40}" y2="{Y - 28}" stroke="{TEAL}" stroke-width="2"/></g>')
    if measured is not None:
        parts.append(f'<g class="mk"><title>Measured AUC {measured:.3f}</title><circle cx="{x(measured):.1f}" cy="{Y}" r="7" fill="{RUST}"/></g>')
    parts.append(f'<g class="mk pr"><title>Predicted AUC {predicted:.3f}</title><circle cx="{x(predicted):.1f}" cy="{Y}" r="10" fill="#fff" stroke="{TEAL}" stroke-width="3.5"/></g>')
    parts.append(f'<text x="{L}" y="14" font-size="11" fill="{MUTED}">more sensitive</text>'
                 f'<text x="{R}" y="14" text-anchor="end" font-size="11" fill="{MUTED}">less sensitive</text>')
    legend = (f'<div class="sc-legend"><span><i class="d hollow"></i>Predicted {predicted:.2f}</span>'
              + (f'<span><i class="d solid"></i>Measured {measured:.2f}</span>' if measured is not None else "")
              + (f'<span><i class="d bar"></i>90% interval {interval[0]:.2f} to {interval[1]:.2f}</span>' if interval else "") + "</div>")
    return f'<div class="scale"><svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="AUC sensitivity scale">{"".join(parts)}</svg>{legend}</div>'


# CSS that must live INSIDE the component iframe (the page sanitiser strips <svg> from st.html, so SVG elements are
# embedded as isolated components; hover, tooltips and CSS animation still work there).
EMBED_STYLE = """
<style>
html,body{margin:0;padding:0;background:transparent;font-family:'IBM Plex Sans',system-ui,sans-serif;color:#1a1d1f}
@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
@keyframes drop{from{opacity:0;transform:translateY(-14px)}to{opacity:1;transform:none}}
.art{display:block;margin-left:auto;overflow:visible;max-width:100%;height:auto}
.art .cv{stroke-dasharray:1;stroke-dashoffset:0;animation:draw 1.4s cubic-bezier(.16,1,.3,1) backwards;transition:stroke-width .15s,opacity .15s}
.art:hover .cv{opacity:.45}.art .cv:hover{stroke-width:3.6;opacity:1;cursor:crosshair}
.scale{background:#fff;border:1px solid rgba(26,29,31,.10);border-radius:12px;padding:12px 16px 10px;box-sizing:border-box}
.scale .mk circle{transition:r .15s}.scale .mk:hover circle{r:12}
.scale .pr{animation:drop .6s cubic-bezier(.16,1,.3,1) backwards}
.scale .iv line{transition:stroke-width .15s}.scale .iv:hover line{stroke-width:3.5}
.sc-legend{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:13px;color:#5b6469;padding:0 4px 2px}
.sc-legend .d{display:inline-block;vertical-align:-2px;margin-right:6px}
.d.hollow{width:11px;height:11px;border-radius:50%;border:2.5px solid #0f7b8f;box-sizing:border-box;width:13px;height:13px}
.d.solid{width:11px;height:11px;border-radius:50%;background:#b3541e}
.d.bar{width:16px;height:2px;background:#0f7b8f;vertical-align:3px}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
</style>
"""


def embed(markup: str, height: int) -> None:
    components.html(EMBED_STYLE + markup, height=height)
