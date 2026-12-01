"""Plotly chart builders (consistent fintech styling)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .config import BLUE, SKY, GREEN, AMBER, RED, SLATE, NAVY
from .utils import isnan

FONT = dict(family="Inter, 'Segoe UI', Roboto, sans-serif", size=12, color="#0F172A")
GRID = "#E2E8F0"


def _fy(years): return [f"FY{str(y)[-2:]}" for y in years]


def _base(fig, title=None, height=320, legend=True):
    fig.update_layout(template="plotly_white", font=FONT, height=height, margin=dict(l=10, r=10, t=44 if title else 16, b=10),
                      title=dict(text=title, x=0.0, font=dict(size=14)) if title else None,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
                      legend=dict(orientation="h", y=-0.18, x=0), hoverlabel=dict(font_size=12))
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def fics_gauge(score, band_colour="blue", height=250):
    col = {"green": GREEN, "blue": BLUE, "amber": AMBER, "red": RED, "slate": SLATE}[band_colour]
    v = 0 if isnan(score) else float(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=v, number=dict(font=dict(size=46, color=col), suffix=""),
        gauge=dict(axis=dict(range=[0, 100], tickvals=[0, 50, 65, 80, 100], tickfont=dict(size=10)),
                   bar=dict(color=col, thickness=0.28), bgcolor="white", borderwidth=0,
                   steps=[dict(range=[0, 50], color="#FEE2E2"), dict(range=[50, 65], color="#FEF3C7"),
                          dict(range=[65, 80], color="#DBEAFE"), dict(range=[80, 100], color="#DCFCE7")])))
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)", font=FONT)
    return fig


def fics_trend(trend: pd.DataFrame, height=300):
    fig = go.Figure()
    for lo, hi, c in [(0, 50, "#FEE2E2"), (50, 65, "#FEF3C7"), (65, 80, "#DBEAFE"), (80, 100, "#DCFCE7")]:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=c, opacity=0.55, line_width=0)
    x = _fy(trend.index)
    fig.add_trace(go.Scatter(x=x, y=trend["fics"], mode="lines+markers+text", text=[f"{v:.0f}" if not isnan(v) else "" for v in trend["fics"]],
                             textposition="top center", line=dict(color=NAVY, width=3), marker=dict(size=9, color=BLUE), name="FICS",
                             customdata=trend["completeness"], hovertemplate="%{x}: FICS %{y:.1f}<br>Completeness %{customdata:.0%}<extra></extra>"))
    fig.update_yaxes(range=[0, 105])
    return _base(fig, "FICS trend", height, legend=False)


def component_bars(f: dict, height=300):
    comps = f["components"]
    names = list(comps)
    scores = [comps[k]["score"] for k in names]
    colours = [GREEN if (not isnan(s) and s >= 65) else AMBER if (not isnan(s) and s >= 50) else RED for s in scores]
    fig = go.Figure(go.Bar(y=names, x=[0 if isnan(s) else s for s in scores], orientation="h", marker_color=colours,
                           text=[("n.a." if isnan(s) else f"{s:.0f}") for s in scores], textposition="outside",
                           hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    fig.update_xaxes(range=[0, 110], title="Component score (0-100)")
    fig.update_yaxes(autorange="reversed")
    return _base(fig, "FICS components", height, legend=False)


def contribution_chart(f: dict, height=300):
    names = list(f["components"])
    vals = [0 if isnan(f["contributions"][k]) else f["contributions"][k] for k in names]
    maxes = [f["effective_weights"][k] * 100 for k in names]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=maxes, name="Maximum points", marker_color="#E2E8F0"))
    fig.add_trace(go.Bar(x=names, y=vals, name="Points earned", marker_color=BLUE,
                         text=[f"{v:.1f}" for v in vals], textposition="outside"))
    fig.update_layout(barmode="overlay")
    return _base(fig, "Contribution to FICS (points)", height)


def revenue_ebitda(r: pd.DataFrame, raw: pd.DataFrame, height=300):
    x = _fy(raw.index)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=x, y=raw["revenue"], name="Revenue", marker_color="#BFDBFE")
    fig.add_bar(x=x, y=raw["ebitda"], name="EBITDA", marker_color=BLUE)
    fig.add_scatter(x=x, y=r["ebitda_margin"] * 100, name="EBITDA margin %", mode="lines+markers", line=dict(color=AMBER, width=2), secondary_y=True)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Margin %", secondary_y=True, showgrid=False)
    return _base(fig, "Revenue & EBITDA", height)


def profit_vs_cfo(raw: pd.DataFrame, height=300):
    x = _fy(raw.index)
    fig = go.Figure()
    fig.add_bar(x=x, y=raw["net_profit"], name="Net profit", marker_color=BLUE)
    fig.add_bar(x=x, y=raw["cfo"], name="Operating cash flow", marker_color=GREEN)
    fig.add_scatter(x=x, y=raw["fcf"], name="Free cash flow", mode="lines+markers", line=dict(color=RED, width=2))
    fig.update_layout(barmode="group")
    return _base(fig, "Net profit vs operating cash flow", height)


def debt_vs_cash(raw: pd.DataFrame, height=300):
    x = _fy(raw.index)
    fig = go.Figure()
    fig.add_bar(x=x, y=raw["short_term_borrowings"], name="Short-term debt", marker_color=AMBER)
    fig.add_bar(x=x, y=raw["long_term_borrowings"], name="Long-term debt", marker_color=NAVY)
    fig.add_scatter(x=x, y=raw["cash"], name="Cash", mode="lines+markers", line=dict(color=GREEN, width=3))
    fig.update_layout(barmode="stack")
    return _base(fig, "Debt vs cash", height)


def line_chart(df: pd.DataFrame, cols: dict, title: str, pct=False, height=300, thresholds: dict | None = None):
    x = _fy(df.index)
    fig = go.Figure()
    palette = [BLUE, GREEN, AMBER, RED, SLATE, SKY]
    for i, (k, label) in enumerate(cols.items()):
        y = df[k] * 100 if pct else df[k]
        fig.add_scatter(x=x, y=y, name=label, mode="lines+markers", line=dict(color=palette[i % len(palette)], width=2.5))
    for lab, (val, col) in (thresholds or {}).items():
        fig.add_hline(y=val, line_dash="dash", line_color=col, annotation_text=lab, annotation_position="top left")
    if pct:
        fig.update_yaxes(ticksuffix="%")
    return _base(fig, title, height)


def bar_chart(df: pd.DataFrame, cols: dict, title: str, height=300, stacked=False):
    x = _fy(df.index)
    fig = go.Figure()
    palette = [BLUE, SKY, GREEN, AMBER]
    for i, (k, label) in enumerate(cols.items()):
        fig.add_bar(x=x, y=df[k], name=label, marker_color=palette[i % len(palette)])
    fig.update_layout(barmode="stack" if stacked else "group")
    return _base(fig, title, height)


def beneish_chart(bn: pd.DataFrame, threshold=-1.78, height=300):
    b = bn.dropna(subset=["M_score"])
    x = _fy(b.index)
    cols = [RED if v > threshold else GREEN for v in b["M_score"]]
    fig = go.Figure(go.Bar(x=x, y=b["M_score"], marker_color=cols, text=[f"{v:.2f}" for v in b["M_score"]], textposition="outside"))
    fig.add_hline(y=threshold, line_dash="dash", line_color=NAVY, annotation_text=f"Threshold {threshold}", annotation_position="top left")
    fig.update_yaxes(range=[min(-3.5, b["M_score"].min() - 0.5), max(-0.5, b["M_score"].max() + 0.6)])
    return _base(fig, "Beneish M-Score by year", height, legend=False)


def beneish_components(bn: pd.DataFrame, year: int, height=300):
    keys = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI"]
    vals = [bn.at[year, k] for k in keys] + [bn.at[year, "TATA"]]
    labels = keys + ["TATA"]
    cols = [(RED if (k != "TATA" and not isnan(v) and v > 1.0) or (k == "TATA" and not isnan(v) and v > 0.0) else BLUE) for k, v in zip(labels, vals)]
    fig = go.Figure(go.Bar(x=labels, y=[0 if isnan(v) else v for v in vals], marker_color=cols,
                           text=["n.a." if isnan(v) else f"{v:.2f}" for v in vals], textposition="outside"))
    fig.add_hline(y=1, line_dash="dot", line_color=SLATE, annotation_text="Neutral (1.0)", annotation_position="top left")
    return _base(fig, f"Beneish components FY{str(year)[-2:]} (red = pushes score towards flag)", height, legend=False)


def altman_chart(z: pd.DataFrame, height=300):
    x = _fy(z.index)
    fig = go.Figure()
    safe, dist = z["safe_threshold"].iloc[0], z["distress_threshold"].iloc[0]
    top = max(z["Z"].max() if not z["Z"].isna().all() else safe, safe) * 1.15
    fig.add_hrect(y0=safe, y1=top, fillcolor="#DCFCE7", opacity=0.5, line_width=0)
    fig.add_hrect(y0=dist, y1=safe, fillcolor="#FEF3C7", opacity=0.5, line_width=0)
    fig.add_hrect(y0=min(0, z["Z"].min() - 0.5), y1=dist, fillcolor="#FEE2E2", opacity=0.5, line_width=0)
    fig.add_scatter(x=x, y=z["Z"], mode="lines+markers+text", text=[f"{v:.2f}" for v in z["Z"]], textposition="top center",
                    line=dict(color=NAVY, width=3), marker=dict(size=9, color=BLUE), name="Z")
    return _base(fig, "Altman Z-score trend (zones)", height, legend=False)


def peer_bar(df: pd.DataFrame, col: str, title: str, company: str, pct=False, height=300, lower_better=False):
    d = df.sort_values(col, ascending=lower_better)
    vals = d[col] * (100 if pct else 1)
    colours = [BLUE if c == company else "#CBD5E1" for c in d["company"]]
    fig = go.Figure(go.Bar(y=[c.replace(" (SYNTHETIC)", "") for c in d["company"]], x=vals, orientation="h", marker_color=colours,
                           text=[("n.a." if isnan(v) else f"{v:.1f}{'%' if pct else ''}") for v in vals], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, title, height, legend=False)


def peer_heatmap(df: pd.DataFrame, cols: dict, lower_better: set, height=320):
    d = df.set_index("company")[list(cols)]
    z = d.rank(pct=True)
    for c in lower_better:
        if c in z:
            z[c] = 1 - z[c] + (1 / len(z))
    txt = d.round(2).astype(str)
    fig = go.Figure(go.Heatmap(z=z.values, x=list(cols.values()), y=list(d.index), text=txt.values, texttemplate="%{text}",
                               colorscale=[[0, "#FECACA"], [0.5, "#FEF3C7"], [1, "#BBF7D0"]], showscale=False, hoverongaps=False))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, "Peer ranking heat-map (green = better relative position)", height, legend=False)


def peer_trend(analyses: dict, metric_fn, title: str, selected: str, pct=False, height=300):
    fig = go.Figure()
    for comp, a in analyses.items():
        if comp.startswith("_"):
            continue
        s = metric_fn(a)
        fig.add_scatter(x=_fy(s.index), y=s * (100 if pct else 1), name=comp, mode="lines+markers",
                        line=dict(color=BLUE if comp == selected else "#94A3B8", width=4 if comp == selected else 1.5))
    if pct:
        fig.update_yaxes(ticksuffix="%")
    return _base(fig, title, height)


def anomaly_chart(scores: pd.DataFrame, height=280):
    x = _fy(scores.index)
    s = scores["anomaly_score"].astype(float)
    fig = go.Figure(go.Bar(x=x, y=s, marker_color=[RED if bool(v) else SKY for v in scores["is_anomaly"]],
                           text=[("" if isnan(v) else f"{v:.2f}") for v in s], textposition="outside"))
    fig.update_yaxes(range=[0, 1.15], title="Anomaly score (0-1)")
    return _base(fig, "Isolation Forest anomaly score vs peer panel", height, legend=False)
