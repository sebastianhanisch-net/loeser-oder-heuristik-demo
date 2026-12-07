"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import plotly.graph_objects as go

import loh_constants as C
import loh_measures as M

Y_MAX = 30.0   # Obergrenze der Lücke im Bild in Prozent; höhere Werte liegen oberhalb des Bildes


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def stufen(spuren, bezug: float, budget: float):
    """Treppenkurve als (xs, ys) mit Lücke in Prozent: je Ereignis zwei Punkte (Sprung), am Ende bis zum Budget verlängert."""
    xs, ys = [], []
    letzt = None
    for e in spuren:
        t, v = float(e[0]), float(e[1])
        if t > budget + 1e-12:
            break
        lu = M.luecke_prozent(v, bezug)
        if letzt is not None:
            xs.append(t)
            ys.append(letzt)
        xs.append(t)
        ys.append(lu)
        letzt = lu
    if letzt is not None:
        xs.append(budget)
        ys.append(letzt)
    return xs, ys


def build_curves(kurven: dict, bezug: float, budget: float, zeitachse: str, key_namen=C.ARM_NAME):
    """Lücke zum Bezug über die Zeit, eine Treppenkurve je Arm. `kurven` = {Arm: Spur}. Werte über Y_MAX liegen oberhalb des Bildes."""
    fig = go.Figure()
    for arm, sp in kurven.items():
        xs, ys = stufen(sp, bezug, budget)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=key_namen[arm], line=dict(color=C.COLOR_ARM[arm], width=2.5, dash=C.DASH_ARM[arm]),
                                 hovertemplate=f"{arm}: %{{y:.2f}} % bei %{{x:.3f}} s<extra></extra>"))
    fig.add_hline(y=C.GRENZE_PROZENT, line=dict(color="rgba(120,120,120,0.7)", width=1, dash="dot"), annotation_text="5 %", annotation_position="top right")
    if zeitachse == "logarithmisch":
        fig.update_xaxes(type="log", range=[math.log10(0.01), math.log10(budget)], title_text="Zeit in s (logarithmisch)")
    else:
        fig.update_xaxes(range=[0, budget], title_text="Zeit in s")
    fig.update_yaxes(range=[0, Y_MAX], title_text="Lücke zum Bezug in %")
    return _base(fig)


def build_crossings(zeiten: list, T: float, gegner_name: str):
    """Kreuzungszeiten des Lösers allein gegen den Gegner, ein Punkt je Lauf; „keine bis T“ als Kreuz rechts außen."""
    fig = go.Figure()
    xs = [z if z is not None else T * 1.06 for z in zeiten]
    labels = [f"Lauf {i + 1}" for i in range(len(zeiten))]
    farben = [C.COLOR_LINE if z is not None else "#c0392b" for z in zeiten]
    symbole = ["circle" if z is not None else "x" for z in zeiten]
    fig.add_trace(go.Scatter(x=xs, y=labels, mode="markers", marker=dict(size=11, color=farben, symbol=symbole), name=f"Löser allein gegen {gegner_name}",
                             hovertemplate="%{y}: %{x:.1f} s<extra></extra>"))
    ok = [z for z in zeiten if z is not None]
    if ok:
        fig.add_vline(x=float(sorted(ok)[len(ok) // 2]), line=dict(color="rgba(120,120,120,0.7)", width=1, dash="dot"))
    fig.update_xaxes(range=[0, T * 1.12], title_text="Kreuzung in s (rechts außen: keine bis T)")
    fig.update_yaxes(autorange="reversed")
    return _base(fig, 300)


def build_rank(punkte: list):
    """Endlücke gegen Primalintegral je Lauf und Arm; `punkte` = [(Arm, Primalintegral, Endlücke in %)]."""
    fig = go.Figure()
    for arm in C.ARMS:
        pts = [(p, e) for a, p, e in punkte if a == arm]
        if pts:
            fig.add_trace(go.Scatter(x=[p for p, _ in pts], y=[e for _, e in pts], mode="markers", name=C.ARM_KURZ[arm], marker=dict(size=9, color=C.COLOR_ARM[arm]),
                                     hovertemplate=f"{arm}: Integral %{{x:.4f}}, Endlücke %{{y:.2f}} %<extra></extra>"))
    fig.update_xaxes(title_text="Primalintegral (kleiner ist besser)")
    fig.update_yaxes(title_text="Endlücke in % (kleiner ist besser)")
    return _base(fig)


def build_heur(zeilen: dict, T: float):
    """Zeit bis höchstens 5 % je Einstellung (Median, Balken von Minimum bis Maximum); „nie“ liegt am rechten Rand."""
    fig = go.Figure()
    namen = list(zeilen)
    for konf in namen:
        z = zeilen[konf]
        med = z["median"] if not math.isinf(z["median"]) else T
        lo = z["min"] if z["min"] is not None else T
        hi = T if (z["nie"] or z["max"] is None) else z["max"]
        fig.add_trace(go.Scatter(x=[med], y=[konf], mode="markers", marker=dict(size=12, color=C.COLOR_LINE if konf == "Standard" else "#e07b00",
                                                                                symbol="diamond" if not math.isinf(z["median"]) else "x"),
                                 error_x=dict(type="data", symmetric=False, array=[max(0.0, hi - med)], arrayminus=[max(0.0, med - lo)]), showlegend=False,
                                 hovertemplate=f"{konf}: Median %{{x:.2f}} s<extra></extra>"))
    fig.update_xaxes(type="log", range=[math.log10(0.03), math.log10(T * 1.3)], title_text=f"Zeit bis höchstens 5 % über dem Bezug in s (rechts außen: nie bis {C.HEUR_T:g} s)")
    fig.update_yaxes(autorange="reversed")
    return _base(fig, 300)


def build_prove(zeilen: list):
    """Beweiszeit je Start (ohne, Gier, Optimum) einer Instanz, ein Punkt je Wiederholung; dazu die Zeit des besten Wertes ohne Start."""
    fig = go.Figure()
    for schluessel, name in (("ohne", "ohne Start"), ("gier", "Gier-Start"), ("opt", "Optimum als Start")):
        ys = [r[schluessel]["sec"] for r in zeilen]
        fig.add_trace(go.Scatter(x=[name] * len(ys), y=ys, mode="markers", name="Beweis", marker=dict(size=11, color=C.COLOR_LINE), showlegend=False,
                                 hovertemplate=f"{name}: %{{y:.2f}} s<extra></extra>"))
    t_opt = [r["ohne"]["t_opt"] for r in zeilen if r["ohne"].get("t_opt") is not None]
    if t_opt:
        fig.add_trace(go.Scatter(x=["ohne Start"] * len(t_opt), y=t_opt, mode="markers", name="bester Wert gefunden", marker=dict(size=10, color="#e07b00", symbol="diamond"),
                                 hovertemplate="bester Wert nach %{y:.2f} s<extra></extra>"))
    fig.update_yaxes(title_text="Zeit in s", rangemode="tozero")
    return _base(fig, 320)
