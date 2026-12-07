"""Maße auf Treppenkurven (reine Funktionen, nur Standardbibliothek und numpy): Wert zur Zeit t, Primalintegral, Kreuzung, Zeit bis zu einer Lücke.

Eine Kurve ist eine nach Zeit sortierte Liste von Ereignissen (t, Wert, ...): ab t gilt der Wert, bis zum nächsten Ereignis. Vor dem ersten Ereignis gibt es keine
Lösung. Lücke = (Wert − Bezug) / Bezug. Das Primalintegral (Berthold) ist hier das Mittel der Primal-Gap-Funktion γ(t) über [0, T], also schon durch T geteilt;
es hängt vom Bezugswert und vom Fenster T ab."""

import math

import numpy as np

EPS_T = 1e-12


def monotone(spur) -> list:
    """Nur echte Verbesserungen, nach Zeit sortiert (der Rückruf kann gleiche Werte melden, zwei Verfahren können sich mischen)."""
    aus, beste = [], None
    for e in sorted(spur, key=lambda e: e[0]):
        if beste is None or e[1] < beste - 1e-9:
            aus.append(e)
            beste = e[1]
    return aus


def step_value(spur, t: float):
    """Wert der Treppenkurve zur Zeit t (None, solange es keine Lösung gibt)."""
    v = None
    for e in spur:
        if e[0] <= t + EPS_T:
            v = e[1]
        else:
            break
    return v


def primal_gap(bezug: float, p) -> float:
    """γ: 1 ohne Lösung, sonst |Bezug − p| / max(|Bezug|, |p|) (bei Bezug und p gleich 0 ist die Lücke 0)."""
    if p is None:
        return 1.0
    nenner = max(abs(bezug), abs(p))
    return 0.0 if nenner == 0 else abs(bezug - p) / nenner


def primal_integral(spur, bezug: float, T: float) -> float:
    """Mittel von γ über [0, T] (Summe über die Stufen der Kurve, durch T geteilt). Ereignisse bei oder nach T zählen nicht."""
    ts = [0.0] + [e[0] for e in spur if e[0] < T] + [T]
    werte = [None] + [e[1] for e in spur if e[0] < T]
    return sum(primal_gap(bezug, werte[k]) * (ts[k + 1] - ts[k]) for k in range(len(werte))) / T


def luecke_prozent(wert: float, bezug: float) -> float:
    """Lücke in Prozent des Bezugs: 100 · (Wert − Bezug) / Bezug (Bezug > 0)."""
    return 100.0 * (wert - bezug) / bezug


def kreuzung(spur_x, spur_y, T: float, dt: float = 0.1):
    """Kleinstes Gitter-t (Schritt dt), ab dem X bis T nie schlechter ist als Y; None, wenn X bei T schlechter ist. Ohne Lösung zählt als unendlich."""
    schritte = int(round(T / dt))
    gitter = [round(k * dt, 9) for k in range(1, schritte + 1)]

    def w(spur, t):
        v = step_value(spur, t)
        return math.inf if v is None else v

    gut = [w(spur_x, t) <= w(spur_y, t) + 1e-9 for t in gitter]
    if not gut[-1]:
        return None
    k = len(gut) - 1
    while k > 0 and gut[k - 1]:
        k -= 1
    return gitter[k]


def zeit_bis_luecke(spur, bezug: float, prozent: float = 5.0):
    """Erste Zeit, zu der der Wert höchstens `prozent` Prozent über dem Bezug liegt; None, wenn nie."""
    for e in monotone(spur):
        if e[1] <= bezug * (1 + prozent / 100.0) + 1e-9:
            return float(e[0])
    return None


def median_spanne(werte) -> tuple:
    """(Minimum, Median, Maximum) der Werte ohne None und die Zahl der None; ohne Werte (None, None, None, Zahl)."""
    ok = [w for w in werte if w is not None]
    keine = len(werte) - len(ok)
    if not ok:
        return None, None, None, keine
    return min(ok), float(np.median(ok)), max(ok), keine
