"""Unabhängige Hilfen der Tests: Wahrheit durch Aufzählung, zweiter Löser (scipy), Zulässigkeit auf den Rohdaten. Nichts davon benutzt den Kern der Demo."""

import itertools

import numpy as np


def enumerate_opt(A, c):
    """Optimum durch Aufzählung aller Teilmengen (höchstens 16 Spalten): (Wert, Liste aller optimalen Mengen als Tupel von Spaltenindizes)."""
    m, n = A.shape
    assert n <= 16
    masken = [sum(1 << i for i in range(m) if A[i, j] > 0) for j in range(n)]
    voll = (1 << m) - 1
    best, mengen = None, []
    for r in range(0, n + 1):
        for t in itertools.combinations(range(n), r):
            o = 0
            for j in t:
                o |= masken[j]
            if o != voll:
                continue
            w = float(sum(c[j] for j in t))
            if best is None or w < best - 1e-9:
                best, mengen = w, [t]
            elif abs(w - best) <= 1e-9:
                mengen.append(t)
    return best, mengen


def zulaessige_mengen(A):
    """Zahl der zulässigen nichtleeren Mengen durch Aufzählung (Bitmasken)."""
    m, n = A.shape
    masken = [sum(1 << i for i in range(m) if A[i, j] > 0) for j in range(n)]
    voll = (1 << m) - 1
    z = 0
    for bits in range(1, 1 << n):
        o = 0
        for j in range(n):
            if bits >> j & 1:
                o |= masken[j]
        z += o == voll
    return z


def scipy_opt(A, c, time_limit=60.0):
    """Zweiter Weg: scipy.optimize.milp (mip_rel_gap = 0). Rückgabe (Status, Wert oder None)."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    m, n = A.shape
    res = milp(c, constraints=LinearConstraint(np.asarray(A, float), np.ones(m), np.inf), integrality=np.ones(n), bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, mip_rel_gap=0.0))
    return int(res.status), (None if res.x is None else float(c @ np.round(res.x)))


def zufall_instanz(rng, m, n, dichte=0.35, cmax=9):
    """Kleine Zufallsüberdeckung mit numpy-Zufall (unabhängig vom Erzeuger der Demo); jede Zeile hat mindestens eine Spalte."""
    A = (rng.random((m, n)) < dichte).astype(np.float32)
    for i in range(m):
        if not A[i].any():
            A[i, rng.integers(n)] = 1.0
    c = rng.integers(1, cmax + 1, size=n).astype(float)
    return A, c


def deckt_roh(zeilen_der_spalten, gewaehlt, m):
    """Zulässigkeit auf Mengen statt Matrix: die Vereinigung der gewählten Spalten enthält alle Zeilen 0..m-1."""
    abgedeckt = set()
    for j in gewaehlt:
        abgedeckt |= set(zeilen_der_spalten[j])
    return abgedeckt >= set(range(m))
