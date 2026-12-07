"""Orakel-Test loeser-oder-heuristik-demo: der Kern gegen andere Rechenwege (ORACLE-PLAYBOOK).

Orakel: (1) Aufzählung aller Teilmengen (höchstens 14 Spalten, anderer Rechenweg als jeder Löser), (2) `scipy.optimize.milp` als zweiter Löser,
(3) Zulässigkeit auf Mengen statt auf der Matrix, (4) die Dualschranke des Lösers liegt nie über dem Optimum. Jedes Orakel wurde vorher am Handbeispiel
des Plans geprüft (`test_algorithm.py`: Optimum 60 mit {a, b}). Der große Lauf mit 200 Zufallsinstanzen steht im Scratch-Ordner, nicht hier.
Geprüft werden nur Werte, nie Laufzeiten."""

import numpy as np
import pytest
from helpers import deckt_roh, enumerate_opt, scipy_opt, zufall_instanz

import loh_algorithm as AL
import loh_measures as M


def _zeilen_der_spalten(A):
    return [set(np.flatnonzero(A[:, j] > 0).tolist()) for j in range(A.shape[1])]


def test_loeser_hat_dasselbe_optimum_wie_die_aufzaehlung_und_scipy():
    rng = np.random.default_rng(101)
    for _ in range(40):
        m, n = int(rng.integers(5, 10)), int(rng.integers(6, 15))
        A, c = zufall_instanz(rng, m, n, dichte=float(rng.uniform(0.2, 0.5)))
        wahr, _ = enumerate_opt(A, c)
        r = AL.solve_highs(A, c, 20.0)
        assert r["bewiesen"] and r["obj"] == pytest.approx(wahr)
        status, wert = scipy_opt(A, c)
        assert status == 0 and wert == pytest.approx(wahr)


def test_zulaessigkeit_auf_mengen_stimmt_mit_der_matrixpruefung_ueberein():
    rng = np.random.default_rng(102)
    for _ in range(60):
        A, c = zufall_instanz(rng, 8, 10, 0.3)
        gewaehlt = np.flatnonzero(rng.random(10) < 0.5)
        x = np.zeros(10, bool)
        x[gewaehlt] = True
        assert AL.deckt(A, x) == deckt_roh(_zeilen_der_spalten(A), gewaehlt.tolist(), 8)


def test_dualschranke_liegt_nie_ueber_dem_optimum_und_der_lp_wert_auch_nicht():
    rng = np.random.default_rng(103)
    for _ in range(30):
        A, c = zufall_instanz(rng, 9, 13, 0.3)
        wahr, _ = enumerate_opt(A, c)
        r = AL.solve_highs(A, c, 20.0, max_nodes=1)       # früh abgebrochen: die Schranke ist dann noch nicht das Optimum
        assert r["bound"] <= wahr + 1e-7
        assert r["obj"] is None or r["obj"] >= wahr - 1e-9
        _, z, _ = AL.lp_relaxation(A, c)
        assert z <= wahr + 1e-7


def test_jede_heuristik_loesung_ist_zulaessig_und_nie_besser_als_das_optimum():
    rng = np.random.default_rng(104)
    for k in range(15):
        A, c = zufall_instanz(rng, 10, 13, 0.3)
        wahr, _ = enumerate_opt(A, c)
        x0, _sek = AL.gier_loesung(A, c)
        w0 = float(c[x0].sum())
        assert deckt_roh(_zeilen_der_spalten(A), np.flatnonzero(x0).tolist(), 10) and w0 >= wahr - 1e-9
        r = AL.iterated_greedy(A, c, 5.0, k, max_iter=40)
        assert AL.deckt(A, r["x"]) and wahr - 1e-9 <= r["obj"] <= w0 + 1e-9


def test_primalintegral_gegen_numerische_integration_der_treppe():
    """Zweiter Weg zum Primalintegral: feine Riemann-Summe der Treppenfunktion γ(t) statt der exakten Streckenformel."""
    spur = [(0.4, 150.0, 0, 0), (1.5, 110.0, 0, 0), (3.2, 100.0, 0, 0)]
    bezug, T = 100.0, 5.0
    ts = (np.arange(200000) + 0.5) * T / 200000
    gam = []
    for t in ts:
        werte = [e[1] for e in spur if e[0] <= t]
        gam.append(1.0 if not werte else abs(bezug - werte[-1]) / max(abs(bezug), abs(werte[-1])))
    assert M.primal_integral(spur, bezug, T) == pytest.approx(float(np.mean(gam)), abs=2e-5)
