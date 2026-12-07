"""Maße an den Handbeispielen des Plans (Primalintegral 0,395, konstant 90 gegen 60, Rangumkehr X/Y, Kreuzungen) und an zweiten Rechenwegen."""

import numpy as np
import pytest

import loh_measures as M

KURVE = [(2.0, 100.0), (5.0, 80.0), (8.0, 60.0)]


def test_primalintegral_handbeispiel_0_395():
    # γ = 1 (0 bis 2 s), 0,4 (2 bis 5), 0,25 (5 bis 8), 0 (8 bis 10): (2 + 1,2 + 0,75) / 10
    assert M.primal_integral(KURVE, 60.0, 10.0) == pytest.approx(0.395)
    assert M.primal_integral(KURVE, 60.0, 20.0) == pytest.approx(0.1975)


def test_primalintegral_konstante_kurve_ist_die_gap_funktion():
    assert M.primal_integral([(0.0, 90.0)], 60.0, 10.0) == pytest.approx(1 / 3)
    assert M.primal_gap(60.0, 90.0) == pytest.approx(1 / 3)


def test_primalintegral_zweiter_rechenweg_riemann_summe():
    ts = (np.arange(100000) + 0.5) * 10.0 / 100000
    gam = [M.primal_gap(60.0, M.step_value(KURVE, t)) for t in ts]
    assert M.primal_integral(KURVE, 60.0, 10.0) == pytest.approx(float(np.mean(gam)), abs=1e-4)


def test_primalintegral_ist_skalenfrei_im_bezug_und_in_den_werten():
    skaliert = [(t, 7.0 * v) for t, v in KURVE]
    assert M.primal_integral(skaliert, 420.0, 10.0) == pytest.approx(M.primal_integral(KURVE, 60.0, 10.0))


def test_rangumkehr_x_endet_besser_aber_hat_das_groessere_integral():
    x = [(1.0, 100.0), (9.0, 60.0)]
    y = [(1.0, 62.0)]
    ix, iy = M.primal_integral(x, 60.0, 10.0), M.primal_integral(y, 60.0, 10.0)
    assert ix == pytest.approx(0.42) and iy == pytest.approx(4 / 31)
    assert M.step_value(x, 10.0) < M.step_value(y, 10.0) and ix > iy


def test_kreuzung_handbeispiele():
    loeser = [(0.5, 500.0), (3.0, 60.0)]
    heur = [(0.1, 90.0), (1.0, 70.0), (6.0, 65.0)]
    assert M.kreuzung(loeser, heur, 10.0, 0.1) == pytest.approx(3.0)
    assert M.kreuzung([(1.0, 62.0)], [(1.0, 60.0)], 10.0, 0.1) is None
    # zweimal gekreuzt zählt der letzte Wechsel: X ist bis 2 s schlechter, 2 bis 5 s besser, 5 bis 7 s schlechter, danach besser
    x = [(0.5, 100.0), (2.0, 50.0), (5.0, 90.0), (7.0, 40.0)]
    y = [(0.5, 70.0), (5.0, 70.0), (7.0, 70.0)]
    assert M.kreuzung(x, y, 10.0, 0.1) == pytest.approx(7.0)


def test_kreuzung_zweiter_rechenweg_von_hinten_zaehlen():
    x = [(0.5, 100.0), (2.0, 50.0), (5.0, 90.0), (7.0, 40.0)]
    y = [(0.5, 70.0)]
    gitter = [round(k * 0.1, 9) for k in range(1, 101)]
    schlecht = [t for t in gitter if (M.step_value(x, t) is None or M.step_value(x, t) > M.step_value(y, t) + 1e-9)]
    erwartet = max(schlecht) + 0.1 if schlecht else 0.1
    assert M.kreuzung(x, y, 10.0, 0.1) == pytest.approx(erwartet)


def test_monotone_behaelt_nur_verbesserungen_und_sortiert():
    roh = [(2.0, 90.0, 1), (1.0, 100.0, 0), (3.0, 90.0, 2), (4.0, 95.0, 3), (5.0, 80.0, 4)]
    assert [e[1] for e in M.monotone(roh)] == [100.0, 90.0, 80.0]


def test_luecke_prozent_und_zeit_bis_luecke():
    assert M.luecke_prozent(105.0, 100.0) == pytest.approx(5.0)
    assert M.zeit_bis_luecke([(1.0, 120.0), (2.0, 104.0)], 100.0) == 2.0
