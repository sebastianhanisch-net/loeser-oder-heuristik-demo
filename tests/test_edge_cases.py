"""Randfälle der Maße und des Kerns (DEMO-PLAYBOOK §12): keine Lösung, Lösung bei t = 0, Lösung genau bei T, Gleichstand, Bezug 0, Instanz mit einer Spalte."""

import numpy as np
import pytest

import loh_algorithm as AL
import loh_evaluation as EV
import loh_measures as M


def test_ohne_loesung_ist_das_primalintegral_eins_und_der_endwert_leer():
    assert M.primal_integral([], 100.0, 10.0) == 1.0
    assert M.step_value([], 10.0) is None
    assert M.zeit_bis_luecke([], 100.0) is None


def test_loesung_bei_t_null_zaehlt_von_anfang_an():
    spur = [(0.0, 100.0, 0, 0)]
    assert M.primal_integral(spur, 100.0, 10.0) == 0.0
    assert M.step_value(spur, 0.0) == 100.0


def test_loesung_genau_bei_T_zaehlt_im_integral_nicht_aber_im_endwert():
    spur = [(10.0, 100.0, 0, 0)]
    assert M.primal_integral(spur, 100.0, 10.0) == 1.0
    assert M.step_value(spur, 10.0) == 100.0, "der Endwert bei T gilt inklusive"


def test_bezug_null_gibt_luecke_null_wenn_wert_null():
    assert M.primal_gap(0.0, 0.0) == 0.0
    assert M.primal_gap(0.0, 5.0) == 1.0


def test_gleiche_kurven_kreuzen_von_anfang_an_und_gleichstand_zaehlt_als_nicht_schlechter():
    spur = [(0.3, 120.0, 0, 0), (2.0, 100.0, 0, 0)]
    assert M.kreuzung(spur, spur, 10.0, 0.1) == pytest.approx(0.1)


def test_kreuzung_ist_none_wenn_x_am_ende_schlechter_ist():
    assert M.kreuzung([(1.0, 120.0)], [(0.5, 100.0)], 10.0, 0.1) is None


def test_kreuzung_ohne_loesung_von_x_ist_none_und_ohne_loesung_von_y_ist_frueh():
    assert M.kreuzung([], [(0.5, 100.0)], 10.0, 0.1) is None
    assert M.kreuzung([(0.5, 100.0)], [], 10.0, 0.1) == pytest.approx(0.1)


def test_zeit_bis_fuenf_prozent_ist_inklusive():
    assert M.zeit_bis_luecke([(1.0, 105.0)], 100.0, 5.0) == 1.0
    assert M.zeit_bis_luecke([(1.0, 105.1)], 100.0, 5.0) is None


def test_median_spanne_mit_und_ohne_nie():
    assert M.median_spanne([1.0, None, 3.0]) == (1.0, 2.0, 3.0, 1)
    assert M.median_spanne([None, None]) == (None, None, None, 2)


def test_instanz_mit_einer_spalte_und_einer_zeile():
    A, c = np.ones((1, 1), np.float32), np.array([7.0])
    r = AL.solve_highs(A, c, 5.0)
    assert r["obj"] == 7.0 and r["bewiesen"]
    x, _ = AL.gier_loesung(A, c)
    assert bool(x[0])
    assert AL.arm_lauf("E2", A, c, 0.5, 1)["obj"] == 7.0


def test_zaehlung_ohne_loesung_beider_arme_ist_gleich():
    d = {"kurven": [{"klasse": "S", "seed": 41, "rep": 0, "arme": {"A": {"trace": []}, "C": {"trace": []}}}]}
    assert EV.zaehlung(d, "S", "C", "A") == (0, 1, 0, 1)


def test_zahlen_haben_dezimalkomma():
    assert EV.zahl(1.5) == "1,50" and EV.g(2.5) == "2,5" and EV.g(10.0) == "10"
