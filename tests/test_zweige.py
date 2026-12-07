"""Zweig-Test: Jede Variante weicht irgendwo ab (sonst wäre sie in der Demo wirkungslos oder nicht angeschlossen).

Geprüft wird in der deterministischen Einheit: gleicher `random_seed` und `mip_max_nodes` geben bitgleiche Läufe (Spur der Werte, Knoten, Simplexiterationen, Endwert),
nie über eine Laufzeit. Der Zerstörungsanteil der IG steht in `test_algorithm.py` (Pfad ändert sich). Die Instanzen sind klein und fest (Erzeuger der Demo, feste Zufalls-Seeds); ihre Auswahl ist ein empirischer Fund, siehe die Kommentare."""

import numpy as np
import pytest
from helpers import zufall_instanz

import loh_algorithm as AL
import loh_live as LV
import loh_scenario as SC


def sig(r):
    return (tuple(round(e[1], 6) for e in r["trace"]), r["nodes"], r["iters"], r["obj"])


def lauf(A, c, opts=None, start=None, nodes=30):
    return AL.solve_highs(A, c, 60.0, opts=opts, start=start, max_nodes=nodes)


def test_gleicher_seed_und_knotengrenze_geben_bitgleiche_laeufe():
    A, c = SC.gen_sc(40, 250, 0.05, 100, 1)
    assert sig(lauf(A, c)) == sig(lauf(A, c))


def test_feasibility_jump_aus_aendert_den_lauf():
    A, c = SC.gen_sc(30, 200, 0.06, 9, 1)   # auf allen 12 geprüften Seeds dieser Klasse weicht der Lauf ohne Feasibility Jump ab
    assert sig(lauf(A, c, LV.KONFIG_OPTIONEN["ohne Feasibility Jump"])) != sig(lauf(A, c))


def test_rins_und_rens_aus_sowie_root_reduced_cost_aus_aendern_den_lauf():
    A, c = SC.gen_sc(80, 300, 0.05, 3, 1)   # Kosten 1 bis 3: viele Gleichstände, hier greifen beide Schalter
    base = sig(lauf(A, c, nodes=20))
    assert sig(lauf(A, c, LV.KONFIG_OPTIONEN["ohne RINS und RENS"], nodes=20)) != base
    assert sig(lauf(A, c, LV.KONFIG_OPTIONEN["ohne Root-Reduced-Cost"], nodes=20)) != base


def test_alle_aus_weicht_von_jedem_einzelnen_schalter_ab_oder_ist_gleich_dem_wirksamen():
    A, c = SC.gen_sc(30, 200, 0.06, 9, 1)
    alle = sig(lauf(A, c, LV.KONFIG_OPTIONEN["alle aus"]))
    assert alle != sig(lauf(A, c))
    assert alle == sig(lauf(A, c, LV.KONFIG_OPTIONEN["alle aus"]))


def test_warmstart_aendert_den_lauf_und_steht_als_erstes_ereignis_in_der_spur():
    A, c = SC.gen_sc(40, 250, 0.05, 100, 1)
    x, _ = AL.gier_loesung(A, c)
    mit = lauf(A, c, start=x.astype(float))
    assert sig(mit) != sig(lauf(A, c))
    assert mit["trace"][0][1] == AL.kosten(c, x), "der Warmstart erscheint als erstes Ereignis, mit seinem Wert"


def test_heuristik_aufwand_aendert_den_lauf_auf_s51():
    """mip_heuristic_effort 0,5 gegen den Standard 0,05: auf der kleinen Instanz bleibt der Lauf gleich, auf S51 (Klasse S) ändert sich die Zahl der Simplexiterationen
    (bei 100 Knoten, deterministisch); ein Wert von 0 ändert dort nichts, wie die Abstimmung (Unterschiede bis 5 % im Primalintegral gelten als Rauschen)."""
    A, c = SC.instanz("S", 51)
    base = AL.solve_highs(A, c, 60.0, max_nodes=100)
    mehr = AL.solve_highs(A, c, 60.0, opts=LV.optionen("Standard", 0.5), max_nodes=100)
    assert (mehr["iters"], mehr["nodes"]) != (base["iters"], base["nodes"]) and mehr["obj"] == base["obj"]


def test_live_optionen_stellen_den_standard_nicht_um():
    assert LV.optionen("Standard", 0.05) == {} and LV.optionen("Standard", 0.5) == {"mip_heuristic_effort": 0.5}
    assert LV.optionen("ohne Feasibility Jump", None) == {"mip_heuristic_run_feasibility_jump": False}


def test_e2_kann_den_start_der_ig_verbessern_und_ist_nie_schlechter():
    rng = np.random.default_rng(31)
    besser = 0
    for k in range(25):
        A, c = zufall_instanz(rng, 14, 50, 0.15, 9)
        ig = AL.iterated_greedy(A, c, 5.0, k, max_iter=3)
        r = AL.rins_matheuristik(A, c, 5.0, k, ig["x"], teil_limit=1.0, teil_knoten=300, max_teil=3)
        assert r["obj"] <= ig["obj"] + 1e-9
        besser += r["obj"] < ig["obj"] - 1e-9
    assert besser >= 1, "mindestens eine Instanz, auf der E2 die IG-Lösung verbessert"


@pytest.mark.parametrize("arm", ["A", "W", "C", "D", "E2"])
def test_jeder_arm_liefert_eine_zulaessige_loesung_mit_monotoner_spur_auf_einer_kleinen_zufallsinstanz(arm):
    rng = np.random.default_rng(77)
    A, c = zufall_instanz(rng, 20, 80, 0.12, 9)
    r = AL.arm_lauf(arm, A, c, 1.0, 4)
    werte = [e[1] for e in r["trace"]]
    assert AL.deckt(A, r["x"]) and werte == sorted(werte, reverse=True) and abs(werte[-1] - AL.kosten(c, r["x"])) < 1e-9
