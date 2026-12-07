"""Kern gegen Handrechnung und Aufzählung: jede Einheit an der Mini-Überdeckung (Handbeispiel des Plans), dazu Erzeuger, Löser-Anbindung und `highspy`-Fallen.

Löser-Läufe hier nur auf Mini- und Kleinaufgaben und nur über Wert, Knotenzahl (`mip_max_nodes`) und Zähler, nie über eine Laufzeit."""

import itertools
import subprocess
import sys
from fractions import Fraction

import highspy
import numpy as np
import pytest
from conftest import NAMEN, mini_matrix, sel_von
from helpers import enumerate_opt, zufall_instanz, zulaessige_mengen

import loh_algorithm as AL
import loh_scenario as SC
from loh_rng import SplitMix64

A6, C6 = mini_matrix()
GIER = sel_von({"X", "d", "e"})
X_LP = sel_von({"a", "b"})


# ---------------------------------------------------------------- Zufall und Erzeuger

def test_splitmix64_bekannte_erste_werte():
    s = SplitMix64(0)
    assert [s.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


@pytest.mark.parametrize("seed", [0, 1, 41, 2**63 + 5])
def test_zaehlerfassung_gleich_schleife(seed):
    s = SplitMix64(seed)
    schleife = [s.next_u64() for _ in range(1000)]
    assert [int(v) for v in SC.sm64_block(seed, 1000)] == schleife


def test_gen_sc_eigenschaften_und_wiederholbarkeit():
    A, c = SC.gen_sc(30, 120, 0.05, 7, 5)
    assert A.shape == (30, 120) and c.shape == (120,)
    assert (A.sum(axis=1) >= 2).all(), "jede Zeile von mindestens zwei Spalten gedeckt"
    assert (A.sum(axis=0) >= 1).all(), "jede Spalte deckt mindestens eine Zeile"
    assert set(np.unique(c)) <= set(range(1, 8)) and (c == np.round(c)).all()
    A2, c2 = SC.gen_sc(30, 120, 0.05, 7, 5)
    assert (A == A2).all() and (c == c2).all()
    A3, _ = SC.gen_sc(30, 120, 0.05, 7, 6)
    assert not (A == A3).all()
    assert SC.pruefsumme(A, c) == SC.pruefsumme(A2, c2) != SC.pruefsumme(A3, c)


def test_permutation_ist_wirklich_eine_permutation():
    assert SC.permutation(5, 8, 41, 0) == (None, None)
    pc, pr = SC.permutation(5, 8, 41, 1)
    assert sorted(pc) == list(range(8)) and sorted(pr) == list(range(5))
    assert SC.permutation(5, 8, 41, 1) == (pc, pr) and SC.permutation(5, 8, 41, 2) != (pc, pr)


def test_klassen_parameter():
    assert {k: (v.m, v.n) for k, v in SC.KLASSEN.items()} == {"L": (300, 3000), "M": (200, 1000), "S": (400, 2000), "G": (1000, 5000)}
    assert [v.name for v in SC.KLASSEN.values()] == ["ue_300x3000_k100", "ue_200x1000_k3", "ue_400x2000_k3", "ue_1000x5000_k100"]


# ---------------------------------------------------------------- Handrechnung der Mini-Überdeckung

def test_mini_aufzaehlung_optimum_60_eindeutig():
    wert, mengen = enumerate_opt(A6, C6)
    assert wert == 60 and mengen == [(0, 1)], "Optimum 60 mit {a, b}, eindeutig"
    assert zulaessige_mengen(A6) == 33


def test_dualschranke_von_hand():
    y = np.array([20, 5, 5, 5, 5, 20], float)
    assert (y @ A6 <= C6 + 1e-9).all(), "y ist dual zulässig"
    assert y.sum() == 60 == enumerate_opt(A6, C6)[0], "Dualschranke 60 = Optimum"
    schwach = np.array([10, 5, 5, 5, 5, 10], float)
    assert (schwach @ A6 <= C6 + 1e-9).all() and schwach.sum() == 40, "schwächere Schranke ist gültig, aber kein Beweis"


def test_gier_waehlt_X_d_e_mit_78():
    sel, cover = AL.gier_ergaenzen(A6, C6, np.zeros(6, bool), np.zeros(6, np.float32))
    assert set(np.array(NAMEN)[sel]) == {"X", "d", "e"} and C6[sel].sum() == 78
    assert Fraction(38, 4) == Fraction(19, 2)
    assert Fraction(int(C6[sel].sum()) - 60, 60) == Fraction(3, 10), "Lücke 30 %"
    ohne, _ = AL.ueberfluessige_entfernen(A6, C6, sel, cover)
    assert (ohne == sel).all(), "keine Spalte der Gier-Lösung ist überflüssig"
    x_g, sekunden = AL.gier_loesung(A6, C6)
    assert (x_g == sel).all() and sekunden >= 0


def test_gier_ergaenzen_schritt_fuer_schritt_und_eingaben_bleiben_heil():
    sel0 = np.zeros(6, bool)
    cover0 = np.zeros(6, np.float32)
    AL.gier_ergaenzen(A6, C6, sel0, cover0)
    assert not sel0.any() and not cover0.any(), "die Eingaben bleiben unverändert"
    # von X aus: nächster Quotient d 20/1, e 20/1, f 45/2, a 30/1 (Zeile 1), b 30/1 (Zeile 6): d (Index 3) vor e wegen Gleichstand
    sel, _ = AL.gier_ergaenzen(A6, C6, sel_von({"X"}), A6[:, 2].copy())
    assert set(np.array(NAMEN)[sel]) == {"X", "d", "e"}


def test_ueberfluessige_teuerste_zuerst():
    sel = sel_von({"a", "b", "X"})
    cover = A6 @ sel.astype(np.float32)
    neu, cover2 = AL.ueberfluessige_entfernen(A6, C6, sel, cover)
    assert set(np.array(NAMEN)[neu]) == {"a", "b"} and C6[neu].sum() == 60
    assert (cover2 == A6 @ neu.astype(np.float32)).all(), "die Deckungszähler folgen der Auswahl"
    # die Eingabe bleibt: 98 -> 60
    assert C6[sel].sum() == 98


def test_ig_jeder_schritt_zulaessig_und_nie_schlechter():
    sel, cover = AL.gier_ergaenzen(A6, C6, np.zeros(6, bool), np.zeros(6, np.float32))
    rng = SplitMix64(3)
    wert = float(C6[sel].sum())
    for _ in range(60):
        nsel, ncover = AL.zerstoeren_und_reparieren(A6, C6, sel, cover, 0.7, rng)
        assert AL.deckt(A6, nsel) and (ncover == A6 @ nsel.astype(np.float32)).all()
        if C6[nsel].sum() <= wert:
            sel, cover, wert = nsel, ncover, float(C6[nsel].sum())
    assert wert <= 78


def test_iterated_greedy_deterministisch_mit_max_iter():
    r1 = AL.iterated_greedy(A6, C6, 5.0, 7, frac=0.7, max_iter=40)
    r2 = AL.iterated_greedy(A6, C6, 5.0, 7, frac=0.7, max_iter=40)
    assert r1["obj"] == r2["obj"] and (r1["x"] == r2["x"]).all() and r1["iters"] == 40 == r2["iters"]
    assert AL.deckt(A6, r1["x"]) and 60 <= r1["obj"] <= 78
    werte = [e[1] for e in r1["trace"]]
    assert werte == sorted(werte, reverse=True) and len(set(werte)) == len(werte), "die Spur zeigt nur echte Verbesserungen"
    assert r1["trace"][0][1] == 78 and r1["trace"][0][2] == 0


def test_ig_zerstoerungsanteil_aendert_den_pfad():
    """Zweig-Test: Zerstörungsanteil 0,1 und 0,9 führen auf einer größeren Instanz zu verschiedenen Pfaden (Spuren)."""
    A, c = SC.gen_sc(40, 160, 0.08, 20, 3)
    s1 = AL.iterated_greedy(A, c, 5.0, 1, frac=0.1, max_iter=60)
    s2 = AL.iterated_greedy(A, c, 5.0, 1, frac=0.9, max_iter=60)
    assert s1["trace"] != s2["trace"] or (s1["x"] != s2["x"]).any()


# ---------------------------------------------------------------- Nachbarschaften: Aufzählung gegen die Einheiten

def _enumeriere(A, c, lo, hi):
    """Beste Lösung unter den Schranken durch Aufzählung (unabhängig vom Löser): (Wert, Zahl freier Spalten)."""
    frei = [j for j in range(A.shape[1]) if lo[j] < hi[j]]
    fest = [j for j in range(A.shape[1]) if lo[j] == 1.0]
    best = None
    for r in range(len(frei) + 1):
        for t in itertools.combinations(frei, r):
            x = np.zeros(A.shape[1], bool)
            x[fest + list(t)] = True
            if AL.deckt(A, x) and (best is None or c[x].sum() < best):
                best = float(c[x].sum())
    return best, len(frei)


def test_rins_fixierung_und_grenzen_von_hand():
    fix1, fix0 = AL.rins_fixierung(GIER, np.array([1.0, 1, 0, 0, 0, 0]))
    assert not fix1.any() and list(np.array(NAMEN)[fix0]) == ["f"], "nur f stimmt überein (beide 0)"
    lo, hi = AL.rins_grenzen(6, fix1, fix0, set())
    assert list(hi) == [1, 1, 1, 1, 1, 0] and not lo.any()
    wert, n_frei = _enumeriere(A6, C6, lo, hi)
    assert (wert, n_frei) == (60, 5), "fünf Spalten frei, ein Teil-MIP findet 60"


def test_rins_inkumbent_gleich_lp_nichts_frei_und_freigabe_waechst():
    ab = sel_von({"a", "b"})
    fix1, fix0 = AL.rins_fixierung(ab, np.array([1.0, 1, 0, 0, 0, 0]))
    lo, hi = AL.rins_grenzen(6, fix1, fix0, set())
    assert _enumeriere(A6, C6, lo, hi) == (60, 0), "Inkumbent gleich LP-Lösung: nichts ist frei, kein Gewinn möglich"
    lo, hi = AL.rins_grenzen(6, fix1, fix0, {2})
    assert _enumeriere(A6, C6, lo, hi)[1] == 1


def test_rins_lp_gleich_inkumbent_leere_nachbarschaft_erst_alles_frei_gibt_60():
    x_lp = np.array([0.0, 0, 1, 1, 1, 0])           # gleich dem Gier-Start {X, d, e}
    fix1, fix0 = AL.rins_fixierung(GIER, x_lp)
    lo, hi = AL.rins_grenzen(6, fix1, fix0, set())
    assert _enumeriere(A6, C6, lo, hi) == (78, 0)
    lo, hi = AL.rins_grenzen(6, fix1, fix0, set(range(6)))
    assert _enumeriere(A6, C6, lo, hi)[0] == 60, "alles freigegeben: das ganze Problem, Optimum 60"


def test_rins_nachbarschaft_nie_schlechter_von_jedem_zulaessigen_start():
    n_zul = 0
    for r in range(1, 7):
        for t in itertools.combinations(range(6), r):
            x = np.zeros(6, bool)
            x[list(t)] = True
            if not AL.deckt(A6, x):
                continue
            n_zul += 1
            fix1, fix0 = AL.rins_fixierung(x, np.array([1.0, 1, 0, 0, 0, 0]))
            lo, hi = AL.rins_grenzen(6, fix1, fix0, set())
            wert, _ = _enumeriere(A6, C6, lo, hi)
            assert wert <= C6[x].sum() + 1e-9 and wert == 60
    assert n_zul == 33


def test_freigabe_waehlen_anteil_und_zufall():
    fixiert = np.arange(10, 30)
    assert AL.freigabe_waehlen(fixiert, 0.0, SplitMix64(1)) == set()
    assert AL.freigabe_waehlen(np.array([], int), 0.5, SplitMix64(1)) == set()
    f = AL.freigabe_waehlen(fixiert, 0.25, SplitMix64(1))
    assert len(f) == 5 and f <= set(fixiert.tolist())
    assert AL.freigabe_waehlen(fixiert, 0.25, SplitMix64(1)) == f
    assert AL.freigabe_waehlen(fixiert, 1.0, SplitMix64(1)) == set(fixiert.tolist())


# ---------------------------------------------------------------- Löser: Wert, Schranke, Warmstart, Rückruf

def test_loeser_mini_optimum_schranke_und_warmstart_als_erstes_ereignis():
    r = AL.solve_highs(A6, C6, 10.0, start=GIER.astype(float))
    assert r["bewiesen"] and r["obj"] == 60 and abs(r["bound"] - 60) < 1e-9 and r["zulaessig"]
    assert set(np.array(NAMEN)[r["x"] > 0.5]) == {"a", "b"}
    werte = [e[1] for e in r["trace"]]
    assert werte[0] == 78 and werte[-1] == 60, werte
    ohne = AL.solve_highs(A6, C6, 10.0)
    assert ohne["obj"] == 60 and ohne["bewiesen"]


def test_loeser_spaltenordnung_aendert_das_ergebnis_nicht():
    pc, pr = [5, 3, 1, 0, 2, 4], [3, 1, 5, 0, 2, 4]
    r = AL.solve_highs(A6, C6, 10.0, perm_cols=pc, perm_rows=pr)
    assert r["obj"] == 60 and set(np.array(NAMEN)[r["x"] > 0.5]) == {"a", "b"}, "x kommt in den Spalten der Eingabe zurück"


def _folge_weg2(start):
    folge = []
    h = AL.neue_highs(A6, C6)
    AL.setze_option(h, "mip_rel_gap", 0.0)
    h.setCallback(lambda typ, text, out, inp, user: folge.append(float(out.objective_function_value)), None)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    sol = highspy.HighsSolution()
    sol.col_value = [float(v) for v in start]
    h.setSolution(sol)
    h.run()
    return folge


def test_beide_rueckrufwege_liefern_dieselbe_folge():
    weg1 = [e[1] for e in AL.solve_highs(A6, C6, 10.0, start=GIER.astype(float))["trace"]]
    weg2 = _folge_weg2(GIER)
    assert weg1 == weg2 and weg1[0] == 78 and weg1[-1] == 60


def test_rueckruf_mit_falscher_argumentzahl_endet_still_ohne_optimum():
    """Falle: Weg 2 mit vier statt fünf Argumenten wirft keine Ausnahme; der Modellstatus ist nicht `kOptimal` (kSolveError)."""
    h = AL.neue_highs(A6, C6)
    h.setCallback(lambda typ, text, out, inp: None, None)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    sol = highspy.HighsSolution()
    sol.col_value = [float(v) for v in GIER]
    h.setSolution(sol)
    h.run()
    assert h.getModelStatus() != highspy.HighsModelStatus.kOptimal


def test_node_limit_gibt_es_nicht_mip_max_nodes_schon():
    h = AL.neue_highs(A6, C6)
    with pytest.raises(ValueError):
        AL.setze_option(h, "node_limit", 5)
    AL.setze_option(h, "mip_max_nodes", 0)


def test_threads_nach_dem_ersten_lauf_anders_gesetzt_meldet_fehler():
    """Falle (Prozesszustand, darum in einem eigenen Prozess): nach einem `run()` mit threads = 1 meldet ein späteres `threads = 2` den Fehler beim `run()`."""
    code = ("import highspy, numpy as np\n"
            "from highspy import Highs\n"
            "def mk(t):\n"
            "    h = Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', t)\n"
            "    h.addVars(2, np.zeros(2), np.ones(2)); h.changeColsCost(2, np.arange(2, dtype=np.int32), np.ones(2))\n"
            "    h.addRow(1.0, highspy.kHighsInf, 2, np.arange(2, dtype=np.int32), np.ones(2)); return h\n"
            "a = mk(1); a.run()\n"
            "b = mk(2)\n"
            "print(b.run() == highspy.HighsStatus.kError)\n")
    aus = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert aus.stdout.strip() == "True", aus.stderr


def test_lp_relaxation_mini_wert_60_und_x_ist_a_b():
    x, z, it = AL.lp_relaxation(A6, C6)
    assert abs(z - 60) < 1e-9 and np.allclose(x, [1, 1, 0, 0, 0, 0], atol=1e-9) and it >= 0


def test_lp_wert_hoechstens_optimum_und_loesung_zulaessig_im_relaxierten():
    rng = np.random.default_rng(11)
    for _ in range(25):
        A, c = zufall_instanz(rng, 7, 9)
        x, z, _ = AL.lp_relaxation(A, c)
        opt, _ = enumerate_opt(A, c)
        assert z <= opt + 1e-7 and (A @ x >= 1 - 1e-7).all() and (x >= -1e-9).all() and (x <= 1 + 1e-9).all()


# ---------------------------------------------------------------- E2 und die Arme auf der Mini-Überdeckung

def test_e2_findet_60_in_einem_teil_mip():
    r = AL.rins_matheuristik(A6, C6, 10.0, 5, GIER, teil_limit=1.0, max_teil=1)
    assert r["obj"] == 60 and r["iters"] == 1 and r["verbessert"] == 1 and AL.deckt(A6, r["x"])
    assert r["trace"][0][1] == 78 and r["trace"][-1][1] == 60 and r["r_ende"] == 0.0


def test_e2_inkumbent_gleich_lp_waechst_r_und_bleibt_zulaessig():
    r = AL.rins_matheuristik(A6, C6, 10.0, 5, sel_von({"a", "b"}), teil_limit=1.0, schritt=0.5, max_teil=4)
    assert r["obj"] == 60 and r["verbessert"] == 0 and r["iters"] == 4 and r["r_ende"] == 1.0, "ohne Verbesserung wächst r bis 1"


def test_e2_nie_schlechter_als_der_start_auf_zufallsinstanzen():
    rng = np.random.default_rng(5)
    for k in range(6):
        A, c = zufall_instanz(rng, 12, 40, 0.2, 9)
        x0, _ = AL.gier_loesung(A, c)
        r = AL.rins_matheuristik(A, c, 5.0, k, x0.astype(float), teil_limit=1.0, teil_knoten=200, max_teil=3)
        assert AL.deckt(A, r["x"]) and r["obj"] <= c[x0].sum() + 1e-9 and r["obj"] == c[r["x"] > 0.5].sum()


@pytest.mark.parametrize("arm", ["A", "W", "C", "D", "E2"])
def test_jeder_arm_auf_der_mini_aufgabe(arm):
    r = AL.arm_lauf(arm, A6, C6, 0.5, 3)
    assert AL.deckt(A6, r["x"]) and r["obj"] == C6[r["x"] > 0.5].sum() and r["obj"] >= 60
    werte = [e[1] for e in r["trace"]]
    assert werte == sorted(werte, reverse=True) and werte[-1] == r["obj"]
    if arm in ("A", "W"):
        assert r["obj"] == 60 and r["bewiesen"]


def test_arm_lauf_unbekannter_arm():
    with pytest.raises(ValueError):
        AL.arm_lauf("Z", A6, C6, 0.5, 3)


def test_orakel_loeser_gegen_aufzaehlung_auf_zufallsinstanzen():
    rng = np.random.default_rng(2)
    for _ in range(30):
        A, c = zufall_instanz(rng, 8, 11)
        wahr, _ = enumerate_opt(A, c)
        r = AL.solve_highs(A, c, 20.0)
        assert r["bewiesen"] and r["obj"] == wahr and AL.deckt(A, r["x"])
