"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle an ihrer Grenze, jede Zahl im Text, jeder Zweig; Wahrheit an den Rändern der Regler."""

import math

import loh_evaluation as ev


# ---------------------------------------------------------------- Experiment 1

def test_end_loeser_besser_nennt_beide_werte_und_die_zaehlung():
    art, text = ev.verdict_end("Iterated Greedy", 120.0, 100.0, 1, 2, 6, 9, 10.0, a_zeit5=1.0)
    assert art == "warning" and "Der Löser allein ist am Ende besser (100 gegen 120 bei Iterated Greedy)" in text
    assert "10 s, 9 Läufe dieser Klasse: 1 besser, 2 gleich, 6 schlechter" in text and "Die Zählung gilt" not in text


def test_end_gegner_besser_gleich_und_ohne_loesung():
    art, text = ev.verdict_end("Hybrid", 99.5, 100.0, 5, 1, 3, 9, 10.0, a_zeit5=1.0)
    assert art == "success" and "99,5 gegen 100" in text and "ein Lauf sagt wenig" in text
    art, text = ev.verdict_end("Hybrid", 100.0, 100.0 + 1e-12, 0, 9, 0, 9, 10.0, a_zeit5=1.0)
    assert art == "info" and "Gleicher Endwert 100" in text
    art, text = ev.verdict_end("Hybrid", None, 100.0, 0, 0, 9, 9, 2.0)
    assert art == "warning" and "Bis 2 s hat Hybrid noch keine Lösung" in text
    art, text = ev.verdict_end("Hybrid", 100.0, None, 9, 0, 0, 9, 2.0)
    assert art == "warning" and "der Löser allein noch keine Lösung" in text


def test_end_budget_unter_dem_eingefrorenen_und_loeser_ohne_fuenf_prozent_werden_gesagt():
    _, text = ev.verdict_end("Hybrid", 99.0, 100.0, 5, 1, 3, 9, 4.0, a_zeit5=None)
    assert "Die Zählung gilt für 10 s, dieser Lauf hat 4 s." in text
    assert "hatte hier bis 4 s keine Lösung höchstens 5 % über dem Bezug" in text
    assert "Ausschnitt des eingefrorenen 10-s-Laufs" in text and "IG-Phase" not in text, "die IG-Phase wird nur bei D und E2 genannt"


def test_end_budget_unter_dem_eingefrorenen_nennt_bei_d_und_e2_die_feste_ig_phase():
    for arm in ("D IG, dann Löser mit Warmstart", "E2 Matheuristik (RINS-artig)"):
        _, text = ev.verdict_end(arm, 99.0, 100.0, 5, 1, 3, 9, 4.0, a_zeit5=1.0)
        assert f"Die IG-Phase von {arm.split()[0]} dauert im eingefrorenen Lauf 2 s (20 % von 10 s), nicht 20 % von 4 s." in text
    _, text = ev.verdict_end("D IG, dann Löser mit Warmstart", 99.0, 100.0, 5, 1, 3, 9, 10.0, a_zeit5=1.0)
    assert "IG-Phase" not in text and "Ausschnitt" not in text


# ---------------------------------------------------------------- Experiment 2

def test_crossing_alle_zweige():
    art, text = ev.verdict_crossing([None] * 9, 10.0, "Iterated Greedy")
    assert art == "warning" and "In keinem der 9 Läufe holt der Löser allein Iterated Greedy bis 10 s ein" in text
    art, text = ev.verdict_crossing([0.5, 1.5, None, 2.5], 10.0, "IG")
    assert art == "warning" and "In 1 von 4 Läufen" in text and "in den übrigen 3 ab 1,5 s im Median" in text and "Spanne 0,5 bis 2,5 s" in text
    art, text = ev.verdict_crossing([0.1, 0.1, 0.1], 10.0, "IG")
    assert art == "info" and "in allen 3 Läufen an jedem Gitterpunkt (Gitter 0,1 s) nicht schlechter" in text
    assert "Gleichstand zählt dazu, auch wenn beide noch keine Lösung haben" in text and "von Anfang an" not in text
    art, text = ev.verdict_crossing([0.2, 1.0, 3.0], 10.0, "IG", n_bewiesen=2)
    assert art == "success" and "Ab 1,0 s im Median" in text and "Spanne 0,2 bis 3,0 s, 3 Läufe" in text
    assert "ist der Löser allein an jedem Gitterpunkt (Gitter 0,1 s) nicht schlechter als IG" in text
    assert "In 2 von 3 Läufen hat der Löser bis 10 s bewiesen" in text and "Wiederholmessung" not in text


def test_crossing_beweise_am_rand_nennen_die_wiederholmessung_nur_bei_anderer_zahl():
    _, text = ev.verdict_crossing([0.2, 1.0, 3.0], 10.0, "IG", n_bewiesen=6, n_bewiesen_wdh=1)
    assert "In der Wiederholmessung des Lösers allein (dieselbe Einstellung, später gemessen) waren es 1 von 3 Läufen" in text
    _, text = ev.verdict_crossing([0.2, 1.0, 3.0], 10.0, "IG", n_bewiesen=3, n_bewiesen_wdh=3)
    assert "Wiederholmessung" not in text
    _, text = ev.verdict_crossing([0.2, 1.0, 3.0], 10.0, "IG", n_bewiesen=0, n_bewiesen_wdh=1)
    assert "Wiederholmessung" not in text and "bewiesen" not in text


def test_crossing_grenze_am_gitter():
    assert ev.verdict_crossing([0.1, 0.1], 10.0, "IG")[0] == "info"
    assert ev.verdict_crossing([0.1, 0.2], 10.0, "IG")[0] == "success"


# ---------------------------------------------------------------- Experiment 3

def test_rank_gleich_entgegengesetzt_gleicher_endwert_und_ohne_loesung():
    art, text = ev.verdict_rank(100.0, 110.0, 0.02, 0.05, "A", "C")
    assert art == "success" and "ordnen A und C gleich" in text and "0,0200 gegen 0,0500" in text
    art, text = ev.verdict_rank(100.0, 110.0, 0.09, 0.05, "A", "C")
    assert art == "warning" and "entgegengesetzt" in text and "(100 gegen 110)" in text
    art, text = ev.verdict_rank(100.0, 100.0, 0.09, 0.05, "A", "C")
    assert art == "info" and "Gleicher Endwert (100)" in text and "0,0900 (A) und 0,0500 (C)" in text
    for t in (text, ev.verdict_rank(100.0, 110.0, 0.02, 0.05, "A", "C")[1], ev.verdict_rank(100.0, 110.0, 0.09, 0.05, "A", "C")[1]):
        assert "Andere Fenster ändern das Integral; ein anderer Bezug nur dort, wo er einen anderen Wert hat." in t
    assert ev.verdict_rank(None, 100.0, 1.0, 0.1)[0] == "info"
    art, text = ev.verdict_rank(100.0, 110.0, 0.05, 0.05)
    assert art == "info" and "gleiche Primalintegrale" in text


# ---------------------------------------------------------------- Experiment 5

def test_find_prove_schwellen_am_band():
    # Band 1/s bis s mit s = max(1,1; Streuung): hier s = 1,5
    assert ev.verdict_find_prove(1.0, 10.0, 15.0, 25.0, 1.5)[0] == "info"           # w = 1,5 genau an der Grenze: im Rahmen
    assert ev.verdict_find_prove(1.0, 10.0, 15.1, 25.0, 1.5)[0] == "warning"
    assert ev.verdict_find_prove(1.0, 15.0, 10.0, 25.0, 1.5)[0] == "info"           # w = 0,667 = 1/1,5
    assert ev.verdict_find_prove(1.0, 15.1, 10.0, 25.0, 1.5)[0] == "success"
    art, text = ev.verdict_find_prove(1.0, 10.0, 12.0, 25.0, 1.0)                    # s unter S_MIN wird auf 1,1 angehoben
    assert "Band 0,91 bis 1,10" in text
    _, text = ev.verdict_find_prove(1.0, 10.0, 10.5, 25.0, 1.5)
    assert "im Rahmen der Streuung" in text and "das Beweisen verkürzt der Start hier nicht erkennbar" in text and "Finden" not in text


def test_find_prove_texte_nennen_zahlen_und_ohne_streuung_gilt_das_weite_band():
    art, text = ev.verdict_find_prove(2.5, 10.0, 30.0 / 2, 25.0)
    assert f"Band {ev.zahl(1 / ev.S_EINZEL)} bis {ev.zahl(ev.S_EINZEL)}" in text
    assert "Der beste Wert lag nach 2,50 s vor, der Beweis nach 10,00 s (Anteil 25 %)" in text and "das 1,50-fache" in text
    art, text = ev.verdict_find_prove(None, None, None, 25.0)
    assert art == "warning" and "In keiner Fassung bewiesen bis 25 s" in text and "keine Zeitangabe" in text
    art, text = ev.verdict_find_prove(2.0, 10.0, None, 25.0)
    assert art == "warning" and "mit Start bewies der Löser bis 25 s nicht" in text and "mindestens das 2,50-fache" in text
    art, text = ev.verdict_find_prove(2.0, None, 10.0, 25.0)
    assert art == "info" and "ohne Start nicht bewiesen bis 25 s" in text and "höchstens das 0,40-fache" in text


# ---------------------------------------------------------------- Experiment 4

def test_heuristics_rauschgrenzen_inklusive():
    art, text = ev.verdict_heuristics(1.0, 1.5, 1.0, 1.5, 0, 0, 8, 6.0)
    assert art == "info" and "Unterschied unter der festgelegten Schwelle" in text and "Median 1,50 gegen 1,00 s" in text and "0 gegen 0 von 8" in text
    assert "kleinere Unterschiede sind damit nicht ausgeschlossen" in text and "messbar" not in text and "vorab" not in text
    assert ev.verdict_heuristics(1.0, 1.51, 1.0, 1.0, 0, 0, 8, 6.0)[0] == "warning"
    assert ev.verdict_heuristics(1.0, 1.0, 1.0, 1.51, 0, 0, 8, 6.0)[0] == "warning"
    assert ev.verdict_heuristics(1.0, 1.0, 1.0, 1.0, 0, 1, 8, 6.0)[0] == "warning"


def test_heuristics_unendliche_zeit_und_nie_zaehlung():
    art, text = ev.verdict_heuristics(1.0, math.inf, 1.0, 9.5, 0, 5, 8, 6.0)
    assert art == "warning" and "nie (mindestens die Hälfte der Läufe" in text and "Faktor" not in text
    assert "Endlücke nach 6 s im Mittel 9,50 % gegen 1,00 %" in text and "in 5 von 8 Läufen nicht auf 5 % (Standard: 0)" in text
    art, text = ev.verdict_heuristics(2.0, 5.0, 1.0, 3.0, 0, 1, 8, 6.0)
    assert "Faktor 2,5" in text


# ---------------------------------------------------------------- Kernfrage je Klasse

def test_klasse_verdikt_nennt_beide_zeiten_zaehlung_und_beweise():
    art, text = ev.verdict_class("L", (1.0, 2.0, 3.0, 0), (4.0, 5.0, 6.0, 1), (0, 1, 8, 9), 9, 9)
    assert art == "info" and "Klasse L" in text and "Löser allein im Median 2,00 s (Spanne 1,00 bis 3,00 s)" in text
    assert "IG im Median 5,00 s (Spanne 4,00 bis 6,00 s, 1 Läufe nie)" in text and "Der Löser allein ist früher brauchbar als die IG." in text
    assert "0 besser, 1 gleich, 8 schlechter" in text and "Der Löser bewies bis 10 s in 9 von 9 Läufen." in text and "Wiederholmessung" not in text


def test_klasse_verdikt_nennt_die_wiederholmessung_nur_bei_anderer_zahl():
    args = ("M", (1.0, 2.0, 3.0, 0), (4.0, 5.0, 6.0, 1), (0, 1, 8, 9), 6, 9)
    _, text = ev.verdict_class(*args, n_bewiesen_wdh=1)
    assert "Der Löser bewies bis 10 s in 6 von 9 Läufen." in text and "am Rand des Budgets" in text and "waren es 1 von 9 Läufen" in text
    assert "Wiederholmessung" not in ev.verdict_class(*args, n_bewiesen_wdh=6)[1] and "Wiederholmessung" not in ev.verdict_class(*args)[1]


def test_klasse_verdikt_zweige_frueh_und_ohne_beweis():
    _, text = ev.verdict_class("S", (None, None, None, 9), (1.0, 1.0, 1.0, 0), (9, 0, 0, 9), 0, 9)
    assert "in keinem Lauf" in text and "Die IG ist früher brauchbar als der Löser allein." in text and "bewies bis 10 s in keinem der 9 Läufe" in text
    assert "Bezug ist bei Instanzen, die ein Referenzlauf bewiesen hat, das Optimum, sonst die beste bekannte Obergrenze" in text
    assert "die Bezugswerte sind beste bekannte Obergrenzen" not in text, "falsch für G41: dort ist der Bezug das bewiesene Optimum"
    _, text = ev.verdict_class("S", (None, None, None, 9), (None, None, None, 9), (0, 9, 0, 9), 0, 9)
    assert "Weder der Löser allein noch die IG" in text
    _, text = ev.verdict_class("S", (1.0, 1.0, 1.0, 0), (1.0, 1.0, 1.0, 0), (0, 9, 0, 9), 0, 9)
    assert "gleich früh" in text
