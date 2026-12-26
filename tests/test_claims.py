"""Jede Zahl der README und der App-Texte, nachgerechnet aus den eingefrorenen Messungen (`loh_kurven.json`) mit denselben Auswertungsfunktionen wie die App.

Die Tests bauen den erwarteten Text aus den Daten (mit dem Dezimalkomma der README) und prüfen, dass er in der README steht; steht dort eine andere Zahl, schlägt der Test fehl.
Die Messung selbst ist Wanduhr auf einem belasteten Rechner: Die Zahlen sind ein Befund dieser Messung, kein Wert, den ein neuer Lauf wiederholt; der Erzeuger
(`tools/loh_make_tables.py --check`) prüft die Datei, nicht die Zeiten. Hier steht keine Laufzeitschwelle für einen neuen Lauf, nur die Zahlen der eingefrorenen Datei."""

import re
import statistics
from pathlib import Path

import numpy as np
import pytest

import loh_constants as C
import loh_evaluation as EV
import loh_measures as M

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
z = EV.zahl


@pytest.fixture(scope="module")
def d():
    return EV.lade_daten()


def in_readme(*teile):
    for t in teile:
        assert t in README, f"nicht in der README: {t!r}"


def z5_text(d, kl, a, liste="kurven"):
    mi, me, ma, k = M.median_spanne(EV.zeiten5(d, kl, a, liste))
    return f"{z(me)} ({z(mi)} bis {z(ma)})" + (f", {k} nie" if k else "")


def kz_klasse(d, kl, a, T=C.T_FROZEN):
    return [EV.kennzahlen(r["arme"][a], EV.bezug_von(d, kl, r["seed"]), T) for r in EV.laeufe(d, kl)]


# ---------------------------------------------------------------- Aufbau der Messung

def test_aufbau_und_umgebung(d):
    m = d["meta"]
    assert (len(C.KLASSEN), len(C.MESS_SEEDS), len(d["kurven"])) == (4, 3, 36) and m["threads"] == 1 and m["highspy"] == "1.16.1"
    in_readme("`highspy` 1.16.1", f"Python {m['python']}", f"{m['kerne']} Kerne", "4 Klassen", "3 Instanzen", "36 Läufe", "T = 10 s")
    assert C.T_FROZEN == m["T"] == 10.0 and C.BEWEIS_LIMIT == m["beweis_limit"] and C.HEUR_T == m["heur_T"]


def test_klassen_der_readme_stimmen_mit_dem_erzeuger(d):
    import loh_scenario as SC
    for kl, text in (("L", "300 × 3 000"), ("M", "200 × 1 000"), ("S", "400 × 2 000"), ("G", "1 000 × 5 000")):
        k = SC.KLASSEN[kl]
        assert text == f"{k.m:,} × {k.n:,}".replace(",", " ")
        in_readme(text)


# ---------------------------------------------------------------- Kernbefund: Zählungen und Verhältnisse

def zaehlung_gesamt(d, x, y="A"):
    t = np.zeros(4, int)
    for kl in C.KLASSEN:
        t += np.array(EV.zaehlung(d, kl, x, y))
    return t.tolist()


def test_endwert_zaehlungen_gegen_den_loeser_allein(d):
    for x, erwartet in (("C", [1, 11, 24, 36]), ("W", [6, 28, 2, 36]), ("D", [7, 27, 2, 36]), ("E2", [14, 19, 3, 36])):
        t = zaehlung_gesamt(d, x)
        assert t == erwartet, (x, t)
        in_readme(f"{t[0]} besser, {t[1]} gleich, {t[2]} schlechter")
    t = zaehlung_gesamt(d, "E2", "W")
    assert t == [11, 23, 2, 36]
    c = zaehlung_gesamt(d, "C")
    assert c[1] + c[2] == 35
    in_readme("in 35 von 36 Läufen nicht schlechter")
    in_readme(f"{t[0]} besser, {t[1]} gleich, {t[2]} schlechter (36 Läufe)")


def test_e2_gewinne_liegen_auf_s_und_g(d):
    je_klasse = {kl: EV.zaehlung(d, kl, "E2", "A") for kl in C.KLASSEN}
    assert [je_klasse[kl][0] for kl in C.KLASSEN] == [0, 1, 6, 7]
    assert je_klasse["S"][0] + je_klasse["G"][0] == 13
    assert [je_klasse[kl][2] for kl in C.KLASSEN] == [0, 0, 2, 1]
    in_readme("13 davon auf S und G", "S 6 besser, 1 gleich, 2 schlechter", "G 7 besser, 1 gleich, 1 schlechter")


def test_primalintegral_tabelle_und_verhaeltnisse(d):
    for a in C.ARMS:
        zeile = "| " + C.ARM_NAME[a] + " | " + " | ".join(z(EV.integral_mittel(d, kl, a), 4) for kl in C.KLASSEN) + " |"
        in_readme(zeile)
    pa = {kl: EV.integral_mittel(d, kl, "A") for kl in C.KLASSEN}
    v_w = [pa[kl] / EV.integral_mittel(d, kl, "W") for kl in C.KLASSEN]
    assert min(v_w) > 1.3 and max(v_w) < 21.5
    in_readme(f"{z(min(v_w), 1)}- bis {z(max(v_w), 1)}-fach")
    v_d_m = pa["M"] / EV.integral_mittel(d, "M", "D")
    assert v_d_m < 1
    in_readme(f"A/D = {z(v_d_m)}")
    v_d_l = pa["L"] / EV.integral_mittel(d, "L", "D")
    in_readme(f"{z(v_d_l, 1)}-fach")


def test_hilfe_schadet_auf_m_kommt_aus_der_bezahlten_ig_zeit_nicht_aus_dem_warmstart(d):
    pi = {a: EV.integral_mittel(d, "M", a) for a in C.ARMS}
    assert pi["D"] > pi["A"] > pi["W"], "D schlechter als A (bezahlte IG-Zeit), W besser als A (Warmstart allein schadet nicht)"
    kleiner = sum(a["pi"] < b["pi"] - 1e-12 for a, b in zip(kz_klasse(d, "M", "D"), kz_klasse(d, "M", "A")))
    assert kleiner == 2
    in_readme("D hat nur in 2 von 9 Läufen ein kleineres Primalintegral als A")


def test_endlueckentabelle(d):
    for a in C.ARMS:
        zellen = []
        for kl in C.KLASSEN:
            ks = kz_klasse(d, kl, a)
            bew = sum(bool(r["arme"][a].get("bewiesen")) for r in EV.laeufe(d, kl))
            zellen.append(f"{z(np.mean([k['luecke'] for k in ks]))} / {z(max(k['luecke'] for k in ks))}" + (f"; bewiesen {bew} von 9" if a in ("A", "W", "D") else ""))
        in_readme("| " + C.ARM_NAME[a] + " | " + " | ".join(zellen) + " |")


# ---------------------------------------------------------------- Anlaufzeit, Kreuzung, erste Lösung

def test_anlaufzeit_tabelle(d):
    for a in C.ARMS:
        in_readme("| " + C.ARM_NAME[a] + " | " + " | ".join(z5_text(d, kl, a) for kl in C.KLASSEN) + " |")


def test_gegenlage_die_ig_ist_nur_auf_l_und_g_frueher_im_median(d):
    med = {(kl, a): M.median_spanne(EV.zeiten5(d, kl, a))[1] for kl in C.KLASSEN for a in ("A", "C")}
    assert med["L", "C"] < med["L", "A"] and med["G", "C"] < med["G", "A"] and med["M", "A"] < med["M", "C"] and med["S", "A"] < med["S", "C"]
    in_readme("Nur auf L und G ist die IG im Median früher bei höchstens 5 % über dem Bezug")


def test_auf_l_ist_die_ig_in_jedem_lauf_frueher_auf_g_nicht(d):
    a, c = EV.zeiten5(d, "L", "A"), EV.zeiten5(d, "L", "C")
    assert all(x > y for x, y in zip(a, c)) and max(c) < min(a)
    a, c = EV.zeiten5(d, "G", "A"), EV.zeiten5(d, "G", "C")
    assert sum(x > y for x, y in zip(a, c)) < 9 and max(c) > min(a), "auf G überlappen sich die Spannen"
    in_readme("auf L in allen 9 Läufen", f"auf G in {sum(x > y for x, y in zip(a, c))} von 9 Läufen")


def test_kreuzung_tabelle(d):
    for g in ("C", "D", "E2", "W"):
        zellen = []
        for kl in C.KLASSEN:
            mi, me, ma, k = M.median_spanne(EV.kreuzungen(d, kl, g))
            zellen.append(f"{z(me, 1)} ({z(mi, 1)} bis {z(ma, 1)})" + (f", {k} keine" if k else ""))
        in_readme(f"| Löser allein gegen {C.ARM_KURZ[g]} | " + " | ".join(zellen) + " |")


def test_erste_gemeldete_loesung_ist_wertlos(d):
    q = [r["arme"]["A"]["trace"][0][1] / EV.bezug_von(d, r["klasse"], r["seed"]) for r in d["kurven"]]
    in_readme(f"das {z(min(q), 0)}- bis {z(max(q), 0)}-fache des Bezugs")
    assert min(q) > 30


def test_zaehleinheiten(d):
    for kl in C.KLASSEN:
        rs = EV.laeufe(d, kl)
        in_readme(f"| {kl} | {z(np.mean([r['arme']['C']['iters'] for r in rs]), 0)} | {z(np.median([r['arme']['A']['nodes'] for r in rs]), 0)} | "
                  f"{z(np.median([r['arme']['A']['simplex'] for r in rs]), 0)} | {z(np.mean([r['arme']['E2']['teil_mips'] for r in rs]), 1)} | "
                  f"{z(np.mean([r['arme']['E2']['verbessert'] for r in rs]), 1)} |")


# ---------------------------------------------------------------- Wiederholbarkeit

def test_wiederholmessung_des_loesers_allein(d):
    for kl in C.KLASSEN:
        a1, a2 = M.median_spanne(EV.zeiten5(d, kl, "A"))[1], M.median_spanne(EV.zeiten5(d, kl, "A", "a_wdh"))[1]
        in_readme(f"| {kl} | {z(a1)} | {z(a2)} |")
        gleich = sum(EV.lauf(d, kl, r["seed"], r["rep"])["arme"]["A"]["obj"] == r["arme"]["A"]["obj"] for r in EV.laeufe(d, kl, "a_wdh"))
        assert gleich == 9, "Endwert in der Wiederholmessung gleich (alle 36 Läufe)"
    in_readme("Endwerte in allen 36 Läufen der Wiederholmessung gleich")
    knoten_gleich_l = sum(EV.lauf(d, "L", r["seed"], r["rep"])["arme"]["A"]["nodes"] == r["arme"]["A"]["nodes"] for r in EV.laeufe(d, "L", "a_wdh"))
    assert knoten_gleich_l == 9
    in_readme("Knotenzahl auf L in 9 von 9 Läufen gleich")
    sek1 = np.median([EV.lauf(d, "L", r["seed"], r["rep"])["arme"]["A"]["sec"] for r in EV.laeufe(d, "L", "a_wdh")])
    sek2 = np.median([r["arme"]["A"]["sec"] for r in EV.laeufe(d, "L", "a_wdh")])
    in_readme(f"Beweiszeit auf L im Median {z(sek1)} gegen {z(sek2)} s")
    g1, g2 = M.median_spanne(EV.zeiten5(d, "G", "A"))[1], M.median_spanne(EV.zeiten5(d, "G", "A", "a_wdh"))[1]
    in_readme(f"bis zum {z(g2 / g1, 1)}-Fachen")


# ---------------------------------------------------------------- Referenzläufe und Bezug

def test_referenzlaeufe_bewiesen_und_von_scipy_bestaetigt(d):
    bew = [k for k, r in d["instanzen"].items() if r["klasse"] in C.KLASSEN and r["seed"] in C.MESS_SEEDS and r["ref"]["bewiesen"]]
    assert sorted(bew) == ["G41", "L41", "L42", "L43", "M41", "M42"]
    for k in bew:
        assert d["instanzen"][k]["scipy"]["status"] == 0 and d["instanzen"][k]["scipy"]["obj"] == d["instanzen"][k]["ref"]["obj"]
    in_readme("6 von 12 Instanzen", "L41, L42, L43, M41, M42 und G41")


def test_luecke_zur_schranke_der_nicht_bewiesenen_instanzen(d):
    luecken = {}
    for k in ("S41", "S42", "S43", "M43", "G42", "G43"):
        r = d["instanzen"][k]["ref"]
        assert not r["bewiesen"]
        luecken[k] = 100 * (r["obj"] - r["bound"]) / r["bound"]
    in_readme(f"S {z(min(luecken['S41'], luecken['S42'], luecken['S43']), 1)} bis {z(max(luecken['S41'], luecken['S42'], luecken['S43']), 1)} %")
    assert max(luecken["M43"], luecken["G42"], luecken["G43"]) < 4


def test_bezug_verbessert_sich_durch_arme_auf_s_und_g(d):
    besser = [k for k, b in d["bezug"].items() if k[0] in "SG" and int(k[1:]) in C.MESS_SEEDS and b < d["instanzen"][k]["ref"]["obj"] - 1e-9]
    assert sorted(besser) == ["G43", "S42", "S43"]
    in_readme("Bei 3 von 12 Instanzen (S42, S43, G43) liegt der Bezug unter dem Wert des 40-s-Referenzlaufs")


# ---------------------------------------------------------------- Rangumkehr (Experiment 3)

def test_rangumkehr_zahlen(d):
    u, p = EV.rangumkehr(d)
    assert (u, p) == (23, 169)
    in_readme(f"{u} von {p} Armpaaren")
    je = {kl: EV.rangumkehr(d, kl) for kl in C.KLASSEN}
    in_readme(", ".join(f"{kl} {a} von {b}" for kl, (a, b) in je.items()))
    assert je["M"][0] == 0
    for T in (2, 5):
        a, b = EV.rangumkehr(d, None, T)
        in_readme(f"bei T = {T} s {a} von {b}")
        assert a > u, "kürzeres Fenster: mehr Umkehrungen"
    a, b = EV.rangumkehr(d, None, 10.0, C.BEZUG_REF)
    in_readme(f"mit dem Referenzlauf als Bezug {a} von {b}", f"S {EV.rangumkehr(d, 'S', 10.0, C.BEZUG_REF)[0]} von {EV.rangumkehr(d, 'S', 10.0, C.BEZUG_REF)[1]}")


def test_primalintegral_verhaeltnis_a_zu_d_auf_l_haengt_kaum_am_fenster(d):
    v = []
    for T in (2, 5, 10):
        pa = np.mean([EV.kennzahlen(r["arme"]["A"], EV.bezug_von(d, "L", r["seed"]), T)["pi"] for r in EV.laeufe(d, "L")])
        pd_ = np.mean([EV.kennzahlen(r["arme"]["D"], EV.bezug_von(d, "L", r["seed"]), T)["pi"] for r in EV.laeufe(d, "L")])
        v.append(pa / pd_)
    in_readme(f"A/D auf L: {z(v[0], 1)} bei T = 2 s, {z(v[1], 1)} bei 5 s, {z(v[2], 1)} bei 10 s")


# ---------------------------------------------------------------- Heuristik-Schalter (Experiment 4)

def test_heuristik_schalter_tabelle_und_faktoren(d):
    for kl in C.HEUR_KLASSEN:
        zeilen = EV.heuristik_zeilen(d, kl)
        for konf, h in zeilen.items():
            med = "nie" if h["median"] == float("inf") else z(h["median"])
            spanne = "–" if h["min"] is None else f"{z(h['min'])} bis {z(h['max'])}"
            in_readme(f"| {kl} | {konf} | {med} | {spanne} | {h['nie']} von {h['n']} | {z(h['luecke_mittel'])} / {z(h['luecke_max'])} |")
        assert zeilen["Standard"]["n"] == 8
        for konf in ("ohne RINS und RENS", "ohne Root-Reduced-Cost"):
            assert abs(zeilen[konf]["luecke_mittel"] - zeilen["Standard"]["luecke_mittel"]) < 0.4, (kl, konf)
    s0, s1 = EV.heuristik_zeilen(d, "S")["Standard"]["luecke_mittel"], EV.heuristik_zeilen(d, "S")["ohne Root-Reduced-Cost"]["luecke_mittel"]
    in_readme(f"um höchstens 0,4 Punkte vom Standard, am größten bei S ohne Root-Reduced-Cost: {z(s1)} gegen {z(s0)} %")
    s, g = EV.heuristik_zeilen(d, "S"), EV.heuristik_zeilen(d, "G")
    assert s["ohne Feasibility Jump"]["median"] == float("inf") and s["ohne Feasibility Jump"]["nie"] == 4
    f_g = g["ohne Feasibility Jump"]["median"] / g["Standard"]["median"]
    in_readme(f"Faktor {z(f_g, 1)}")
    assert g["alle aus"]["nie"] == 4 and s["alle aus"]["nie"] == 7


def test_nur_feasibility_jump_ist_wesentlich_nach_dem_vorab_festgelegten_kriterium(d):
    """Kriterium (Kopf des Erzeugers): wesentlich, wenn der Median ohne den Schalter mehr als doppelt so lang ist wie beim Standard ODER mehr als ein Viertel der Läufe
    nie auf 5 % kommt (beim Standard weniger als ein Zehntel)."""
    wesentlich = {}
    for kl in C.HEUR_KLASSEN:
        zeilen = EV.heuristik_zeilen(d, kl)
        std = zeilen["Standard"]
        for konf in ("ohne Feasibility Jump", "ohne RINS und RENS", "ohne Root-Reduced-Cost"):
            h = zeilen[konf]
            wesentlich[kl, konf] = h["median"] > 2 * std["median"] or (h["nie"] / h["n"] > 0.25 and std["nie"] / std["n"] < 0.1)
    assert wesentlich == {("S", "ohne Feasibility Jump"): True, ("S", "ohne RINS und RENS"): False, ("S", "ohne Root-Reduced-Cost"): False,
                          ("G", "ohne Feasibility Jump"): True, ("G", "ohne RINS und RENS"): False, ("G", "ohne Root-Reduced-Cost"): False}
    in_readme("Wesentlich nach dem im Kopf von `tools/loh_make_tables.py` festgehaltenen Kriterium ist nur Feasibility Jump")


# ---------------------------------------------------------------- Finden und Beweisen (Experiment 5)

def test_beweis_zahlen(d):
    bg = EV.beweis_gesamt(d)
    assert bg["n"] == 15
    for name, titel in (("gier", "Gier-Start"), ("opt", "Optimum als Start")):
        b = bg[name]
        in_readme(f"{titel}: im Median das {z(b['median'])}-fache ({z(b['min'])} bis {z(b['max'])}); im Rahmen {b['rahmen']}, länger {b['laenger']}, kürzer {b['kuerzer']}")
        assert b["rahmen"] + b["laenger"] + b["kuerzer"] == 15
    anteil = sorted(bg["t_opt_anteil"])
    in_readme(f"im Median nach {z(100 * statistics.median(anteil), 0)} % der Beweiszeit (Spanne {z(100 * anteil[0], 0)} bis {z(100 * anteil[-1], 0)} %)")
    streu = [EV.streuung_ohne_start(d, s) for s in C.BEWEIS_SEEDS]
    in_readme(f"Beweiszeit derselben Instanz bis zum {z(max(streu))}-Fachen")
    in_readme("Streuung der Beweiszeit ohne Start je Instanz (größte durch kleinste von 3 Wiederholungen): " + "; ".join(z(s) for s in streu))
    assert all(r[n]["bewiesen"] for r in EV.beweis_zeilen(d) for n in ("ohne", "gier", "opt")), "keine zensierten Läufe"
    in_readme("alle 15 Läufe aller drei Fassungen bewiesen")


def test_beweis_dieselbe_zahl_je_nach_streuung_anders_gelesen():
    kind1, _ = EV.verdict_find_prove(1.0, 10.0, 12.5, 25.0, 1.10)
    kind2, _ = EV.verdict_find_prove(1.0, 10.0, 12.5, 25.0, 1.47)
    assert (kind1, kind2) == ("warning", "info")
    in_readme("w = 1,25 wäre bei der Streuung 1,10 „länger“ und bei 1,47 „im Rahmen“")


# ---------------------------------------------------------------- Abstimmung

def test_abstimmung(d):
    ab = d["abstimmung"]
    assert ab["seeds"] == [31, 32] and set(ab["seeds"]).isdisjoint(C.MESS_SEEDS) and set(ab["seeds"]).isdisjoint(C.HEUR_SEEDS) and set(ab["seeds"]).isdisjoint(C.BEWEIS_SEEDS)
    assert ab["abstimmung"] == dict(frac=0.7, teil_limit=0.1, schritt=0.05, effort=0.05)
    in_readme("Zerstörungsanteil " + ", ".join(f"{z(float(f), 1)}: {z(v)} %" for f, v in ab["ig"]["luecke"].items()))
    in_readme("Heuristik-Aufwand " + ", ".join(f"{z(float(e), 2)}: {z(v, 4)}" for e, v in ab["effort"]["pi"].items()))
    for zelle, v in ab["e2"].items():
        tl, st = zelle.split("|")
        in_readme(f"| {z(float(tl), 1)} | {z(float(st), 2)} | {z(v['luecke'])} |")
    assert ab["e2"]["0.1|0.05"]["luecke"] == ab["e2"]["0.3|0.05"]["luecke"] == 0.0, "Gleichstand der beiden besten Zellen"
    pis = list(ab["effort"]["pi"].values())
    assert max(pis) / min(pis) < 1.05, "Unterschiede im Heuristik-Aufwand bis 5 % sind Rauschen, der Standard bleibt"


# ---------------------------------------------------------------- Presets und App-Texte

def test_presets_zeigen_was_ihr_name_sagt(d):
    erstes, g_, m_, s_ = C.PRESETS
    # L: die IG ist in allen Läufen früher bei 5 %, der Löser beweist in allen 9 Läufen, am Ende fast immer gleich
    assert max(EV.zeiten5(d, "L", "C")) < min(EV.zeiten5(d, "L", "A")) and sum(bool(r["arme"]["A"]["bewiesen"]) for r in EV.laeufe(d, "L")) == 9
    assert EV.zaehlung(d, "L", "C", "A")[1] >= 8
    # G: im Median früher bei der IG, am Ende liegt der Löser in allen 9 Läufen vor der IG
    assert M.median_spanne(EV.zeiten5(d, "G", "C"))[1] < M.median_spanne(EV.zeiten5(d, "G", "A"))[1] and EV.zaehlung(d, "G", "C", "A")[2] == 9
    # M: D hat meist das größere Primalintegral
    assert sum(a["pi"] >= b["pi"] - 1e-12 for a, b in zip(kz_klasse(d, "M", "D"), kz_klasse(d, "M", "A"))) >= 7
    # S: nicht bewiesen in allen 9 Läufen; E2 endet häufiger besser als schlechter
    assert sum(bool(r["arme"]["A"]["bewiesen"]) for r in EV.laeufe(d, "S")) == 0
    b, g, s, n = EV.zaehlung(d, "S", "E2", "A")
    assert b > s
    assert C.PRESETS[erstes]["klasse"] == "L" and C.PRESETS[g_]["klasse"] == "G" and C.PRESETS[m_]["klasse"] == "M" and C.PRESETS[s_]["klasse"] == "S"


def test_mindestens_ein_preset_ohne_effekt_im_endwert(d):
    """Der Standardfall L: IG und Löser enden in 8 von 9 Läufen gleich: der Endwert allein unterscheidet nichts (der Unterschied liegt in der Zeit)."""
    assert EV.zaehlung(d, "L", "C", "A")[1] == 8


def test_zahlen_der_app_texte_stimmen_mit_den_konstanten():
    assert C.LIVE_BUDGET_MAX == 4 and C.LIVE_HEUR_T == 3.0 and C.LIVE_BEWEIS_LIMIT == 8.0
    in_readme("höchstens 4 s", "3 s", "8 s")


def test_readme_hat_die_pflichtabschnitte_und_die_adresse():
    for abschnitt in ("## Befunde (gemessen, keine Behauptungen)", "## Befunde und Korrekturen", "## Ehrliche Grenzen", "## Verifikation", "## Bewusst nicht umgesetzt"):
        assert abschnitt in README
    in_readme("github.com/sebastianhanisch-net/loeser-oder-heuristik-demo", "sebastianhanisch-loeser-oder-heuristik-demo.streamlit.app")
    assert "sebastian-hanisch/loeser-oder-heuristik-demo" not in README
    assert not re.search(r"\bträgt\b|\btragen\b|Schwanz|Saatwert", README)


# ---------------------------------------------------------------- Zahlen der Prüfungs-Korrekturen (Texte nach unabhängiger Aussagenprüfung)

def test_hilfe_von_w_und_e2_beim_vergleich_e2_gegen_w(d):
    gier_max = max(r["arme"]["W"]["gier_sec"] for r in d["kurven"])
    in_readme(f"nach höchstens {z(gier_max, 3)} s", "E2 mit der IG-Lösung nach 2 s")
    assert 0.2 * C.T_FROZEN == 2.0


def test_hybrid_beweist_nicht_wo_er_besser_endet_als_a(d):
    besser = [r for r in d["kurven"] if EV.endwert(r["arme"]["D"], 10.0) < EV.endwert(r["arme"]["A"], 10.0) - 1e-9]
    assert len(besser) == 7 and not any(r["arme"]["D"].get("bewiesen") for r in besser)
    in_readme("in den 7 Läufen, in denen D besser als A endet, ist D nicht bewiesen")


def test_loeser_frueher_je_lauf_auf_m_und_s(d):
    for kl, erwartet in (("M", 7), ("S", 9)):
        a, c = EV.zeiten5(d, kl, "A"), EV.zeiten5(d, kl, "C")
        assert sum(x < y for x, y in zip(a, c)) == erwartet
    in_readme("in 7 von 9 Läufen) und S (0,10 gegen 0,95 s im Median; in 9 von 9 Läufen)")


def test_erste_meldung_nach_0_006_bis_0_086_s(d):
    t = [r["arme"]["A"]["trace"][0][0] for r in d["kurven"]]
    in_readme(f"nach {z(min(t), 3)} bis {z(max(t), 3)} s")
    in_readme("im Median nach 0,03 s (M) bis 0,55 s (G)")
    med = {kl: M.median_spanne(EV.zeiten5(d, kl, "A"))[1] for kl in C.KLASSEN}
    assert round(med["M"], 2) == 0.03 and round(med["G"], 2) == 0.55 and min(med.values()) == med["M"] and max(med.values()) == med["G"]


def test_primalintegral_w_gegen_a_je_lauf(d):
    je_lauf = {}
    for kl in C.KLASSEN:
        v = [EV.kennzahlen(r["arme"]["A"], EV.bezug_von(d, kl, r["seed"]), 10.0)["pi"] / EV.kennzahlen(r["arme"]["W"], EV.bezug_von(d, kl, r["seed"]), 10.0)["pi"] for r in EV.laeufe(d, kl)]
        je_lauf[kl] = v
    assert (round(min(je_lauf["M"]), 1), round(max(je_lauf["M"]), 1)) == (0.9, 18.5) and sum(x < 1 for x in je_lauf["M"]) == 2
    assert all(x > 1 for kl in ("L", "S", "G") for x in je_lauf[kl])
    in_readme("auf M von 0,9 bis 18,5, dort ist W in 2 von 9 Läufen schlechter als A")


def test_rangumkehr_mit_referenzbezug_betrag_artefakt(d):
    unter, mit_unter, gesamt = 0, 0, 0
    for r in d["kurven"]:
        bz = EV.bezug_von(d, r["klasse"], r["seed"], C.BEZUG_REF)
        kz = {a: EV.kennzahlen(r["arme"][a], bz, 10.0) for a in C.ARMS}
        u = {a for a in C.ARMS if kz[a]["end"] is not None and kz[a]["end"] < bz - 1e-9}
        unter += len(u)
        gesamt += len(C.ARMS)
        assert not u or f"{r['klasse']}{r['seed']}" in ("S42", "S43", "G43")
        for i, a in enumerate(C.ARMS):
            for b in C.ARMS[i + 1:]:
                if abs(kz[a]["end"] - kz[b]["end"]) < 1e-9:
                    continue
                if (kz[a]["end"] < kz[b]["end"]) != (kz[a]["pi"] < kz[b]["pi"]) and (a in u or b in u):
                    mit_unter += 1
    assert (unter, gesamt, mit_unter) == (6, 180, 13)
    in_readme("13 dieser 34 betreffen einen Arm, der den Referenzwert unterbietet (6 von 180 Arm-Läufen auf S42, S43 und G43)")


def test_wiederholmessung_last_verschiebung_und_beweise_auf_m(d):
    sek = [r["arme"]["A"]["sec"] / EV.lauf(d, "L", r["seed"], r["rep"])["arme"]["A"]["sec"] for r in EV.laeufe(d, "L", "a_wdh")]
    assert all(x > 1 for x in sek) and (round(min(sek), 2), round(max(sek), 2)) == (1.27, 1.34)
    in_readme("(Beweiszeit das 1,27- bis 1,34-Fache)")
    je_lauf_g = [b / a for a, b in zip(EV.zeiten5(d, "G", "A"), EV.zeiten5(d, "G", "A", "a_wdh"))]
    assert round(max(je_lauf_g), 2) == 1.43
    in_readme("je Lauf bis zum 1,43-Fachen")
    gleich = {kl: sum(EV.lauf(d, kl, r["seed"], r["rep"])["arme"]["A"]["nodes"] == r["arme"]["A"]["nodes"] for r in EV.laeufe(d, kl, "a_wdh")) for kl in C.KLASSEN}
    assert (gleich["M"], gleich["S"], gleich["G"]) == (1, 3, 2)
    in_readme("auf M gleich in 1 von 9 Läufen, S 3, G 2")
    assert (EV.bewiesen_zahl(d, "M"), EV.bewiesen_zahl(d, "M", "A", "a_wdh")) == (6, 1)
    sekunden = sorted(r["arme"]["A"]["sec"] for r in EV.laeufe(d, "M") if r["arme"]["A"]["bewiesen"])
    assert (round(sekunden[0], 1), round(sekunden[-1], 1)) == (6.1, 9.9)
    in_readme("Beweiszeit von A 6,1 bis 9,9 s", "beweist nur 1 von 9", "6 gegen 1 bei gleicher Einstellung")
    assert [EV.bewiesen_zahl(d, "M", a) for a in ("A", "W", "D")] == [6, 5, 2]
    in_readme("(6, 5 und 2 von 9)")


def test_finden_beim_gier_start_je_lauf(d):
    f = EV.finden_gier(d)
    assert (f["n"], f["kuerzer"], f["laenger"], f["z5_kuerzer"]) == (15, 13, 2, 15)
    in_readme(f"mit dem Gier-Start im Median das {z(f['median'])}-Fache, in {f['kuerzer']} von {f['n']} Läufen kürzer, in {f['laenger']} länger",
              f"in {f['z5_kuerzer']} von {f['n']} Läufen kürzer")


def test_heuristik_schalter_zahlen_der_einschraenkung(d):
    s, g = EV.heuristik_zeilen(d, "S"), EV.heuristik_zeilen(d, "G")
    assert round(s["ohne Root-Reduced-Cost"]["luecke_mittel"] / s["Standard"]["luecke_mittel"], 1) == 1.5
    assert (round(g["ohne RINS und RENS"]["luecke_mittel"], 2), round(g["Standard"]["luecke_mittel"], 2)) == (0.10, 0.05)
    assert (round(g["ohne RINS und RENS"]["luecke_max"], 2), round(g["Standard"]["luecke_max"], 2)) == (0.69, 0.28)
    in_readme("das 1,5-Fache des Standards", "bei 0,10 gegen 0,05 %", "bei 0,69 gegen 0,28 %")
    assert EV.FAKTOR_RAUSCHEN == 1.5 and EV.LUECKE_RAUSCHEN == 0.5
    faktoren = [h[k]["median"] / h["Standard"]["median"] for h in (s, g) for k in ("ohne RINS und RENS", "ohne Root-Reduced-Cost")]
    in_readme(f"Median der Zeit bis 5 % das {z(min(faktoren))}- bis {z(max(faktoren))}-Fache des Standards")


def test_readme_nennt_die_drei_anderen_demos_ohne_link_und_ohne_ankuendigung():
    assert not re.search(r"\b(geplant|folgt|kommt noch|demnächst)\b", README)
    for name in ("fixieren-neu-loesen-demo", "routenpool-auswahl-demo", "spaltenkern-demo"):
        assert f"github.com/sebastian-hanisch/{name}" not in README and f"streamlit.app/{name}" not in README
