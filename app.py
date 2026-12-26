"""Löser oder Heuristik? Anytime-Kurve und Primalintegral - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Dieselbe Überdeckungsaufgabe (erfundene Daten), fünf Verfahren, ein Zeitbudget: Löser allein (ohne und mit Warmstart), einfache Metaheuristik (Iterated Greedy),
Hybrid und eine RINS-artige Matheuristik. Gemessen werden die Kurve „beste Lösung über die Zeit“, das Primalintegral und die Kreuzung. Die Kurven sind eingefroren
(`loh_kurven.json`, Erzeuger `tools/loh_make_tables.py`); live rechnet nur, wer einen Knopf drückt.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import math

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import loh_constants as C
import loh_evaluation as EV
import loh_live as LV
import loh_measures as M
from loh_layout import dunkles_design, kopf_css
from loh_presets import (
    SETTING_SPECS,
    init_session_state_defaults,
    load_permalink_settings,
    sidebar_presets,
    sync_query_params,
)
from loh_visualization import build_crossings, build_curves, build_heur, build_prove, build_rank

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Löser oder Heuristik? Anytime-Kurve und Primalintegral – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _live_kurven(klasse, seed, budget, arme, abstimmung_items):
    return LV.live_kurven(klasse, seed, budget, arme, dict(abstimmung_items))


@st.cache_data(show_spinner=False)
def _live_heur(seed, konf, effort):
    return LV.live_heuristiken(seed, konf, effort)


@st.cache_data(show_spinner=False)
def _live_beweis(seed, start):
    return LV.live_beweis(seed, start)


def tabelle(zeilen):
    """Tabelle ohne Index; alle Zellen sind schon Text (Dezimalkomma wie im Fließtext)."""
    st.dataframe(zeilen, hide_index=True, width="stretch")


def zeit_text(z):
    return "nie" if z is None else EV.zahl(z)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in loh_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⏱️ Löser oder Heuristik? Anytime-Kurve und Primalintegral")
st.markdown(
    """
Dieselbe **Überdeckungsaufgabe** (Set Covering, **erfundene Daten**: Zeilen sind zu bedienende Ziele, Spalten Touren mit Kosten; gesucht ist die billigste Auswahl von Touren, sodass jedes Ziel
in mindestens einer liegt; Anwendungsbeispiel: Ein Lieferdienst wählt aus vorgeschlagenen Touren die billigsten, die alle Kunden bedienen) wird von fünf Verfahren bearbeitet, jedes mit demselben Zeitbudget: einem **Löser** (HiGHS über `highspy`) ohne und mit Warmstart, einer einfachen
**Metaheuristik** (Iterated Greedy), einem **Hybrid** aus beiden und einer **Matheuristik** (RINS-artig). Gemessen wird nicht nur der Endwert, sondern die **Kurve der besten Lösung über die Zeit**
(Anytime-Kurve), ihr **Primalintegral** und die **Kreuzung**, ab der der Löser nicht mehr schlechter ist. Das ist ein **Befund für diese vier Klassen, diese Fassung des Lösers, eine einfache
Metaheuristik und einen belasteten Rechner, keine Regel**; die Demo berät nicht, sie zeigt eine Messung.

Weiter unten: fünf Experimente (🔬), **🚧 Wo die Annahmen enden**, **⚠️ Annahmen, Grenzen und bekannte Probleme** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/frueh-gut-spaet-bewiesen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Dieselbe Aufgabe, mehrere Verfahren, dasselbe Zeitbudget: ein Löser, der die beste Lösung finden und beweisen kann, eine einfache Heuristik, die früh etwas Brauchbares nennt, und Verbindungen aus beiden. Die Demo misst nicht nur den Endwert, sondern die Kurve der besten Lösung über die Zeit und fasst sie im Primalintegral zusammen: Je kleiner, desto früher gut. Sie zeigt, wo die Heuristik früher nah am besten bekannten Wert ist, wo der Löser allein es ist und wo seine Beweise erst spät kommen. Beweisen kann nur der Löser. Alle Daten sind erfunden; es ist eine Messung, keine Empfehlung.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/frueh-gut-spaet-bewiesen-erklaert.html)
        """
    )
# erklaerseite:einfach:end

gier_max = max(r["arme"]["W"]["gier_sec"] for r in EV.lade_daten()["kurven"])
with st.expander("So funktioniert der Vergleich", expanded=True):
    st.markdown(
        f"""
**Die Aufgabe.** min c·x, A·x ≥ 1, x binär: Jede Zeile (Ziel) muss von mindestens einer gewählten Spalte (Tour) gedeckt sein. Vier Klassen mit je 3 erfundenen Instanzen:
L (300 × 3 000), M (200 × 1 000), S (400 × 2 000), G (1 000 × 5 000). Jede Instanz läuft in 3 **Wiederholungen** (andere Reihenfolge von Zeilen und Spalten nur für den Löser, anderer
Zufalls-Seed für die Heuristiken); das sind **keine neuen Stichprobenpunkte**: je Klasse zählen 3 Instanzen, 9 Läufe.

**Die fünf Arme** (T = 10 s, ein Rechenfaden, die Zeit jeder Hilfe ist aus dem Budget bezahlt):

| Arm | Was er tut |
|---|---|
| **A Löser allein** | HiGHS mit Standardeinstellung, **ohne** Warmstart. Der Löser bringt eigene Heuristiken mit (u. a. Feasibility Jump, RINS und RENS); ein Rückruf meldet jede verbessernde Lösung, so liefert **ein** Lauf die ganze Kurve. |
| **W Löser allein mit Warmstart** | Wie A, aber mit der Gier-Lösung als Startlösung (`setSolution`); deren Zeit (in den eingefrorenen Läufen höchstens {EV.zahl(gier_max, 3)} s) zählt zum Budget. |
| **C Iterated Greedy (IG)** | Gierige Lösung, dann wiederholt 70 % der gewählten Spalten zufällig entfernen, gierig ergänzen und Überflüssiges streichen; annehmen, wenn nicht schlechter. Eine einfache Metaheuristik, nicht auf Literaturniveau. |
| **D Hybrid** | IG für 20 % des Budgets, dann der Löser mit dieser Lösung als Warmstart (die IG-Zeit zählt zum Budget). |
| **E2 Matheuristik** | IG für 20 % des Budgets, dann LP-Relaxation und viele kleine Teil-MIPs im Stil von **RINS** (Relaxation Induced Neighborhood Search): Spalten, bei denen Inkumbent und LP-Lösung übereinstimmen, sind fest, der Rest ist frei; jedes Teil-MIP startet mit dem Inkumbenten (Warmstart). Nach einem Misserfolg gibt ein wachsender Anteil der festen Spalten frei. Ein **Teil-MIP** ist die Aufgabe mit festen Spalten, gelöst vom Löser. |

**Die Maße.** **Lücke** = (Wert − Bezug) / Bezug. Der **Bezug** ist der beste Wert, den irgendein Lauf auf dieser Instanz erreicht hat (bei bewiesenen Instanzen das Optimum,
sonst die beste bekannte Obergrenze). Das **Primalintegral** (angelehnt an Berthold) ist das Mittel der Primal-Gap-Funktion γ(t) über [0, T] (γ = 1 ohne Lösung, sonst |Bezug − Wert| / max(|Bezug|, |Wert|));
es hängt von Bezugswert und Fenster T ab. Die **Kreuzung** des Lösers gegen einen Gegner ist das kleinste Gitter-t (0,1 s bis T), ab dem der Löser an jedem Gitterpunkt nicht schlechter ist; vor 0,1 s und zwischen den Gitterpunkten wird nicht geprüft.

**Wichtig beim Lesen.** „Löser allein“ steht immer in zwei Zeilen (ohne und mit Warmstart) und ist selbst nicht nackt: er enthält Heuristiken. **C, D bei nicht bewiesenem Lauf und E2 beweisen
nichts** (C ist eine einfache Metaheuristik, E2 die Matheuristik): Die Lücke zum Bezug ist keine Optimalitätslücke, und ein besserer Wert von D oder E2 ist eine bessere Obergrenze als die des Lösers allein, kein Beweis. „Bewiesen“ heißt hier: Löser meldet „optimal“ bei `mip_rel_gap` = 0 und `scipy.optimize.milp` findet denselben Wert.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Lauf (Experiment 1)")
    st.radio("Klasse", C.KLASSEN, key="w_klasse", horizontal=True, help="; ".join(C.KLASSE_TEXT.values()))
    st.slider("Instanz", 1, len(C.MESS_SEEDS), key="w_instanz", help="Instanz 1 bis 3 der Klasse (Zufalls-Seeds 41, 42, 43).")
    st.slider("Wiederholung", 1, 3, key="w_wdh", help="1 = Ausgangsreihenfolge; 2 und 3 = andere Reihenfolge der Zeilen und Spalten nur für den Löser, anderer Zufalls-Seed für die Heuristiken (dieselbe Instanz).")
    st.slider("Budget in s", C.BUDGET_MIN, C.BUDGET_MAX, key="w_budget",
              help="Zeigt den Ausschnitt [0, Budget] des eingefrorenen 10-s-Laufs; der Live-Lauf rechnet mit diesem Budget (höchstens 4 s).")
    st.markdown("**Weitere Arme** (der Löser allein A ist immer dabei)")
    st.checkbox(C.ARM_NAME["W"], key="w_arm_w")
    st.checkbox(C.ARM_NAME["C"], key="w_arm_c")
    st.checkbox(C.ARM_NAME["D"], key="w_arm_d")
    st.checkbox(C.ARM_NAME["E2"], key="w_arm_e2")
    st.radio("Zeitachse", C.ZEITACHSEN, key="w_zeitachse", horizontal=True)
    st.header("⚔️ Gegner (Experimente 1 bis 3)")
    st.selectbox("Gegner des Lösers allein", C.GEGNER, key="w_gegner", format_func=lambda a: C.ARM_NAME[a])
    st.header("📏 Experiment 3")
    st.select_slider("Fenster T in s", C.FENSTER, key="w_fenster", help="Aus dem eingefrorenen 10-s-Lauf geschnitten: Endwert bei T und Primalintegral über [0, T].")
    st.radio("Bezug", C.BEZUGSARTEN, key="w_bezug")
    st.header("🧰 Experiment 4")
    st.radio("Klasse (eingefroren)", C.HEUR_KLASSEN, key="w_h_klasse", horizontal=True)
    st.selectbox("Einstellung des Lösers", C.KONFIGS, key="w_h_konf")
    st.select_slider("Heuristik-Aufwand (nur live)", C.EFFORTS, key="w_h_effort", help="`mip_heuristic_effort`; 0,05 ist der Standard von HiGHS.")
    st.header("🔎 Experiment 5")
    st.selectbox("Instanz (Klasse L)", C.BEWEIS_SEEDS, key="w_b_instanz", help="L51 bis L55 (Zufalls-Seeds); der Live-Lauf rechnet immer L55.")
    st.radio("Start", C.STARTS, key="w_b_start")

sync_query_params({key: st.session_state[key] for key in SETTING_SPECS})

d = EV.lade_daten()
S = {k[2:]: st.session_state[k] for k in SETTING_SPECS}      # aktuelle Einstellungen ohne das Präfix w_
klasse = S["klasse"]
seed = EV.mess_seed(S["instanz"])
rep = S["wdh"] - 1
budget = float(S["budget"])
gegner = S["gegner"]
rec = EV.lauf(d, klasse, seed, rep)
bezug = EV.bezug_von(d, klasse, seed)
ref = d["instanzen"][f"{klasse}{seed}"]
arme = ["A"] + [a for a, k in (("W", "arm_w"), ("C", "arm_c"), ("D", "arm_d"), ("E2", "arm_e2")) if S[k] or a == gegner]
st.caption(f"Klasse {C.KLASSE_TEXT[klasse]}; Instanz {S['instanz']} (Zufalls-Seed {seed}), Wiederholung {S['wdh']}. Bezug dieser Instanz: {EV.g(bezug)} "
           + ("(Optimum: vom Löser bewiesen und von `scipy.optimize.milp` bestätigt)." if ref["ref"]["bewiesen"] and ref["scipy"] and ref["scipy"]["obj"] == ref["ref"]["obj"]
              else "(beste bekannte Obergrenze: in dieser Instanz hat kein Referenzlauf bewiesen)."))

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
kz = {a: EV.kennzahlen(rec["arme"][a], bezug, budget) for a in C.ARMS}
m1, m2, m3, m4 = st.columns(4)
m1.metric("Löser allein: Lücke am Ende", "keine Lösung" if kz["A"]["luecke"] is None else f"{EV.zahl(kz['A']['luecke'])} %", delta="Referenz", delta_color="off")
m2.metric("Löser allein: Primalintegral", EV.zahl(kz["A"]["pi"], 4), delta="Mittel von γ über das Budget", delta_color="off")
m3.metric("Löser allein: Zeit bis höchstens 5 %", f"{zeit_text(kz['A']['zeit5'])} s" if kz["A"]["zeit5"] is not None else "nie bis zum Budget", delta="über dem Bezug", delta_color="off")
x_arm = gegner
dl = None if kz[x_arm]["luecke"] is None or kz["A"]["luecke"] is None else kz[x_arm]["luecke"] - kz["A"]["luecke"]
m4.metric(f"{C.ARM_KURZ[x_arm]}: Lücke am Ende", "keine Lösung" if kz[x_arm]["luecke"] is None else f"{EV.zahl(kz[x_arm]['luecke'])} %",
          delta=None if dl is None else ("gleich wie der Löser" if abs(dl) < 0.005 else f"{'+' if dl > 0 else '-'}{EV.zahl(abs(dl))} Punkte gegen den Löser"),
          delta_color="off" if dl is None or abs(dl) < 0.005 else "inverse")
st.plotly_chart(build_curves({a: EV.spur(rec["arme"][a]) for a in arme}, bezug, budget, S["zeitachse"]), width="stretch", key="main_chart")
st.caption("Lücke zum Bezug über die Zeit (eingefrorener 10-s-Lauf, Ausschnitt bis zum Budget); oberhalb von 30 % liegt der Kurvenverlauf außerhalb des Bildes. "
           "Die Lücke ist keine Optimalitätslücke: Wo der Löser nicht beweist, ist der Bezug eine beste bekannte Obergrenze.")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wann ist der Löser allein genug, und wann hilft eine Heuristik?")
z5a = M.median_spanne(EV.zeiten5(d, klasse, "A"))
z5c = M.median_spanne(EV.zeiten5(d, klasse, "C"))
n_bew = EV.bewiesen_zahl(d, klasse)
n_bew_wdh = EV.bewiesen_zahl(d, klasse, "A", "a_wdh")
kind, text = EV.verdict_class(klasse, z5a, z5c, EV.zaehlung(d, klasse, "C", "A"), n_bew, len(EV.laeufe(d, klasse)), n_bew_wdh)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Eine Kurve, ein Lauf")
st.markdown(
    f"Jeder Arm hat **einen** Lauf mit Rückruf; die Kurve oben ist die Treppe der besten Lösung. Kennzahlen **dieses Laufs** bis {EV.g(budget)} s und, daneben, die Kennzahlen **der Klasse** "
    f"({len(EV.laeufe(d, klasse))} eingefrorene Läufe, 10 s):"
)
zeilen = []
for a in arme:
    zk = [EV.kennzahlen(r["arme"][a], EV.bezug_von(d, klasse, r["seed"]), C.T_FROZEN) for r in EV.laeufe(d, klasse)]
    zz = M.median_spanne([k["zeit5"] for k in zk])
    zeilen.append({
        "Arm": C.ARM_NAME[a],
        "Endwert": "–" if kz[a]["end"] is None else EV.g(kz[a]["end"]),
        "Lücke %": "–" if kz[a]["luecke"] is None else EV.zahl(kz[a]["luecke"]),
        "Primalintegral": EV.zahl(kz[a]["pi"], 4),
        "bis ≤ 5 % (s)": zeit_text(kz[a]["zeit5"]),
        "Klasse: Lücke % (Mittel)": EV.zahl(float(np.mean([k["luecke"] for k in zk]))),
        "Klasse: Primalintegral (Mittel)": EV.zahl(float(np.mean([k["pi"] for k in zk])), 4),
        "Klasse: bis ≤ 5 % (Median, Spanne, s)": "nie" if zz[1] is None else f"{EV.zahl(zz[1])} ({EV.zahl(zz[0])} bis {EV.zahl(zz[2])}" + (f"; {zz[3]} Läufe nie)" if zz[3] else ")"),
        "Klasse: bewiesen": f"{sum(bool(k['bewiesen']) for k in zk)} von {len(zk)}" if a in ("A", "W", "D") else "–",
    })
tabelle(zeilen)
st.caption("Die Lücke ist die zum Bezug, keine Optimalitätslücke: Nur wo die Tabelle „bewiesen“ zählt, hat der Löser (`mip_rel_gap` = 0) das Optimum bewiesen; C und E2 beweisen nichts. "
           "Wo Beweise am Rand von 10 s liegen (Klasse M), schwankt die Zahl bewiesener Läufe (die Ursache, möglicherweise die Last, wurde nicht gemessen): Die Wiederholmessung des Lösers allein (A) beweist in dieser Klasse "
           f"{EV.bewiesen_zahl(d, 'M', 'A', 'a_wdh')} von {len(EV.laeufe(d, 'M', 'a_wdh'))} Läufen statt {EV.bewiesen_zahl(d, 'M')}; die Zahlen von A, W und D auf M "
           f"({EV.bewiesen_zahl(d, 'M')}, {EV.bewiesen_zahl(d, 'M', 'W')} und {EV.bewiesen_zahl(d, 'M', 'D')} von 9) liegen innerhalb dieser Schwankung und belegen keine Wirkung der bezahlten Hilfe.")
zaehl = {a: rec["arme"][a] for a in arme}
einheiten = []
for a in arme:
    r = zaehl[a]
    if a in ("A", "W", "D"):
        einheiten.append({"Arm": a, "Zähleinheit (dieser Lauf)": f"{r.get('nodes', 0)} Knoten, {r.get('simplex', 0)} Simplexiterationen" + (f", {r['ig_iters']} IG-Iterationen" if a == "D" else "")})
    elif a == "C":
        einheiten.append({"Arm": a, "Zähleinheit (dieser Lauf)": f"{r.get('iters', 0)} IG-Iterationen"})
    else:
        einheiten.append({"Arm": a, "Zähleinheit (dieser Lauf)": f"{r.get('teil_mips', 0)} Teil-MIPs (davon verbessernd {r.get('verbessert', 0)}), LP-Zeit {EV.zahl(r.get('lp_sec', 0), 2)} s, {r.get('ig_iters', 0)} IG-Iterationen"})
tabelle(einheiten)
x = gegner
b_, g_, s_, n_ = EV.zaehlung(d, klasse, x, "A")
kind, text = EV.verdict_end(C.ARM_NAME[x], kz[x]["end"], kz["A"]["end"], b_, g_, s_, n_, budget, a_zeit5=kz["A"]["zeit5"])
getattr(st, kind)(text)

if klasse in C.LIVE_KLASSEN and budget <= C.LIVE_BUDGET_MAX:
    live_arme = tuple(arme)
    if st.button(f"🔴 Live rechnen: {len(live_arme)} Arme à {EV.g(budget)} s", key="live_kurven", help="Ein Einzellauf auf dem Rechner dieser Sitzung (Wanduhr), nicht Teil der Zählung."):
        st.session_state["live_kurven_stand"] = (klasse, seed, int(budget), live_arme)
    stand = st.session_state.get("live_kurven_stand")
    if stand == (klasse, seed, int(budget), live_arme):
        with st.spinner(f"Rechnet: {len(live_arme)} Arme à {EV.g(budget)} s, zusammen rund {EV.g(len(live_arme) * budget)} s …"):
            live = _live_kurven(klasse, seed, int(budget), live_arme, tuple(sorted(d["abstimmung"]["abstimmung"].items())))
        if not all(r["zulaessig"] for r in live.values()):
            st.error("Mindestens eine Live-Lösung überdeckt nicht alle Zeilen; das Ergebnis wird nicht gezeigt.")
        else:
            st.plotly_chart(build_curves({a: [tuple(e) for e in r["trace"]] for a, r in live.items()}, bezug, budget, S["zeitachse"]), width="stretch", key="live_chart")
            st.caption("Live-Lauf, Ausgangsreihenfolge, ein Lauf je Arm: Zeiten schwanken mit der Last. Endwerte: "
                       + "; ".join(f"{a} {EV.g(r['obj'])}" for a, r in live.items()) + ".")
else:
    st.caption(f"Live rechnet nur auf L oder M mit höchstens {C.LIVE_BUDGET_MAX} s Budget (Grenze der Cloud); S, G und alle 10-s-Kurven sind eingefroren.")

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wo kreuzen sich die Kurven?")
st.markdown(f"Ab welcher Zeit ist der **Löser allein (A)** gegen **{C.ARM_NAME[gegner]}** an jedem Gitterpunkt nicht schlechter? Alle {len(EV.laeufe(d, klasse))} eingefrorenen Läufe der Klasse {klasse} (Gitter 0,1 s bis 10 s; zwischen den Gitterpunkten und vor 0,1 s wird nicht geprüft):")
kr = EV.kreuzungen(d, klasse, gegner)
st.plotly_chart(build_crossings(kr, C.T_FROZEN, C.ARM_KURZ[gegner]), width="stretch", key="cross_chart")
tabelle([{"Instanz": i + 1, "Wiederholung": w + 1, "Kreuzung (s)": zeit_text(kr[3 * i + w])} for i in range(3) for w in range(3)])
kind, text = EV.verdict_crossing(kr, C.T_FROZEN, C.ARM_KURZ[gegner], n_bew, n_bew_wdh)
getattr(st, kind)(text)
st.caption("Nicht vergleichbar mit anderen Kreuzungsmessungen: hier eine einfache IG als Gegner, Gitter 0,1 s, `highspy` mit Rückruf (anderer Gegner, anderes Raster und anderer Löser als in früheren Messungen).")

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Endwert oder Primalintegral?")
T3 = float(S["fenster"])
art = S["bezug"]
bz3 = EV.bezug_von(d, klasse, seed, art)
st.markdown(f"Fenster T = {EV.g(T3)} s (aus dem eingefrorenen 10-s-Lauf), Bezug: **{art}** ({EV.g(bz3)} für diese Instanz). Die Rangfolge der fünf Arme in diesem Lauf nach Endwert und nach Primalintegral, darunter alle Läufe der Klasse:")
k3 = {a: EV.kennzahlen(rec["arme"][a], bz3, T3) for a in C.ARMS}
rang_end = {a: 1 + sum(1 for b in C.ARMS if k3[a]["end"] is not None and (k3[b]["end"] if k3[b]["end"] is not None else 1e18) < k3[a]["end"] - 1e-9) for a in C.ARMS}
rang_pi = {a: 1 + sum(1 for b in C.ARMS if k3[b]["pi"] < k3[a]["pi"] - 1e-12) for a in C.ARMS}
tabelle([{"Arm": C.ARM_NAME[a], "Endwert (bei T)": "keine Lösung" if k3[a]["end"] is None else EV.g(k3[a]["end"]), "Rang nach Endwert": rang_end[a] if k3[a]["end"] is not None else "–",
          "Primalintegral": EV.zahl(k3[a]["pi"], 4), "Rang nach Primalintegral": rang_pi[a]} for a in C.ARMS])
st.caption("Arme mit gleichem Wert haben denselben Rang; Rang 1 ist der beste.")
punkte = [(a, EV.kennzahlen(r["arme"][a], EV.bezug_von(d, klasse, r["seed"], art), T3)) for r in EV.laeufe(d, klasse) for a in C.ARMS]
st.plotly_chart(build_rank([(a, k["pi"], k["luecke"]) for a, k in punkte if k["luecke"] is not None]), width="stretch", key="rank_chart")
u_k, p_k = EV.rangumkehr(d, klasse, T3, art)
u_a, p_a = EV.rangumkehr(d, None, T3, art)
st.markdown(f"**Umkehrungen** (Armpaare mit verschiedenem Endwert, bei denen Endwert und Primalintegral entgegengesetzt ordnen): Klasse {klasse}: **{u_k} von {p_k}** Paaren; alle vier Klassen: {u_a} von {p_a}.")
st.caption("Die Paare sind nicht unabhängig (C, D und E2 teilen die IG-Phase; die 3 Wiederholungen einer Instanz zählen einzeln). Die Fenster 2 s und 5 s sind Ausschnitte des eingefrorenen 10-s-Laufs, "
           "keine Läufe mit diesem Budget: D und E2 haben dort ihre IG-Phase von 2 s. Mit dem Referenzlauf als Bezug zählt γ wegen des Betrags auch einen Wert unter dem Referenzwert als Lücke "
           "(betrifft S42, S43 und G43); ein Teil der Umkehrungen ist dann ein Artefakt der Definition.")
kind, text = EV.verdict_rank(k3["A"]["end"], k3[gegner]["end"], k3["A"]["pi"], k3[gegner]["pi"], "A", gegner)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Was steckt im Löser?")
hk = S["h_klasse"]
hz = EV.heuristik_zeilen(d, hk)
st.markdown(
    f"HiGHS bringt eigene Primalheuristiken mit. Eingefroren: Klasse {hk}, {hz['Standard']['n']} Läufe je Einstellung (4 neue Instanzen × 2 Wiederholungen), {EV.g(C.HEUR_T)} s, ein Heuristik-Schalter nach dem anderen abgeschaltet. "
    "„Alle aus“ heißt: die vier Schalter aus und der Heuristik-Aufwand 0."
)
tabelle([{"Einstellung": konf, "Zeit bis ≤ 5 % (Median, s)": "nie" if math.isinf(z["median"]) else EV.zahl(z["median"]),
          "Spanne (s)": "–" if z["min"] is None else f"{EV.zahl(z['min'])} bis {EV.zahl(z['max'])}", "Läufe nie ≤ 5 %": f"{z['nie']} von {z['n']}",
          "Endlücke % (Mittel / Maximum)": f"{EV.zahl(z['luecke_mittel'])} / {EV.zahl(z['luecke_max'])}"} for konf, z in hz.items()])
st.plotly_chart(build_heur(hz, C.HEUR_T), width="stretch", key="heur_chart")
konf = S["h_konf"]
z0, z1 = hz["Standard"], hz[konf]
kind, text = EV.verdict_heuristics(z0["median"], z1["median"], z0["luecke_mittel"], z1["luecke_mittel"], z0["nie"], z1["nie"], z1["n"], C.HEUR_T)
if konf == "Standard":
    kind, text = "info", "Das ist die Standardeinstellung; verglichen wird mit ihr selbst."
getattr(st, kind)(text)
st.caption("Zeiten an der Budgetgrenze schwanken (Wanduhr). Dass der Löser durch seine eingebauten Heuristiken (vor allem Feasibility Jump) früh gute Lösungen liefert, ist eine **Deutung**, kein Messergebnis; gemessen nur auf S und G, nicht auf L und M.")
if st.button(f"🔴 Live rechnen: Klasse {C.LIVE_HEUR_KLASSE}, 2 Läufe à {EV.g(C.LIVE_HEUR_T)} s", key="live_heur", help="Standard und die gewählte Einstellung, ein Einzellauf je Zelle (Ausgangsreihenfolge)."):
    st.session_state["live_heur_stand"] = (konf, S["h_effort"])
stand = st.session_state.get("live_heur_stand")
if stand == (konf, S["h_effort"]):
    hseed = C.HEUR_SEEDS[0]
    with st.spinner(f"Rechnet: 2 Läufe à {EV.g(C.LIVE_HEUR_T)} s …"):
        lh = _live_heur(hseed, konf, S["h_effort"])
    bz_h = min(d["bezug"][f"S{hseed}"], *[r["obj"] for r in lh.values() if r["obj"] is not None])
    if not all(r["zulaessig"] for r in lh.values()):
        st.error("Mindestens eine Live-Lösung überdeckt nicht alle Zeilen; das Ergebnis wird nicht gezeigt.")
    else:
        t5 = {k: M.zeit_bis_luecke([tuple(e) for e in r["trace"]], bz_h, C.GRENZE_PROZENT) for k, r in lh.items()}
        gl = {k: M.luecke_prozent(r["obj"], bz_h) for k, r in lh.items()}
        kind, text = EV.verdict_heuristics(t5["Standard"] if t5["Standard"] is not None else float("inf"), t5["gewählt"] if t5["gewählt"] is not None else float("inf"),
                                           gl["Standard"], gl["gewählt"], int(t5["Standard"] is None), int(t5["gewählt"] is None), 1, C.LIVE_HEUR_T)
        getattr(st, kind)("Live, ein Lauf je Zelle (S51): " + text)

st.markdown("---")

# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Finden und Beweisen")
bs = S["b_instanz"]
zeilen5 = [r for r in EV.beweis_zeilen(d) if r["seed"] == bs]
bg = EV.beweis_gesamt(d)
fg = EV.finden_gier(d)
anteile = sorted(bg["t_opt_anteil"])
st.markdown(
    f"Wo der Löser beweist, fallen Finden und Beweisen nicht zusammen: Der beste Wert liegt vor dem Beweis vor, in den {bg['n']} eingefrorenen Läufen im Median nach {EV.zahl(100 * float(np.median(anteile)), 0)} % "
    f"der Beweiszeit (Spanne {EV.zahl(100 * anteile[0], 0)} bis {EV.zahl(100 * anteile[-1], 0)} %). Hilft ein **Start** (Gier-Lösung, oder das Optimum selbst) dem **Beweisen**? "
    f"Eingefroren: Klasse L, Instanz L{bs}, {len(zeilen5)} Wiederholungen, Grenze {EV.g(C.BEWEIS_LIMIT)} s."
)
if zeilen5:
    tabelle([{"Wiederholung": r["rep"] + 1, "ohne Start: Beweis (s)": EV.zahl(r["ohne"]["sec"]), "bester Wert ohne Start nach (s)": zeit_text(r["ohne"]["t_opt"]),
              "Gier-Start: Beweis (s)": EV.zahl(r["gier"]["sec"]) + ("" if r["gier"]["bewiesen"] else " (nicht bewiesen)"),
              "Optimum als Start: Beweis (s)": EV.zahl(r["opt"]["sec"]) + ("" if r["opt"]["bewiesen"] else " (nicht bewiesen)")} for r in zeilen5])
    st.plotly_chart(build_prove(zeilen5), width="stretch", key="prove_chart")
    schl = {"ohne Start": "ohne", "Gier-Start": "gier", "Optimum als Start": "opt"}[S["b_start"]]
    med = lambda f: float(np.median([f(r) for r in zeilen5]))  # noqa: E731
    t_ohne = med(lambda r: r["ohne"]["sec"])
    t_mit = med(lambda r: r[schl]["sec"]) if schl != "ohne" else t_ohne
    if schl == "ohne":
        st.info(f"Ohne Start: Beweis nach {EV.zahl(t_ohne)} s im Median, Spanne {EV.zahl(min(r['ohne']['sec'] for r in zeilen5))} bis {EV.zahl(max(r['ohne']['sec'] for r in zeilen5))} s "
                f"(Streuung {EV.zahl(EV.streuung_ohne_start(d, bs) or 1)}); der beste Wert lag im Median nach {EV.zahl(med(lambda r: r['ohne']['t_opt']))} s vor.")
    else:
        kind, text = EV.verdict_find_prove(med(lambda r: r["ohne"]["t_opt"]), t_ohne, t_mit, C.BEWEIS_LIMIT, EV.streuung_ohne_start(d, bs))
        getattr(st, kind)("Mediane über 3 Wiederholungen. " + text)
    st.caption(
        f"Über alle 5 Instanzen ({bg['n']} Läufe, alle bewiesen) gegen „ohne Start“: Gier-Start im Median das {EV.zahl(bg['gier']['median'])}-fache ({EV.zahl(bg['gier']['min'])} bis {EV.zahl(bg['gier']['max'])}; "
        f"im Rahmen der Streuung {bg['gier']['rahmen']}, länger {bg['gier']['laenger']}, kürzer {bg['gier']['kuerzer']}); Optimum als Start im Median das {EV.zahl(bg['opt']['median'])}-fache "
        f"({EV.zahl(bg['opt']['min'])} bis {EV.zahl(bg['opt']['max'])}; im Rahmen {bg['opt']['rahmen']}, länger {bg['opt']['laenger']}, kürzer {bg['opt']['kuerzer']}). "
        "Ein einzelner Instanzvergleich oben kann davon abweichen (er bildet das Verhältnis der Mediane über 3 Wiederholungen, die Zählung hier das Verhältnis je Lauf); die Zeiten hängen an der Wanduhr. "
        f"Die Bandbreite stammt aus nur 3 Läufen je Instanz, die tatsächliche Streuung kann größer sein: {bg['opt']['laenger']} Läufe länger gegen {bg['opt']['kuerzer']} kürzer beim Optimum als Start sind deshalb kein belastbarer Unterschied. "
        f"Finden (Zeit bis zum besten Wert, Gier-Start gegen ohne Start): im Median das {EV.zahl(fg['median'])}-fache, in {fg['kuerzer']} von {fg['n']} Läufen kürzer, in {fg['laenger']} länger; "
        f"die Zeit bis höchstens 5 % über dem besten Wert ist in {fg['z5_kuerzer']} von {fg['n']} Läufen kürzer. Das Beweisen verkürzt ein Start in dieser Messung nicht erkennbar."
    )
if st.button(f"🔴 Live rechnen: L{C.LIVE_BEWEIS_SEED}, Grenze {EV.g(C.LIVE_BEWEIS_LIMIT)} s", key="live_beweis", help="Ein Einzellauf ohne Start, dann einer mit dem gewählten Start (nur Gier-Start oder Optimum)."):
    st.session_state["live_beweis_stand"] = S["b_start"]
if st.session_state.get("live_beweis_stand") == S["b_start"]:
    with st.spinner(f"Rechnet: bis zu 2 Läufe, jeder höchstens {EV.g(C.LIVE_BEWEIS_LIMIT)} s …"):
        lb = _live_beweis(C.LIVE_BEWEIS_SEED, S["b_start"])
    if lb["ohne"]["zulaessig"] is False:
        st.error("Die Live-Lösung überdeckt nicht alle Zeilen; das Ergebnis wird nicht gezeigt.")
    elif lb["mit"] is None:
        st.info("Ohne Start gewählt, oder das Optimum ist in der Grenze nicht bewiesen worden und kann daher nicht als Start dienen. Gezeigt wird nur der Lauf ohne Start: "
                f"bewiesen {'ja' if lb['ohne'].get('bewiesen') else 'nein'}, {EV.zahl(lb['ohne'].get('sec', 0))} s.")
    else:
        t_o = lb["ohne"]["sec"] if lb["ohne"].get("bewiesen") else None
        t_m = lb["mit"]["sec"] if lb["mit"].get("bewiesen") else None
        kind, text = EV.verdict_find_prove(lb["ohne"].get("t_opt"), t_o, t_m, C.LIVE_BEWEIS_LIMIT)
        getattr(st, kind)("Live, ein Lauf je Fassung (L55): " + text)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
streu_max = max(EV.streuung_ohne_start(d, sd) or 1.0 for sd in C.BEWEIS_SEEDS)
g1, g2 = M.median_spanne(EV.zeiten5(d, "G", "A"))[1], M.median_spanne(EV.zeiten5(d, "G", "A", "a_wdh"))[1]
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Gemessen? |
|---|---|---|
| **Eine Problemklasse** (Überdeckung, erfundene Daten) | Für andere Aufgaben (Zuordnung, Standortplanung, Routen) sagt die Messung nichts. | nur Überdeckung |
| **3 Instanzen je Klasse, 9 Läufe** | Die 3 Wiederholungen einer Instanz sind Umordnungen, keine neuen Stichprobenpunkte; wenige Instanzen rechtfertigen keine allgemeine Schlagzeile. | 12 Instanzen insgesamt |
| **Eine einfache Metaheuristik** (Iterated Greedy) | Eine starke Metaheuristik (etwa eine Lagrange-Heuristik oder ein Rangkern-Verfahren) wurde nicht gegengemessen; „Heuristik schlägt Löser“ gilt nur für diese IG. | nein |
| **Ein auf zwei Instanzen je Klasse abgestimmter Matheuristik-Arm** | Parameter an 8 Abstimm-Instanzen gewählt (getrennte Zufalls-Seeds); andere Einstellungen oder ein anderer Arm können anders abschneiden. | Abstimmung in der README |
| **HiGHS 1.16.1, ein Faden, 10 s** | Der Löser wird laufend erweitert (neue Primalheuristiken); andere Fassungen, andere Löser, mehrere Fäden oder längere Budgets wurden nicht gemessen. | nein |
| **Wanduhr auf einem belasteten Rechner** | Zeiten hängen möglicherweise an Last und Rechner, die Ursache wurde nicht gemessen (Beweiszeit derselben Instanz bis zum {EV.zahl(streu_max)}-Fachen; die Zeit bis 5 % des Lösers auf G zwischen zwei Messungen bis zum {EV.zahl(g2 / g1, 1)}-Fachen; auf M liegen die Beweise des Lösers am Rand von 10 s, die Wiederholmessung beweist {EV.bewiesen_zahl(d, 'M', 'A', 'a_wdh')} statt {EV.bewiesen_zahl(d, 'M')} von 9 Läufen); Zählungen in Knoten und Iterationen sind stabiler als Sekunden. | Streuung und Wiederholmessung in der README |
| **Heuristiken und Matheuristiken beweisen nichts** | Eine kleine Lücke zum Bezug ist keine Optimalitätslücke; wo der Löser nicht beweist, ist der Bezug nur eine beste bekannte Obergrenze. | – |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen.** Alle Daten sind erfunden (zufällig erzeugte Überdeckungsaufgaben). Der Bezug einer Instanz ist der beste Wert über alle Läufe dieser Instanz.
**Grenzen.** Die eingefrorenen Kurven sind Wanduhr-Messungen eines Rechners mit fremder Last; die Live-Läufe in dieser App sind Einzelläufe auf dem Rechner der Sitzung und gehen in keine Zählung ein.
**Bekannte Probleme und Unsicherheiten.** Die Ursache einzelner Ausreißer (ein Lauf mit abgeschalteten Heuristiken weit über dem Bezug) ist nicht untersucht; der Rückruf-Zeitstempel zählt ab `run()`
(ob das Presolve eingeschlossen ist, ist nicht getrennt geprüft); der Instanzaufbau in Python ist nicht in den Zeiten enthalten, ebenso der Aufbau des HiGHS-Modells bei A, W und D (auf G rund 0,05 s; bei E2 zählt er), was die Löserarme gegenüber C leicht begünstigt; Linux (Cloud) und Python 3.12 sind für die Zeiten nicht gemessen; ein echter
Mausklick auf die Knöpfe im Browser ist nicht automatisiert getestet.
        """
    )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/frueh-gut-spaet-bewiesen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind eine 0/1-Matrix $A$ (Zeilen: zu bedienende Ziele, Spalten: Touren) und Kosten $c$; gesucht ist die billigste Auswahl von Spalten, die jede Zeile deckt. Verglichen werden Verfahren an der Kurve $p(t)$ ihres besten bekannten Wertes über die Zeit $t$ und am Primalintegral $P(T)$.

| Symbol | Bedeutung |
|---|---|
| $A,\ c,\ x$ | Überdeckungsmatrix, Kosten der Spalten und Auswahl der Spalten ($x_j = 1$: Spalte gewählt) |
| $m,\ n$ | Zahl der Zeilen und der Spalten |
| $p(t)$ | bester bekannter Wert (Inkumbent) eines Verfahrens zur Zeit $t$, eine Treppenfunktion |
| $z^{*}$ | Bezugswert: bester Wert, den irgendein Lauf auf der Instanz erreicht hat |
| $\gamma(t)$ | Abstand zum Bezug zur Zeit $t$; $\gamma = 1$, solange keine Lösung vorliegt |
| $T$ | Zeitfenster (Budget) in Sekunden |
| $P(T)$ | Primalintegral: Mittel von $\gamma$ über $[0, T]$; kleiner heißt früher gut |
| $\hat{x},\ x^{LP}$ | Inkumbent und Lösung der LP-Relaxation |
| $r$ | zufälliger Anteil der fixierten Spalten, der im Teil-MIP trotzdem frei bleibt |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/frueh-gut-spaet-bewiesen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Problem (Set Covering).** Gegeben eine 0/1-Matrix $A \in \{0,1\}^{m \times n}$ und Kosten $c \in \mathbb{N}^n$; gesucht ist $x \in \{0,1\}^n$ mit
$$\min \; c^\top x \quad \text{u. d. N.} \quad A x \ge \mathbf{1}, \; x \in \{0,1\}^n.$$

**Lücke und Bezug.** Für eine Lösung mit Wert $p$ und den Bezugswert $z^{*}$ (bester bekannter Wert; Standard: bester Wert aller Läufe der Instanz, in Experiment 3 wahlweise der Referenzlauf des Lösers) ist die Lücke $(p - z^{*})/z^{*}$.

**Primalintegral.** Ist $p(t)$ der beste Wert zur Zeit $t$ (Treppenfunktion; ohne Lösung $\gamma = 1$), so ist
$$\gamma(t) = \begin{cases} 1, & \text{keine Lösung} \\ \dfrac{|z^{*} - p(t)|}{\max(|z^{*}|, |p(t)|)}, & \text{sonst} \end{cases}, \qquad P(T) = \frac{1}{T}\int_0^T \gamma(t)\,dt.$$
Hier ist $P(T)$ schon durch $T$ geteilt (Mittel von $\gamma$, nicht das Integral selbst); es hängt von $z^{*}$ und $T$ ab. Der Betrag im Zähler zählt auch einen Wert unter dem Bezug als Lücke (relevant nur beim Bezug „Referenzlauf“).

**Kreuzung.** Für zwei Kurven $p_X, p_Y$ ist die Kreuzung das kleinste Gitter-$t$ mit $p_X(s) \le p_Y(s)$ für alle Gitterpunkte $s \ge t$ bis $T$; gibt es keines (X ist bei $T$ schlechter), „keine“.

**RINS-artige Nachbarschaft (E2).** Sei $\hat{x}$ der Inkumbent und $x^{LP}$ die LP-Lösung. Fixiere $x_j = 1$, wenn $\hat{x}_j = 1$ und $x^{LP}_j = 1$, und $x_j = 0$, wenn $\hat{x}_j = 0$ und $x^{LP}_j = 0$; alle übrigen Spalten sind frei,
dazu wird ein zufälliger Anteil $r$ der fixierten Spalten wieder freigegeben ($r = 0$ am Anfang und nach jedem Erfolg, nach einem Misserfolg wächst $r$ um einen Schritt, gewählt 0,05, höchstens 1). Das Teil-MIP ist die Aufgabe oben mit diesen Fixierungen. Der Inkumbent ist zulässig für das Teil-MIP und wird ihm als Startlösung mitgegeben; angenommen wird nur ein besserer Wert, der Inkumbent wird also nie schlechter.

**Literatur.** T. Berthold, *Measuring the impact of primal heuristics*, ZIB-Report 13-17, 2013: Primal Gap und Primalintegral (die Demo teilt das Integral durch $T$). E2 ist vereinfacht an RINS angelehnt
(E. Danna, E. Rothberg, C. Le Pape, *Exploring relaxation induced neighborhoods to improve MIP solutions*, Mathematical Programming 102 (2005), 71–90; zitiert nach T. Berthold, Dissertation, TU Berlin, 2014, Kapitel 6):
RINS läuft im Suchbaum des Lösers mit der LP-Lösung des Knotens, E2 außerhalb, mit einer einzigen LP-Lösung und nach Misserfolgen zusätzlich zufällig freigegebenen Spalten.
Keine Zahl aus der Literatur steht in dieser Demo, und sie erhebt keinen Anspruch auf Neuheit.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Matheuristiken: Löser als Baustein erklärt](https://sebastianhanisch.net/konzepte-matheuristiken.html)."
)
