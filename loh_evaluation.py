"""Auswertung der eingefrorenen Messungen und Verdikte (reine Funktionen).

Die Daten stehen in `loh_kurven.json` (Erzeuger `tools/loh_make_tables.py`). Alle Funktionen bekommen das Daten-Wörterbuch `d` als Argument (testbar mit handgesetzten
Daten). Verdikte sind reine Funktionen `verdict_*(...) -> (Art, Text)`: die App ruft `getattr(st, Art)(Text)`, `tests/test_verdicts.py` prüft Schwellen und jede Zahl im Text.
Zahlen im Text haben das Dezimalkomma (`zahl`)."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

import loh_constants as C
import loh_measures as M

DATEI = Path(__file__).with_name("loh_kurven.json")

# Schwellen der Verdikte (vor den Messungen festgelegt, siehe tools/loh_make_tables.py)
S_MIN = 1.1                # kleinste Bandgrenze (Streuung der Beweiszeit); gemessene Streuungen je Instanz stehen in der README
S_EINZEL = 1.6             # Bandgrenze bei nur einem Lauf je Fassung (aufgerundet aus der größten gemessenen Streuung der Beweiszeit)
FAKTOR_RAUSCHEN = 1.5      # Verdikt Heuristik-Schalter: Faktor der 5-%-Zeiten höchstens
LUECKE_RAUSCHEN = 0.5      # … und Endlücke höchstens so viele Prozentpunkte höher
IG_ANTEIL = 0.2            # Anteil des Budgets für die IG-Phase von D und E2 (wie `loh_algorithm.arm_lauf`; nur für Texte)


def zahl(x, stellen=2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{stellen}f}".replace(".", ",")


def g(x) -> str:
    """Kurze Zahl ohne überflüssige Stellen, Dezimalkomma (Zielwerte sind meist ganzzahlig)."""
    return f"{x:g}".replace(".", ",")


# ---------------------------------------------------------------- Daten

@lru_cache(maxsize=1)
def lade_daten() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def spur(a: dict) -> list:
    """Spur eines Arms als Liste von Tupeln (t, Wert, Zähler 1, Zähler 2)."""
    return [tuple(e) for e in a["trace"]]


def laeufe(d: dict, klasse: str, liste: str = "kurven") -> list:
    return [r for r in d[liste] if r["klasse"] == klasse]


def lauf(d: dict, klasse: str, seed: int, rep: int, liste: str = "kurven") -> dict:
    return next(r for r in d[liste] if r["klasse"] == klasse and r["seed"] == seed and r["rep"] == rep)


def bezug_von(d: dict, klasse: str, seed: int, art: str = C.BEZUG_ALLE) -> float:
    key = f"{klasse}{seed}"
    return d["bezug"][key] if art == C.BEZUG_ALLE else d["instanzen"][key]["ref"]["obj"]


def mess_seed(instanz_nr: int) -> int:
    return C.MESS_SEEDS[instanz_nr - 1]


# ---------------------------------------------------------------- Kennzahlen je Lauf und Arm

def endwert(a: dict, T: float):
    """Wert der Kurve zur Zeit T (None, wenn bis T keine Lösung vorlag)."""
    return M.step_value(spur(a), T)


def kennzahlen(a: dict, bezug: float, T: float) -> dict:
    """Endwert und Endlücke bei T, Primalintegral über [0, T], Zeit bis höchstens 5 % über dem Bezug (bis T), bewiesen-Kennzeichen."""
    s = [e for e in spur(a) if e[0] <= T + 1e-12]
    end = M.step_value(s, T)
    z5 = M.zeit_bis_luecke(s, bezug, C.GRENZE_PROZENT)
    return dict(end=end, luecke=None if end is None else M.luecke_prozent(end, bezug), pi=M.primal_integral(s, bezug, T), zeit5=z5,
                bewiesen=bool(a.get("bewiesen", False)) and T >= C.T_FROZEN)


def zaehlung(d: dict, klasse: str, x: str, y: str = "A", T: float = C.T_FROZEN) -> tuple:
    """Endwert von Arm x gegen Arm y über alle Läufe der Klasse: (besser, gleich, schlechter, Läufe). Kleiner ist besser."""
    b = gl = s = 0
    for r in laeufe(d, klasse):
        ex, ey = endwert(r["arme"][x], T), endwert(r["arme"][y], T)
        if ex is None or ey is None:
            if ex is None and ey is None:
                gl += 1
            elif ex is None:
                s += 1
            else:
                b += 1
            continue
        if ex < ey - 1e-9:
            b += 1
        elif ex > ey + 1e-9:
            s += 1
        else:
            gl += 1
    return b, gl, s, b + gl + s


def kreuzungen(d: dict, klasse: str, gegner: str, T: float = C.T_FROZEN) -> list:
    """Kreuzung des Lösers allein (A) gegen den Gegner in jedem Lauf der Klasse (None = keine bis T), in der Reihenfolge der Läufe."""
    out = []
    for r in laeufe(d, klasse):
        sx = [e for e in spur(r["arme"]["A"]) if e[0] <= T + 1e-12]
        sy = [e for e in spur(r["arme"][gegner]) if e[0] <= T + 1e-12]
        out.append(M.kreuzung(sx, sy, T, C.KREUZ_DT))
    return out


def zeiten5(d: dict, klasse: str, arm: str, liste: str = "kurven") -> list:
    """Zeit bis höchstens 5 % über dem Bezug je Lauf der Klasse (None = nie bis T)."""
    return [M.zeit_bis_luecke(spur(r["arme"][arm]), bezug_von(d, klasse, r["seed"]), C.GRENZE_PROZENT) for r in laeufe(d, klasse, liste)]


def integral_mittel(d: dict, klasse: str, arm: str, T: float = C.T_FROZEN, art: str = C.BEZUG_ALLE) -> float:
    """Mittleres Primalintegral des Arms über die Läufe der Klasse."""
    return float(np.mean([kennzahlen(r["arme"][arm], bezug_von(d, klasse, r["seed"], art), T)["pi"] for r in laeufe(d, klasse)]))


def rangumkehr(d: dict, klasse: str | None = None, T: float = C.T_FROZEN, art: str = C.BEZUG_ALLE) -> tuple:
    """Armpaare mit verschiedenem Endwert, bei denen Endwert und Primalintegral entgegengesetzt ordnen: (Umkehrungen, Paare).
    Gleicher Endwert zählt nicht. Alle fünf Arme, jeder Lauf einzeln; klasse None = alle Klassen."""
    umkehr = paare = 0
    for r in d["kurven"]:
        if klasse is not None and r["klasse"] != klasse:
            continue
        bz = bezug_von(d, r["klasse"], r["seed"], art)
        kz = {a: kennzahlen(r["arme"][a], bz, T) for a in C.ARMS}
        for i, a in enumerate(C.ARMS):
            for b in C.ARMS[i + 1:]:
                ea, eb = kz[a]["end"], kz[b]["end"]
                if ea is None or eb is None or abs(ea - eb) < 1e-9:
                    continue
                paare += 1
                umkehr += (ea < eb) != (kz[a]["pi"] < kz[b]["pi"])
    return umkehr, paare


def heuristik_zeilen(d: dict, klasse: str) -> dict:
    """Heuristik-Schalter (eingefroren): je Einstellung Zeit bis 5 % (Median, Minimum, Maximum, Läufe ohne), Endlücke (Mittel, Maximum), Läufe."""
    out = {}
    for konf in C.KONFIGS:
        rs = [r for r in d["heuristiken"] if r["klasse"] == klasse and r["konf"] == konf]
        zeiten, luecken = [], []
        for r in rs:
            bz = d["bezug"][f"{klasse}{r['seed']}"]
            zeiten.append(M.zeit_bis_luecke([tuple(e) for e in r["trace"]], bz, C.GRENZE_PROZENT))
            luecken.append(M.luecke_prozent(r["obj"], bz))
        ok = [z for z in zeiten if z is not None]
        median = math.inf if len(ok) * 2 < len(zeiten) else float(np.median([z if z is not None else math.inf for z in zeiten]))
        out[konf] = dict(n=len(rs), median=median, min=min(ok) if ok else None, max=max(ok) if ok else None, nie=len(zeiten) - len(ok),
                         luecke_mittel=float(np.mean(luecken)) if luecken else None, luecke_max=max(luecken) if luecken else None)
    return out


def beweis_zeilen(d: dict) -> list:
    """Finden und Beweisen (eingefroren): je Instanz die Läufe mit den drei Startarten."""
    return [r for r in d["beweis"] if r.get("ref_bewiesen")]


def bewiesen_zahl(d: dict, klasse: str, arm: str = "A", liste: str = "kurven") -> int:
    """Zahl der Läufe der Klasse, in denen der Löser (Arm A, W oder D) bis zum Ende des Laufs bewiesen hat; `liste="a_wdh"`: Wiederholmessung des Lösers allein."""
    return sum(bool(r["arme"][arm].get("bewiesen")) for r in laeufe(d, klasse, liste))


def finden_gier(d: dict) -> dict:
    """Experiment 5, Finden (eingefroren, nicht Teil der Beweiszeit-Tabelle): Gier-Start gegen ohne Start je Lauf: Verhältnis der Zeit bis zum besten Wert (Median, kürzer, länger)
    und Zahl der Läufe, in denen der Gier-Start früher höchstens 5 % über dem besten Wert (= Wert ohne Start am Ende) liegt."""
    zeilen = beweis_zeilen(d)
    w = [r["gier"]["t_opt"] / r["ohne"]["t_opt"] for r in zeilen]
    z5 = [(M.zeit_bis_luecke([tuple(e) for e in r["ohne"]["trace"]], r["ohne"]["obj"], C.GRENZE_PROZENT),
           M.zeit_bis_luecke([tuple(e) for e in r["gier"]["trace"]], r["ohne"]["obj"], C.GRENZE_PROZENT)) for r in zeilen]
    return dict(n=len(zeilen), median=float(np.median(w)), kuerzer=sum(x < 1 for x in w), laenger=sum(x > 1 for x in w),
                z5_kuerzer=sum(b is not None and (a is None or b < a) for a, b in z5))


def streuung_ohne_start(d: dict, seed: int) -> float | None:
    """Größte durch kleinste Beweiszeit ohne Start derselben Instanz (über die bewiesenen Wiederholungen)."""
    ts = [r["ohne"]["sec"] for r in beweis_zeilen(d) if r["seed"] == seed and r["ohne"]["bewiesen"]]
    return max(ts) / min(ts) if len(ts) >= 2 else None


def beweis_gesamt(d: dict) -> dict:
    """Finden und Beweisen über alle bewiesenen Referenz-Instanzen und Wiederholungen (eingefroren): je Start (`gier`, `opt`) das Verhältnis w = Beweiszeit mit Start /
    ohne Start (Median, Minimum, Maximum) und die Zahl der Läufe im Band 1/s bis s (s = Streuung der Instanz, mindestens S_MIN), länger und kürzer."""
    zeilen = beweis_zeilen(d)
    out = {"n": len(zeilen), "t_opt_anteil": [r["ohne"]["t_opt"] / r["ohne"]["sec"] for r in zeilen]}
    for name in ("gier", "opt"):
        ws = [r[name]["sec"] / r["ohne"]["sec"] for r in zeilen]
        rahmen = laenger = kuerzer = 0
        for r, w in zip(zeilen, ws):
            s = max(S_MIN, streuung_ohne_start(d, r["seed"]) or S_MIN)
            if w > s:
                laenger += 1
            elif w < 1 / s:
                kuerzer += 1
            else:
                rahmen += 1
        out[name] = dict(median=float(np.median(ws)), min=min(ws), max=max(ws), rahmen=rahmen, laenger=laenger, kuerzer=kuerzer)
    return out


# ---------------------------------------------------------------- Verdikte

def verdict_end(arm: str, x_end, a_end, besser: int, gleich: int, schlechter: int, n: int, budget: float, t_frozen: float = C.T_FROZEN,
                a_zeit5=None) -> tuple[str, str]:
    """Experiment 1: Endwert von Arm `arm` gegen den Löser allein (A). Die Zählung stammt immer aus den eingefrorenen 10-s-Läufen der Klasse und sagt das im Text."""
    zaehl = f"(eingefroren: {g(t_frozen)} s, {n} Läufe dieser Klasse: {besser} besser, {gleich} gleich, {schlechter} schlechter)"
    if x_end is None or a_end is None:
        return "warning", f"Bis {g(budget)} s hat {'der Löser allein' if a_end is None else arm} noch keine Lösung; ein Vergleich der Endwerte ist hier nicht möglich {zaehl}."
    if x_end < a_end - 1e-9:
        kopf, art = f"{arm} ist hier am Ende besser ({g(x_end)} gegen {g(a_end)}); ein Lauf sagt wenig {zaehl}.", "success"
    elif x_end > a_end + 1e-9:
        kopf, art = f"Der Löser allein ist am Ende besser ({g(a_end)} gegen {g(x_end)} bei {arm}) {zaehl}.", "warning"
    else:
        kopf, art = f"Gleicher Endwert {g(x_end)} bei {arm} und beim Löser allein {zaehl}.", "info"
    zusatz = ""
    if abs(budget - t_frozen) > 1e-9:
        zusatz += f" Die Zählung gilt für {g(t_frozen)} s, dieser Lauf hat {g(budget)} s. Er ist ein Ausschnitt des eingefrorenen {g(t_frozen)}-s-Laufs; „am Ende“ meint das Ende des Ausschnitts."
        if arm.startswith(("D ", "E2 ")):
            zusatz += (f" Die IG-Phase von {arm.split()[0]} dauert im eingefrorenen Lauf {g(IG_ANTEIL * t_frozen)} s ({g(100 * IG_ANTEIL)} % von {g(t_frozen)} s), "
                       f"nicht {g(100 * IG_ANTEIL)} % von {g(budget)} s.")
    if a_zeit5 is None:
        zusatz += f" Der Löser allein hatte hier bis {g(budget)} s keine Lösung höchstens 5 % über dem Bezug."
    return art, kopf + zusatz


def verdict_crossing(zeiten: list, T: float, gegner: str, n_bewiesen: int = 0, n_bewiesen_wdh: int | None = None) -> tuple[str, str]:
    """Experiment 2: Kreuzungen des Lösers allein gegen den Gegner über die Läufe einer Klasse (None = keine bis T). „Nicht schlechter“ ist nur an den Gitterpunkten
    (Gitter C.KREUZ_DT bis T) geprüft; Gleichstand zählt dazu, auch wenn beide noch keine Lösung haben."""
    n = len(zeiten)
    ok = [z for z in zeiten if z is not None]
    keine = n - len(ok)
    gitter = f"an jedem Gitterpunkt (Gitter {zahl(C.KREUZ_DT, 1)} s)"
    zusatz = (f" In {n_bewiesen} von {n} Läufen hat der Löser bis {g(T)} s bewiesen; Beweis und Fund fallen nicht zusammen." + _wdh_hinweis(n_bewiesen, n_bewiesen_wdh, n)) if n_bewiesen else ""
    if not ok:
        return "warning", f"In keinem der {n} Läufe holt der Löser allein {gegner} bis {g(T)} s ein.{zusatz}"
    med, lo, hi = float(np.median(ok)), min(ok), max(ok)
    if keine:
        return "warning", (f"In {keine} von {n} Läufen holt der Löser allein {gegner} bis {g(T)} s nicht ein; in den übrigen {len(ok)} ab {zahl(med, 1)} s im Median "
                           f"(Spanne {zahl(lo, 1)} bis {zahl(hi, 1)} s; nicht schlechter {gitter}).{zusatz}")
    if hi <= C.KREUZ_DT + 1e-9:
        return "info", (f"Der Löser allein ist in allen {n} Läufen {gitter} nicht schlechter als {gegner} (Gleichstand zählt dazu, auch wenn beide noch keine Lösung haben; "
                        f"vor {zahl(C.KREUZ_DT, 1)} s wird nicht geprüft).{zusatz}")
    return "success", (f"Ab {zahl(med, 1)} s im Median (Spanne {zahl(lo, 1)} bis {zahl(hi, 1)} s, {n} Läufe) ist der Löser allein {gitter} nicht schlechter als {gegner}.{zusatz}")


_FENSTER_BEZUG = "Andere Fenster ändern das Integral; ein anderer Bezug nur dort, wo er einen anderen Wert hat."


def verdict_rank(end_a, end_b, pi_a: float, pi_b: float, name_a: str = "A", name_b: str = "B") -> tuple[str, str]:
    """Experiment 3: ordnen Endwert und Primalintegral zwei Arme gleich? Gleicher Endwert zählt nicht als Umkehr (und das Integral entscheidet dann nichts)."""
    if end_a is None or end_b is None:
        return "info", "Bis zum Ende dieses Fensters hat mindestens ein Arm keine Lösung; der Endwert ordnet hier nicht."
    if abs(end_a - end_b) < 1e-9:
        return "info", (f"Gleicher Endwert ({g(end_a)}); die Primalintegrale sind {zahl(pi_a, 4)} ({name_a}) und {zahl(pi_b, 4)} ({name_b}). "
                        f"Ein Rang aus dem Endwert ist nicht möglich. {_FENSTER_BEZUG}")
    a_besser_end, a_besser_pi = end_a < end_b, pi_a < pi_b
    if abs(pi_a - pi_b) < 1e-12:
        return "info", f"Verschiedene Endwerte ({g(end_a)} und {g(end_b)}), aber gleiche Primalintegrale ({zahl(pi_a, 4)}): das Integral ordnet hier nicht."
    if a_besser_end == a_besser_pi:
        return "success", (f"Endwert ({g(end_a)} gegen {g(end_b)}) und Primalintegral ({zahl(pi_a, 4)} gegen {zahl(pi_b, 4)}) ordnen {name_a} und {name_b} gleich. "
                           f"{_FENSTER_BEZUG}")
    return "warning", (f"Endwert ({g(end_a)} gegen {g(end_b)}) und Primalintegral ({zahl(pi_a, 4)} gegen {zahl(pi_b, 4)}) ordnen {name_a} und {name_b} entgegengesetzt. "
                       f"{_FENSTER_BEZUG}")


def verdict_find_prove(t_opt, t_ohne, t_mit, grenze: float, s=None) -> tuple[str, str]:
    """Experiment 5. t_ohne, t_mit: Beweiszeit ohne und mit Start in Sekunden (None = bis `grenze` nicht bewiesen); t_opt: Zeit des besten Wertes ohne Start.
    Bandgrenze s = Streuung der Beweiszeit ohne Start derselben Instanz (mindestens S_MIN; ohne Angabe S_EINZEL, ein Lauf je Fassung)."""
    s = max(S_MIN, s) if s is not None else S_EINZEL
    fund = f"Der beste Wert lag nach {zahl(t_opt)} s vor" if t_opt is not None else "Für den besten Wert liegt keine Zeitangabe vor"
    if t_ohne is None and t_mit is None:
        return "warning", f"In keiner Fassung bewiesen bis {g(grenze)} s: über das Beweisen lässt sich hier nichts sagen. {fund}."
    if t_mit is None:
        return "warning", (f"{fund}, der Beweis ohne Start nach {zahl(t_ohne)} s; mit Start bewies der Löser bis {g(grenze)} s nicht "
                           f"(Beweisen dauerte mit Start mindestens das {zahl(grenze / t_ohne)}-fache).")
    if t_ohne is None:
        return "info", (f"{fund}; ohne Start nicht bewiesen bis {g(grenze)} s, mit Start nach {zahl(t_mit)} s "
                        f"(Beweisen dauerte mit Start höchstens das {zahl(t_mit / grenze)}-fache).")
    w = t_mit / t_ohne
    anteil = f" (Anteil {zahl(100 * t_opt / t_ohne, 0)} %)" if t_opt is not None else ""
    kopf = f"{fund}, der Beweis nach {zahl(t_ohne)} s{anteil}; mit Start {zahl(t_mit)} s, das {zahl(w)}-fache"
    band = f"Band {zahl(1 / s)} bis {zahl(s)}"
    if w > s:
        return "warning", f"{kopf}: Beweisen dauerte mit Start länger ({band})."
    if w < 1 / s:
        return "success", f"{kopf}: Beweisen dauerte mit Start kürzer ({band})."
    return "info", f"{kopf}: im Rahmen der Streuung ({band}); das Beweisen verkürzt der Start hier nicht erkennbar."


def verdict_heuristics(t5_std: float, t5_aus: float, gap_std: float, gap_aus: float, nie_std: int, nie_aus: int, n: int, T: float) -> tuple[str, str]:
    """Experiment 4. t5_*: Median der Zeit bis 5 % über dem Bezug (inf, wenn die Hälfte der Läufe oder mehr nie dort ankommt); gap_*: mittlere Endlücke in Prozent;
    nie_*: Läufe unter n, die bis T Sekunden nicht auf 5 % kamen. Keine Aussage aus der 5-%-Marke allein: Faktor der Zeiten, Endlücken und Läufe zusammen."""
    faktor = t5_aus / t5_std if t5_std > 0 else math.inf
    if faktor <= FAKTOR_RAUSCHEN and gap_aus - gap_std <= LUECKE_RAUSCHEN and nie_aus <= nie_std:
        return "info", (f"Unterschied unter der festgelegten Schwelle: Zeit bis 5 % (Median {zahl(t5_aus)} gegen {zahl(t5_std)} s), Endlücke ({zahl(gap_aus)} gegen {zahl(gap_std)} %) "
                        f"und Läufe ohne 5 % ({nie_aus} gegen {nie_std} von {n}) liegen innerhalb der Schwellen "
                        f"(Faktor höchstens {zahl(FAKTOR_RAUSCHEN, 1)}, Endlücke höchstens {zahl(LUECKE_RAUSCHEN, 1)} Punkte höher, nicht mehr Läufe ohne 5 %). "
                        "Die Schwelle ist absolut und die Zahl der Läufe klein, ohne Test: kleinere Unterschiede sind damit nicht ausgeschlossen.")
    zeit = "nie (mindestens die Hälfte der Läufe kommt bis zum Ende nicht auf 5 %)" if math.isinf(t5_aus) else f"{zahl(t5_aus)} s"
    fakt = "" if math.isinf(faktor) else f" (Faktor {zahl(faktor, 1)})"
    return "warning", (f"Ohne diese Heuristik: Zeit bis 5 % im Median {zeit} gegen {zahl(t5_std)} s beim Standard{fakt}, Endlücke nach {g(T)} s im Mittel "
                       f"{zahl(gap_aus)} % gegen {zahl(gap_std)} %, in {nie_aus} von {n} Läufen nicht auf 5 % (Standard: {nie_std}).")


def _wdh_hinweis(n_bewiesen: int, n_bewiesen_wdh, n: int) -> str:
    """Satz zur Wiederholmessung des Lösers allein (A ein zweites Mal): Wo die Zahl bewiesener Läufe dort anders ist, hängt der Beweis am Rand des Budgets von Last und Rechner ab."""
    if n_bewiesen_wdh is None or n_bewiesen_wdh == n_bewiesen:
        return ""
    return (f" Die Beweise liegen hier am Rand des Budgets: In der Wiederholmessung des Lösers allein (dieselbe Einstellung, später gemessen) waren es {n_bewiesen_wdh} von {n} Läufen; "
            "die Zahl bewiesener Läufe ist ein Befund dieser Messung.")


def verdict_class(klasse: str, z5_a: tuple, z5_c: tuple, zaehl_c: tuple, n_bewiesen: int, n: int, n_bewiesen_wdh: int | None = None) -> tuple[str, str]:
    """Kernfrage der Hauptansicht für eine Klasse. z5_*: (Minimum, Median, Maximum, Läufe ohne) der Zeit bis 5 % für den Löser allein (A) und die IG (C);
    zaehl_c: Endwert der IG gegen A (besser, gleich, schlechter, Läufe); n_bewiesen_wdh: bewiesene Läufe der Wiederholmessung des Lösers allein (None = nicht angegeben)."""
    amin, amed, amax, ak = z5_a
    cmin, cmed, cmax, ck = z5_c
    b, gl, s, nn = zaehl_c

    def span(mi, me, ma, k):
        return "in keinem Lauf" if me is None else f"im Median {zahl(me)} s (Spanne {zahl(mi)} bis {zahl(ma)} s{', ' + str(k) + ' Läufe nie' if k else ''})"

    if amed is None and cmed is None:
        frueh = "Weder der Löser allein noch die IG kommt in einem Lauf auf 5 % über dem Bezug."
    elif cmed is None or (amed is not None and amed < cmed - 1e-9):
        frueh = "Der Löser allein ist früher brauchbar als die IG."
    elif amed is None or cmed < amed - 1e-9:
        frueh = "Die IG ist früher brauchbar als der Löser allein."
    else:
        frueh = "Löser allein und IG sind gleich früh brauchbar."
    if n_bewiesen:
        bew = f" Der Löser bewies bis 10 s in {n_bewiesen} von {n} Läufen." + _wdh_hinweis(n_bewiesen, n_bewiesen_wdh, n)
    else:
        bew = (f" Der Löser bewies bis 10 s in keinem der {n} Läufe (der Bezug ist bei Instanzen, die ein Referenzlauf bewiesen hat, das Optimum, "
               "sonst die beste bekannte Obergrenze).")
    return "info", (f"Klasse {klasse}: Zeit bis höchstens 5 % über dem Bezug: Löser allein {span(*z5_a)}, IG {span(*z5_c)}. {frueh} "
                    f"Am Ende (10 s, {nn} Läufe): IG gegen den Löser allein {b} besser, {gl} gleich, {s} schlechter.{bew}")
