"""Live-Läufe der App (nur auf Knopfdruck, kurz, Wanduhr): Experiment 1 (Kurven, L und M), Experiment 4 (Heuristik-Schalter, S), Experiment 5 (Finden und Beweisen, L55).

Die Läufe sind Einzelläufe auf dem Rechner der Sitzung: Ihre Zeiten hängen an Last und Rechner und gehen in keine Zählung der README ein. Die eingefrorenen Messungen
(`loh_kurven.json`) sind die Grundlage aller Aussagen."""

import numpy as np

import loh_algorithm as AL
import loh_constants as C
import loh_measures as M
import loh_scenario as SC

KONFIG_OPTIONEN = {
    "Standard": {},
    "ohne Feasibility Jump": {"mip_heuristic_run_feasibility_jump": False},
    "ohne RINS und RENS": {"mip_heuristic_run_rins": False, "mip_heuristic_run_rens": False},
    "ohne Root-Reduced-Cost": {"mip_heuristic_run_root_reduced_cost": False},
    "alle aus": dict(AL.ALLE_AUS),
}


def optionen(konf: str, effort: float | None = None) -> dict:
    """Löser-Optionen einer Einstellung; `effort` (mip_heuristic_effort) überschreibt, wenn angegeben und nicht der HiGHS-Standard 0,05."""
    o = dict(KONFIG_OPTIONEN[konf])
    if effort is not None and abs(effort - 0.05) > 1e-12:
        o["mip_heuristic_effort"] = float(effort)
    return o


def _schlank(r: dict) -> dict:
    """Nur, was die App braucht: Spur, Endwert, Zähler, Zulässigkeit."""
    out = dict(trace=[(float(e[0]), float(e[1])) for e in r["trace"]], obj=r["obj"], zulaessig=True)
    for k in ("bewiesen", "nodes", "simplex", "iters", "ig_iters", "teil_mips", "verbessert", "status", "sec"):
        if k in r:
            out[k] = r[k]
    return out


def live_kurven(klasse: str, seed: int, budget: int, arme: tuple, abstimmung: dict) -> dict:
    """Experiment 1 live: die gewählten Arme nacheinander auf einer Instanz, Wiederholung 0, je Arm `budget` Sekunden (nur L und M, höchstens LIVE_BUDGET_MAX s)."""
    if klasse not in C.LIVE_KLASSEN or not (C.BUDGET_MIN <= budget <= C.LIVE_BUDGET_MAX):
        raise ValueError("live nur auf L und M mit höchstens %d s" % C.LIVE_BUDGET_MAX)
    A, c = SC.instanz(klasse, seed)
    out = {}
    for arm in arme:
        r = AL.arm_lauf(arm, A, c, float(budget), seed, abstimmung=abstimmung)
        s = _schlank(r)
        s["zulaessig"] = AL.deckt(A, r["x"]) and abs(AL.kosten(c, r["x"]) - r["obj"]) < 1e-9
        out[arm] = s
    return out


def live_heuristiken(seed: int, konf: str, effort: float, T: float = C.LIVE_HEUR_T) -> dict:
    """Experiment 4 live: Klasse S, ein Lauf mit Standardeinstellung und ein Lauf mit der gewählten Einstellung, je `T` Sekunden (Ausgangsreihenfolge)."""
    A, c = SC.instanz(C.LIVE_HEUR_KLASSE, seed)
    out = {}
    for name, opts in (("Standard", {}), ("gewählt", optionen(konf, effort))):
        r = AL.solve_highs(A, c, T, opts=opts)
        s = _schlank(r)
        s["zulaessig"] = r["x"] is not None and AL.deckt(A, r["x"])
        out[name] = s
    return out


def live_beweis(seed: int, start: str, limit: float = C.LIVE_BEWEIS_LIMIT) -> dict:
    """Experiment 5 live: Klasse L, ohne Start bis `limit` Sekunden; danach mit dem gewählten Start (Gier-Lösung oder, wenn bewiesen, das Optimum aus dem ersten Lauf)."""
    A, c = SC.instanz("L", seed)
    ohne = AL.solve_highs(A, c, limit)
    out = dict(ohne=_schlank(ohne), mit=None, start=start)
    out["ohne"]["t_opt"] = next((e[0] for e in ohne["trace"] if ohne["obj"] is not None and abs(e[1] - ohne["obj"]) < 1e-6), None)
    if start == "Gier-Start":
        x, _ = AL.gier_loesung(A, c)
        out["mit"] = _schlank(AL.solve_highs(A, c, limit, start=x.astype(float)))
    elif start == "Optimum als Start" and ohne["bewiesen"]:
        out["mit"] = _schlank(AL.solve_highs(A, c, limit, start=ohne["x"]))
    return out


def live_zulaessig(r: dict) -> bool:
    return bool(r.get("zulaessig"))


def endwert_live(r: dict, T: float):
    return M.step_value([tuple(e) for e in r["trace"]], T)


def luecke_live(r: dict, bezug: float, T: float):
    v = endwert_live(r, T)
    return None if v is None else M.luecke_prozent(v, bezug)


def mittel(werte) -> float:
    return float(np.mean(werte))
