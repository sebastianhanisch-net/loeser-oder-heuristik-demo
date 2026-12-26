"""Kern der Demo: die Verfahren, die auf der Überdeckungsaufgabe gegeneinander laufen (numpy und `highspy`, jede Regel eine eigene Einheit, DEMO-PLAYBOOK §1b).

Arme (jeder hat dieselbe Aufgabe und dasselbe Zeitbudget; die Hilfen sind ausgewiesen):
* A  Löser allein ohne Warmstart (HiGHS mit seinen eingebauten Heuristiken, Standard), Rückruf je verbessernder Lösung
* W  Löser allein mit Warmstart aus der Gier-Lösung (deren Zeit zählt zum Budget)
* C  Iterated Greedy (IG): zerstören und gierig ergänzen, nicht auf Literaturniveau
* D  IG für 20 % des Budgets, dann der Löser mit dieser Lösung als Warmstart (die IG-Zeit zählt zum Budget)
* E2 Matheuristik, RINS-artig: IG für 20 % des Budgets, dann LP-Relaxation, dann Teil-MIPs, in denen die Spalten fest sind, bei denen
     Inkumbent und LP-Lösung übereinstimmen; Warmstart je Teil-MIP; nach einem Misserfolg gibt ein wachsender Anteil der fixierten Spalten frei

`highspy`-Fallen (jede hat einen Test): `threads` wird in `neue_highs` auf 1 gesetzt, vor dem ersten `run()` des Prozesses und nie anders; die Grenze für
Knoten heißt `mip_max_nodes` (nicht `node_limit`); `objective_bound` ist kein Cutoff; der Rückruf (Weg 1, ein Argument) meldet bei falscher Argumentzahl
still `kSolveError`, darum wird nach jedem Lauf der Status geprüft; `setOptionValue` mit unbekanntem Namen gibt `kError` und wirft hier."""

import time

import highspy
import numpy as np
from highspy import Highs, HighsVarType, kHighsInf

from loh_measures import monotone
from loh_rng import SplitMix64
from loh_scenario import sample

TOL = 1e-6

# Heuristik-Schalter des Lösers (HiGHS 1.16.1): Name in der Demo -> Optionen, die zusammen abgeschaltet werden
HEURISTIK_SCHALTER = {
    "Feasibility Jump": ("mip_heuristic_run_feasibility_jump",),
    "RINS und RENS": ("mip_heuristic_run_rins", "mip_heuristic_run_rens"),
    "Root-Reduced-Cost": ("mip_heuristic_run_root_reduced_cost",),
}
# Vier der Schalter zusammen plus Heuristik-Aufwand 0: „alle aus“ (die zwei weiteren, standardmäßig schon aus, bleiben unberührt)
ALLE_AUS = {"mip_heuristic_effort": 0.0, **{o: False for opts in HEURISTIK_SCHALTER.values() for o in opts}}


# ---------------------------------------------------------------- Prüfer und Bewertung (unabhängig vom Verfahren)

def deckt(A: np.ndarray, x) -> bool:
    """Unabhängiger Zulässigkeitsprüfer: jede Zeile wird von mindestens einer gewählten Spalte gedeckt."""
    return bool((np.asarray(A, np.float32) @ np.asarray(x, np.float32) >= 1 - TOL).all())


def kosten(c: np.ndarray, x) -> float:
    return float(np.asarray(c, float) @ (np.asarray(x, float) > 0.5))


# ---------------------------------------------------------------- Gier und Iterated Greedy

def gier_ergaenzen(A: np.ndarray, c: np.ndarray, sel: np.ndarray, cover: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gieriges Ergänzen: solange eine Zeile frei ist, wähle die Spalte mit den kleinsten Kosten je neu gedeckter Zeile (Gleichstand: kleinerer Index).
    Gibt neue Felder zurück; die Eingaben bleiben unverändert."""
    sel = sel.copy()
    cover = cover.copy()
    frei = (cover < 1).astype(np.float32)
    while frei.any():
        gewinn = frei @ A
        gewinn[sel] = 0
        mgl = gewinn > 0
        quot = np.full(A.shape[1], np.inf)
        quot[mgl] = c[mgl] / gewinn[mgl]
        j = int(np.argmin(quot))
        sel[j] = True
        cover += A[:, j]
        frei = (cover < 1).astype(np.float32)
    return sel, cover


def ueberfluessige_entfernen(A: np.ndarray, c: np.ndarray, sel: np.ndarray, cover: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Teuerste zuerst (Gleichstand: kleinerer Index): eine Spalte fliegt raus, wenn alle ihre Zeilen noch von einer anderen gedeckt sind."""
    sel = sel.copy()
    cover = cover.copy()
    for j in sorted(np.nonzero(sel)[0], key=lambda k: -c[k]):
        zeilen = A[:, j] > 0
        if (cover[zeilen] >= 2).all():
            sel[j] = False
            cover -= A[:, j]
    return sel, cover


def gier_loesung(A: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float]:
    """Gier-Lösung (Konstruktion plus Überflüssiges streichen) und die Zeit dafür in Sekunden."""
    t0 = time.perf_counter()
    m, n = A.shape
    sel, cover = gier_ergaenzen(A, c, np.zeros(n, bool), np.zeros(m, np.float32))
    sel, cover = ueberfluessige_entfernen(A, c, sel, cover)
    return sel, time.perf_counter() - t0


def zerstoeren_und_reparieren(A: np.ndarray, c: np.ndarray, sel: np.ndarray, cover: np.ndarray, frac: float, rng: SplitMix64):
    """Ein Zug der IG: ein Anteil `frac` der gewählten Spalten (mindestens eine) fliegt zufällig raus, dann gierig ergänzen und Überflüssiges streichen."""
    aktuell = np.nonzero(sel)[0]
    k = max(1, int(round(frac * len(aktuell))))
    nsel = sel.copy()
    ncover = cover.copy()
    for i in sample(rng, len(aktuell), k):
        nsel[aktuell[i]] = False
        ncover -= A[:, aktuell[i]]
    nsel, ncover = gier_ergaenzen(A, c, nsel, ncover)
    return ueberfluessige_entfernen(A, c, nsel, ncover)


def iterated_greedy(A: np.ndarray, c: np.ndarray, limit: float, seed: int, frac: float = 0.7, x0=None, offset: float = 0.0, max_iter: int | None = None) -> dict:
    """Iterated Greedy: Start gierig (oder x0), dann Zerstören und Reparieren; angenommen wird, wenn der Wert nicht schlechter ist.
    Endet nach `limit` Sekunden oder `max_iter` Zügen (für Tests deterministisch). Spur = (Zeit + offset, Wert, Iteration, 0) je Verbesserung."""
    m, n = A.shape
    rng = SplitMix64(seed)
    t0 = time.perf_counter()
    if x0 is None:
        sel, cover = gier_ergaenzen(A, c, np.zeros(n, bool), np.zeros(m, np.float32))
        sel, cover = ueberfluessige_entfernen(A, c, sel, cover)
    else:
        sel = np.asarray(x0) > 0.5
        cover = A @ sel.astype(np.float32)
    wert = float(c[sel].sum())
    spur = [(time.perf_counter() - t0 + offset, wert, 0, 0)]
    beste = wert
    it = 0
    while time.perf_counter() - t0 < limit and (max_iter is None or it < max_iter):
        it += 1
        nsel, ncover = zerstoeren_und_reparieren(A, c, sel, cover, frac, rng)
        nwert = float(c[nsel].sum())
        if nwert <= wert:
            sel, cover, wert = nsel, ncover, nwert
            if wert < beste - 1e-9:
                beste = wert
                spur.append((time.perf_counter() - t0 + offset, beste, it, 0))
    return dict(trace=spur, obj=beste, x=sel.astype(float), iters=it, sec=time.perf_counter() - t0)


# ---------------------------------------------------------------- Löser (highspy)

def setze_option(h: Highs, name: str, wert) -> None:
    """Option setzen und prüfen: ein falscher Name (z. B. `node_limit`) gibt in highspy `kError` und bleibt sonst unbemerkt."""
    if h.setOptionValue(name, wert) != highspy.HighsStatus.kOk:
        raise ValueError(f"HiGHS kennt die Option {name!r} mit dem Wert {wert!r} nicht")


def neue_highs(A: np.ndarray, c: np.ndarray, perm_cols=None, perm_rows=None, ganzzahlig: bool = True) -> Highs:
    """Modell min c·x, A·x ≥ 1, x ∈ {0,1}. `threads` = 1 an dieser einen Stelle (vor dem ersten `run()`, nie anders); optional Spalten und Zeilen umgeordnet
    (gleichwertige Aufgabe, anderer Pfad des Lösers)."""
    m, n = A.shape
    cp = np.arange(n) if perm_cols is None else np.asarray(perm_cols)
    rp = np.arange(m) if perm_rows is None else np.asarray(perm_rows)
    h = Highs()
    setze_option(h, "output_flag", False)
    setze_option(h, "threads", 1)
    h.addVars(n, np.zeros(n), np.ones(n))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(c, float)[cp])
    if ganzzahlig:
        h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.array([HighsVarType.kInteger] * n))
    Ap = np.asarray(A)[rp][:, cp]
    for i in range(m):
        idx = np.nonzero(Ap[i])[0].astype(np.int32)
        h.addRow(1.0, kHighsInf, len(idx), idx, np.ones(len(idx)))
    return h


def solve_highs(A: np.ndarray, c: np.ndarray, limit: float, opts: dict | None = None, start=None, perm_cols=None, perm_rows=None,
                offset: float = 0.0, max_nodes: int | None = None) -> dict:
    """Ein Löserlauf (`mip_rel_gap` = 0, `random_seed` = 0, ein Faden). Ein Rückruf (Weg 1, ein Argument) meldet jede verbessernde Lösung:
    Spur = (Sekunden seit Start + offset, Zielwert, Knoten, Simplexiterationen). `start` ist eine Lösung (Warmstart).
    `max_nodes` begrenzt über `mip_max_nodes` statt über die Zeit (deterministisch, für Tests).
    Rückgabe: trace, obj, x (Spalten wie in A), bound, status, sec, nodes, iters, bewiesen, zulaessig."""
    m, n = A.shape
    h = neue_highs(A, c, perm_cols, perm_rows)
    cp = np.arange(n) if perm_cols is None else np.asarray(perm_cols)
    setze_option(h, "time_limit", float(limit))
    setze_option(h, "mip_rel_gap", 0.0)
    setze_option(h, "random_seed", 0)
    if max_nodes is not None:
        setze_option(h, "mip_max_nodes", int(max_nodes))
    for name, wert in (opts or {}).items():
        setze_option(h, name, wert)
    spur: list[tuple[float, float, int, int]] = []
    t0 = time.perf_counter()
    h.cbMipImprovingSolution.subscribe(lambda e: spur.append((time.perf_counter() - t0 + offset, float(e.data_out.objective_function_value),
                                                              int(e.data_out.mip_node_count), int(e.data_out.simplex_iteration_count))))
    if start is not None:
        sol = highspy.HighsSolution()
        sol.col_value = [float(v) for v in np.asarray(start, float)[cp]]
        h.setSolution(sol)
    h.run()
    sec = time.perf_counter() - t0
    info = h.getInfo()
    status = h.getModelStatus()
    obj, x, zul = None, None, None
    if info.primal_solution_status == 2:
        xm = np.round(np.array(h.getSolution().col_value))
        x = np.zeros(n)
        x[cp] = xm
        obj = kosten(c, x)
        zul = deckt(A, x)
    return dict(trace=spur, obj=obj, x=x, bound=float(info.mip_dual_bound), status=str(status).split(".")[-1], sec=sec, nodes=int(info.mip_node_count),
                iters=int(info.simplex_iteration_count), bewiesen=status == highspy.HighsModelStatus.kOptimal, zulaessig=zul)


def lp_relaxation(A: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float, int]:
    """LP-Relaxation (alle Spalten stetig in [0, 1]): (Lösung, Zielwert, Simplexiterationen)."""
    h = neue_highs(A, c, ganzzahlig=False)
    h.run()
    return np.array(h.getSolution().col_value), float(h.getInfo().objective_function_value), int(h.getInfo().simplex_iteration_count)


# ---------------------------------------------------------------- Matheuristik E2 (RINS-artig)

def rins_fixierung(sel: np.ndarray, x_lp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fixiere auf 1, wo Inkumbent und LP-Lösung beide 1 haben, und auf 0, wo beide 0 haben (die Fixierregel von RINS, Danna u. a., zitiert nach Berthold 2014; E2 wendet sie außerhalb des Suchbaums auf eine einzige LP-Lösung an)."""
    return sel & (x_lp > 1 - TOL), (~sel) & (x_lp < TOL)


def freigabe_waehlen(fixiert: np.ndarray, anteil: float, rng: SplitMix64) -> set:
    """Ein zufälliger Anteil der fixierten Spalten wird wieder freigegeben (Anteil r, wächst nach Misserfolgen)."""
    k = int(round(anteil * len(fixiert)))
    if anteil <= 0 or len(fixiert) == 0 or k == 0:
        return set()
    return {int(fixiert[i]) for i in sample(rng, len(fixiert), k)}


def rins_grenzen(n: int, fix1: np.ndarray, fix0: np.ndarray, frei: set) -> tuple[np.ndarray, np.ndarray]:
    """Untere und obere Schranken der Spalten für das Teil-MIP: fixierte Spalten (außer den freigegebenen) bekommen lo = hi."""
    lo, hi = np.zeros(n), np.ones(n)
    for j in np.nonzero(fix1 | fix0)[0]:
        if int(j) in frei:
            continue
        if fix1[j]:
            lo[j] = 1.0
        else:
            hi[j] = 0.0
    return lo, hi


def rins_matheuristik(A: np.ndarray, c: np.ndarray, limit: float, seed: int, x0, offset: float = 0.0, teil_limit: float = 0.3, schritt: float = 0.05,
                      lp=None, max_teil: int | None = None, teil_knoten: int | None = None) -> dict:
    """E2: LP-Relaxation (ihre Zeit zählt zum Budget), dann Teil-MIPs nach `rins_fixierung` mit Warmstart aus dem Inkumbenten, je Teil-MIP höchstens
    `teil_limit` Sekunden. Nach einem Misserfolg wächst der freigegebene Anteil r um `schritt`, nach einem Erfolg ist r = 0.
    `max_teil` und `teil_knoten` (mip_max_nodes) machen den Lauf in Tests deterministisch.
    Rückgabe: trace, obj, x, iters (Teil-MIPs), nodes, simplex, lp_sec, r_ende, verbessert."""
    m, n = A.shape
    rng = SplitMix64(seed)
    t0 = time.perf_counter()
    x_lp, _, _ = lp_relaxation(A, c) if lp is None else lp
    lp_sec = time.perf_counter() - t0
    sel = np.asarray(x0) > 0.5
    wert = float(c[sel].sum())
    spur = [(time.perf_counter() - t0 + offset, wert, 0, 0)]
    h = neue_highs(A, c)
    setze_option(h, "mip_rel_gap", 0.0)
    setze_option(h, "random_seed", 0)
    if teil_knoten is not None:
        setze_option(h, "mip_max_nodes", int(teil_knoten))
    idx = np.arange(n, dtype=np.int32)
    r = 0.0
    n_mip = nodes = simplex = verbessert = 0
    while time.perf_counter() - t0 < limit - 0.05 and (max_teil is None or n_mip < max_teil):
        fix1, fix0 = rins_fixierung(sel, x_lp)
        frei = freigabe_waehlen(np.nonzero(fix1 | fix0)[0], r, rng)
        lo, hi = rins_grenzen(n, fix1, fix0, frei)
        h.changeColsBounds(n, idx, lo, hi)
        rest = limit - (time.perf_counter() - t0)
        setze_option(h, "time_limit", float(min(teil_limit, max(0.05, rest))))
        start = highspy.HighsSolution()
        start.col_value = [float(v) for v in sel]
        h.setSolution(start)
        h.run()
        n_mip += 1
        info = h.getInfo()
        nodes += int(info.mip_node_count)
        simplex += int(info.simplex_iteration_count)
        besser = False
        if info.primal_solution_status == 2:
            x = np.round(np.array(h.getSolution().col_value)) > 0.5
            v = float(c[x].sum())
            if deckt(A, x) and v < wert - 1e-9:
                sel, wert, besser = x, v, True
                spur.append((time.perf_counter() - t0 + offset, v, n_mip, simplex))
        if besser:
            verbessert += 1
            r = 0.0
        else:
            r = min(1.0, r + schritt)
    return dict(trace=spur, obj=wert, x=sel.astype(float), iters=n_mip, nodes=nodes, simplex=simplex, lp_sec=lp_sec, r_ende=r, verbessert=verbessert)


# ---------------------------------------------------------------- die fünf Arme in einem Aufruf

def arm_lauf(arm: str, A: np.ndarray, c: np.ndarray, T: float, seed: int, perm_cols=None, perm_rows=None, abstimmung: dict | None = None) -> dict:
    """Ein Arm (A, W, C, D oder E2) mit dem Budget T Sekunden. `seed` = Zufalls-Seed der IG und der Auswahl in E2 (je Instanz und Wiederholung verschieden).
    Rückgabe: trace (nur echte Verbesserungen), obj, x, dazu die Zähleinheiten des Arms."""
    ab = {"frac": 0.7, "teil_limit": 0.3, "schritt": 0.05, **(abstimmung or {})}
    if arm == "A":
        r = solve_highs(A, c, T, perm_cols=perm_cols, perm_rows=perm_rows)
        return dict(trace=monotone(r["trace"]), obj=r["obj"], x=r["x"], bewiesen=r["bewiesen"], nodes=r["nodes"], simplex=r["iters"], sec=r["sec"], status=r["status"])
    if arm == "W":
        x_g, t_g = gier_loesung(A, c)
        wert_g = float(c[x_g].sum())
        r = solve_highs(A, c, max(0.05, T - t_g), start=x_g.astype(float), offset=t_g, perm_cols=perm_cols, perm_rows=perm_rows)
        spur = monotone([(t_g, wert_g, 0, 0)] + r["trace"])
        x = x_g.astype(float) if r["obj"] is None or wert_g <= r["obj"] else r["x"]
        return dict(trace=spur, obj=min(wert_g, r["obj"] if r["obj"] is not None else wert_g), x=x, bewiesen=r["bewiesen"], nodes=r["nodes"], simplex=r["iters"],
                    gier_sec=t_g, sec=t_g + r["sec"], status=r["status"])
    if arm == "C":
        r = iterated_greedy(A, c, T, seed, frac=ab["frac"])
        return dict(trace=monotone(r["trace"]), obj=r["obj"], x=r["x"], iters=r["iters"], sec=r["sec"])
    ig = iterated_greedy(A, c, 0.2 * T, seed, frac=ab["frac"])
    if arm == "D":
        r = solve_highs(A, c, 0.8 * T, start=ig["x"], offset=0.2 * T, perm_cols=perm_cols, perm_rows=perm_rows)
        wert = min(ig["obj"], r["obj"] if r["obj"] is not None else ig["obj"])
        x = ig["x"] if r["obj"] is None or ig["obj"] <= r["obj"] else r["x"]
        return dict(trace=monotone(ig["trace"] + r["trace"]), obj=wert, x=x, bewiesen=r["bewiesen"], nodes=r["nodes"], simplex=r["iters"], ig_iters=ig["iters"],
                    sec=0.2 * T + r["sec"], status=r["status"])
    if arm == "E2":
        r = rins_matheuristik(A, c, 0.8 * T, seed, ig["x"], offset=0.2 * T, teil_limit=ab["teil_limit"], schritt=ab["schritt"])
        return dict(trace=monotone(ig["trace"] + r["trace"]), obj=r["obj"], x=r["x"], teil_mips=r["iters"], nodes=r["nodes"], simplex=r["simplex"], lp_sec=r["lp_sec"],
                    verbessert=r["verbessert"], ig_iters=ig["iters"])
    raise ValueError(f"unbekannter Arm {arm!r}")
