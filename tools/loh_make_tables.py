"""Erzeugt die eingefrorenen Messungen der Demo (`loh_kurven.json`) mit dem Kern der Demo: Kurven aller Arme, Heuristik-Schalter, Finden und Beweisen.

Aufruf aus dem Ordner der Demo (immer nur EIN Rechenprozess zur Zeit, `OMP_NUM_THREADS=1`; die Läufe sind Wanduhr-Messungen und hängen an Rechner und Last):
    tools/loh_make_tables.py tune              Abstimmen auf den Zufalls-Seeds 31 und 32 (nie auf den Messinstanzen)
    tools/loh_make_tables.py ref               Referenzläufe (Löser 40 s, mip_rel_gap = 0) der 12 Messinstanzen, bei Beweis zweiter Weg mit scipy.milp
    tools/loh_make_tables.py kurven <L|M|S|G>  die fünf Arme A, W, C, D, E2 (T = 10 s), 3 Instanzen × 3 Wiederholungen
    tools/loh_make_tables.py awdh <L|M|S|G>    Löser allein ohne Warmstart ein zweites Mal (Wiederholmessung der Anlaufzeit)
    tools/loh_make_tables.py heur              Heuristik-Schalter des Lösers (S51..S54, G51..G54, 6 s)
    tools/loh_make_tables.py beweis            Finden und Beweisen (L51..L55, ohne Start / Gier-Start / Optimum als Start)
    tools/loh_make_tables.py assemble          Rohdateien (tools/_roh/) zu `loh_kurven.json` zusammenfügen
    tools/loh_make_tables.py --check           die eingefrorene Datei prüfen: Form, Prüfsummen der Instanzen, jede Lösung gegen die Rohdaten, Bezugswerte,
                                               deterministische Teile neu rechnen (Gier-Start, IG mit fester Iterationszahl); keine Zeit, keine Löserlaufzeit

VOR dem ersten Lauf festgelegt (Entscheidungskriterien; die Ergebnisse dürfen sie nicht verschieben):
* Abstimmen (Zufalls-Seeds 31, 32, je Klasse zwei Instanzen, Bezug je Instanz = bester Wert aller Abstimmläufe dieser Instanz):
  - mip_heuristic_effort aus {0, 0,05, 0,2, 0,5}, Budget 5 s, kleinstes mittleres Primalintegral; liegt der beste Wert nicht mehr als 5 % unter dem des
    HiGHS-Standards 0,05, bleibt der Standard (Unterschiede bis 5 % gelten als Rauschen; es gibt dann keinen „abgestimmten Löser“ als eigenen Arm).
  - IG, Zerstörungsanteil aus {0,1, 0,3, 0,5, 0,7, 0,9}, Budget 3 s, kleinste mittlere Endlücke.
  - E2, Teil-MIP-Zeit aus {0,1, 0,3, 1,0} s mal Schritt aus {0,05, 0,2}, Budget 4 s (davon 0,8 s IG mit dem gewählten Anteil), kleinste mittlere Endlücke.
* Messen: Instanzen 41, 42, 43 je Klasse, Wiederholung 0 (Ausgangsreihenfolge) und 1, 2 (andere Reihenfolge der Zeilen und Spalten, anderer Zufall der IG):
  3 Instanzen × 3 Wiederholungen = 9 Läufe je Klasse und Arm; die Wiederholungen sind KEINE neuen Stichprobenpunkte. Bezug je Instanz = bester Wert über ALLE Läufe
  der Instanz (Referenz, alle Arme, alle Wiederholungen, die Wiederholmessung, alle Nachmessungen). Zeit bis ≤ 5 % = erste Zeit mit Wert ≤ 1,05 · Bezug.
* E2 „bringt etwas“ gegen den Löser allein A auf einer Klasse, wenn der Endwert in mehr Läufen besser als schlechter ist UND das mittlere Primalintegral nicht größer ist.
* Heuristik-Schalter (S51..S54, G51..G54, Wiederholung 0 und 1, 6 s): „wesentlich für den frühen Fund“, wenn die mediane Zeit bis 5 % ohne sie mehr als doppelt so lang ist
  wie beim Standard ODER mehr als ein Viertel der Läufe 5 % bis 6 s nicht erreicht (beim Standard weniger als ein Zehntel).
* Finden und Beweisen: Verhältnis w = Beweiszeit mit Start / ohne Start; „im Rahmen der Streuung“, wenn w zwischen 1/s und s liegt, mit s = größte / kleinste der drei
  Beweiszeiten ohne Start derselben Instanz (mindestens 1,1). Nicht bewiesene Läufe werden gezählt und nicht verworfen.
Der Löser läuft immer mit threads = 1, mip_rel_gap = 0 und random_seed = 0; „bewiesen“ heißt Status kOptimal bei mip_rel_gap = 0 und, wo gerechnet, gleicher Wert in scipy.milp."""

import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

import loh_algorithm as AL  # noqa: E402
import loh_measures as M  # noqa: E402
import loh_scenario as SC  # noqa: E402
from loh_rng import SplitMix64  # noqa: E402

ROH = WURZEL / "tools" / "_roh"
ENDE = WURZEL / "loh_kurven.json"
T = 10.0
KLASSEN = ("L", "M", "S", "G")
MESS_SEEDS = (41, 42, 43)
ABSTIMM_SEEDS = (31, 32)
HEUR_SEEDS = (51, 52, 53, 54)
BEWEIS_SEEDS = (51, 52, 53, 54, 55)
ARME = ("A", "W", "C", "D", "E2")
HEUR_T = 6.0
BEWEIS_LIMIT = 25.0
BEWEIS_REF = 30.0
CONF = {
    "Standard": {},
    "ohne Feasibility Jump": {"mip_heuristic_run_feasibility_jump": False},
    "ohne RINS und RENS": {"mip_heuristic_run_rins": False, "mip_heuristic_run_rens": False},
    "ohne Root-Reduced-Cost": {"mip_heuristic_run_root_reduced_cost": False},
    "alle aus": dict(AL.ALLE_AUS),
}


def melde(*teile):
    print(f"[{time.strftime('%H:%M:%S')}]", *teile, flush=True)


def spur_runden(trace):
    return [[round(float(t), 4), float(v), int(a), int(b)] for t, v, a, b in trace]


def auswahl(x):
    return None if x is None else [int(j) for j in np.nonzero(np.asarray(x) > 0.5)[0]]


def jsonl_lesen(pfad):
    if not pfad.exists():
        return []
    return [json.loads(z) for z in pfad.read_text(encoding="utf-8").splitlines() if z.strip()]


def jsonl_anhaengen(pfad, rec):
    with open(pfad, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")


def perm(klasse, seed, wdh):
    k = SC.KLASSEN[klasse]
    return SC.permutation(k.m, k.n, seed, wdh)


# ---------------------------------------------------------------- Abstimmen

def stufe_tune():
    ROH.mkdir(parents=True, exist_ok=True)
    inst = []
    for kl in KLASSEN:
        for s in ABSTIMM_SEEDS:
            A, c = SC.instanz(kl, s)
            inst.append((kl, s, A, c))
    bezug: dict[str, float] = {}

    def merke(kl, s, wert):
        bezug[f"{kl}{s}"] = min(bezug.get(f"{kl}{s}", 1e18), wert)

    effort = (0.0, 0.05, 0.2, 0.5)
    res_e = {e: [] for e in effort}
    for kl, s, A, c in inst:
        for e in effort:
            r = AL.solve_highs(A, c, 5.0, opts={"mip_heuristic_effort": e})
            res_e[e].append((kl, s, M.monotone(r["trace"]), r["obj"], r["bewiesen"]))
            merke(kl, s, r["obj"])
        melde("effort", kl, s)
    fr = (0.1, 0.3, 0.5, 0.7, 0.9)
    res_ig = {f: [] for f in fr}
    for kl, s, A, c in inst:
        for f in fr:
            r = AL.iterated_greedy(A, c, 3.0, 7, frac=f)
            res_ig[f].append((kl, s, r["obj"], r["iters"]))
            merke(kl, s, r["obj"])
        melde("ig", kl, s)
    # IG-Anteil wählen (vor dem E2-Raster, das ihn braucht)
    luecken_ig = {}
    pick_f, pv = None, 1e18
    for f in fr:
        luecken_ig[f] = float(np.mean([100 * (o - bezug[f"{kl}{s}"]) / bezug[f"{kl}{s}"] for kl, s, o, _ in res_ig[f]]))
        if luecken_ig[f] < pv - 1e-12:
            pick_f, pv = f, luecken_ig[f]
    teil = (0.1, 0.3, 1.0)
    schritte = (0.05, 0.2)
    res_e2 = {}
    for kl, s, A, c in inst:
        for tl in teil:
            for st in schritte:
                ig = AL.iterated_greedy(A, c, 0.8, 7, frac=pick_f)
                r = AL.rins_matheuristik(A, c, 3.2, 7, ig["x"], offset=0.8, teil_limit=tl, schritt=st)
                res_e2.setdefault((tl, st), []).append((kl, s, r["obj"], r["iters"], r["verbessert"]))
                merke(kl, s, r["obj"])
        melde("e2", kl, s)
    # Auswertung
    pi_e = {}
    for e in effort:
        pi_e[e] = float(np.mean([M.primal_integral(tr, bezug[f"{kl}{s}"], 5.0) for kl, s, tr, _, _ in res_e[e]]))
    best_e = min(effort, key=lambda e: pi_e[e])
    pick_e = best_e if pi_e[best_e] < 0.95 * pi_e[0.05] else 0.05
    gap_e2 = {}
    for zelle, liste in res_e2.items():
        gap_e2[zelle] = dict(luecke=float(np.mean([100 * (o - bezug[f"{kl}{s}"]) / bezug[f"{kl}{s}"] for kl, s, o, _, _ in liste])),
                             teil_mips=float(np.mean([i for *_, i, _ in liste])), verbessernd=float(np.mean([v for *_, v in liste])))
    pick_z = min(gap_e2, key=lambda z: gap_e2[z]["luecke"])
    out = dict(
        bezug=bezug, effort=dict(pi={str(e): pi_e[e] for e in effort}, gewaehlt=pick_e, bester=best_e, standard=0.05),
        ig=dict(luecke={str(f): luecken_ig[f] for f in fr}, gewaehlt=pick_f, iterationen={str(f): float(np.mean([i for *_, i in res_ig[f]])) for f in fr}),
        e2={f"{z[0]}|{z[1]}": v for z, v in gap_e2.items()}, e2_gewaehlt=dict(teil_limit=pick_z[0], schritt=pick_z[1]),
        abstimmung=dict(frac=pick_f, teil_limit=pick_z[0], schritt=pick_z[1], effort=pick_e),
        seeds=list(ABSTIMM_SEEDS), instanzen=[f"{kl}{s}" for kl, s, _, _ in inst],
    )
    (ROH / "tune.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    melde("tune fertig:", out["abstimmung"], "effort-PI", out["effort"]["pi"], "IG", out["ig"]["luecke"], "E2", {k: round(v["luecke"], 2) for k, v in out["e2"].items()})


def abstimmung():
    return json.loads((ROH / "tune.json").read_text(encoding="utf-8"))["abstimmung"]


# ---------------------------------------------------------------- Referenz

def stufe_ref():
    from scipy.optimize import Bounds, LinearConstraint, milp

    ROH.mkdir(parents=True, exist_ok=True)
    pfad = ROH / "ref.jsonl"
    fertig = {r["key"] for r in jsonl_lesen(pfad)}
    for kl in KLASSEN:
        for s in MESS_SEEDS:
            key = f"{kl}{s}"
            if key in fertig:
                continue
            A, c = SC.instanz(kl, s)
            r = AL.solve_highs(A, c, 40.0)
            rec = dict(key=key, klasse=kl, seed=s, pruefsumme=SC.pruefsumme(A, c), obj=r["obj"], bound=r["bound"], bewiesen=bool(r["bewiesen"]), sec=round(r["sec"], 2),
                       nodes=r["nodes"], simplex=r["iters"], status=r["status"], x=auswahl(r["x"]), scipy=None)
            if r["bewiesen"]:
                t = time.perf_counter()
                res = milp(c, constraints=LinearConstraint(A.astype(float), np.ones(A.shape[0]), np.inf), integrality=np.ones(A.shape[1]), bounds=Bounds(0, 1),
                           options=dict(time_limit=150.0, mip_rel_gap=0.0))
                rec["scipy"] = dict(status=int(res.status), obj=None if res.x is None else float(c @ np.round(res.x)), sec=round(time.perf_counter() - t, 2))
            jsonl_anhaengen(pfad, rec)
            melde("ref", key, rec["obj"], rec["bewiesen"], rec["sec"], rec["scipy"])


# ---------------------------------------------------------------- Kurven

def kurven_record(arm, A, c, seed, wdh, pc, pr, ab):
    r = AL.arm_lauf(arm, A, c, T, 100 * wdh + seed, perm_cols=pc, perm_rows=pr, abstimmung=ab)
    rec = dict(trace=spur_runden(r["trace"]), obj=r["obj"], x=auswahl(r["x"]))
    for k in ("bewiesen", "nodes", "simplex", "iters", "ig_iters", "teil_mips", "verbessert", "status"):
        if k in r:
            rec[k] = r[k]
    for k in ("sec", "lp_sec", "gier_sec"):
        if k in r:
            rec[k] = round(float(r[k]), 3)
    return rec


def stufe_kurven(kl, nur_a=False):
    ROH.mkdir(parents=True, exist_ok=True)
    pfad = ROH / (f"awdh_{kl}.jsonl" if nur_a else f"kurven_{kl}.jsonl")
    fertig = {(r["seed"], r["rep"]) for r in jsonl_lesen(pfad)}
    ab = abstimmung()
    arme = ("A",) if nur_a else ARME
    for s in MESS_SEEDS:
        A, c = SC.instanz(kl, s)
        for wdh in (0, 1, 2):
            if (s, wdh) in fertig:
                continue
            pc, pr = perm(kl, s, wdh)
            t0 = time.time()
            rec = dict(klasse=kl, seed=s, rep=wdh, arme={})
            for arm in arme:
                rec["arme"][arm] = kurven_record(arm, A, c, s, wdh, pc, pr, ab)
            jsonl_anhaengen(pfad, rec)
            melde(("awdh " if nur_a else "kurven "), kl, s, wdh, {a: v["obj"] for a, v in rec["arme"].items()}, f"{time.time() - t0:.0f} s")


# ---------------------------------------------------------------- Heuristik-Schalter

def stufe_heur():
    ROH.mkdir(parents=True, exist_ok=True)
    pfad = ROH / "heur.jsonl"
    fertig = {(r["klasse"], r["seed"], r["rep"], r["konf"]) for r in jsonl_lesen(pfad)}
    for kl in ("S", "G"):
        for s in HEUR_SEEDS:
            A, c = SC.instanz(kl, s)
            for wdh in (0, 1):
                pc, pr = perm(kl, s, wdh)
                for name, opts in CONF.items():
                    if (kl, s, wdh, name) in fertig:
                        continue
                    r = AL.solve_highs(A, c, HEUR_T, opts=opts, perm_cols=pc, perm_rows=pr)
                    jsonl_anhaengen(pfad, dict(klasse=kl, seed=s, rep=wdh, konf=name, obj=r["obj"], trace=spur_runden(M.monotone(r["trace"])),
                                               nodes=r["nodes"], simplex=r["iters"], x=auswahl(r["x"])))
                    melde("heur", kl, s, wdh, name, r["obj"])


# ---------------------------------------------------------------- Finden und Beweisen

def stufe_beweis():
    ROH.mkdir(parents=True, exist_ok=True)
    pfad = ROH / "beweis.jsonl"
    fertig = {(r["seed"], r["rep"]) for r in jsonl_lesen(pfad)}
    for s in BEWEIS_SEEDS:
        A, c = SC.instanz("L", s)
        if all((s, w) in fertig for w in (0, 1, 2)):
            continue
        r0 = AL.solve_highs(A, c, BEWEIS_REF)
        melde("beweis Referenz", s, r0["obj"], r0["bewiesen"], round(r0["sec"], 1))
        if not r0["bewiesen"]:
            jsonl_anhaengen(pfad, dict(seed=s, rep=-1, ref_bewiesen=False))
            continue
        x_gier, _ = AL.gier_loesung(A, c)
        for wdh in (0, 1, 2):
            if (s, wdh) in fertig:
                continue
            pc, pr = perm("L", s, wdh)
            rec = dict(seed=s, rep=wdh, ref_bewiesen=True, opt=r0["obj"], ref_sec=round(r0["sec"], 2))
            for name, start in (("ohne", None), ("gier", x_gier.astype(float)), ("opt", r0["x"])):
                r = AL.solve_highs(A, c, BEWEIS_LIMIT, start=start, perm_cols=pc, perm_rows=pr)
                t_opt = next((e[0] for e in r["trace"] if abs(e[1] - r0["obj"]) < 1e-6), None)
                rec[name] = dict(sec=round(r["sec"], 3), bewiesen=bool(r["bewiesen"]), nodes=r["nodes"], simplex=r["iters"], obj=r["obj"],
                                 t_opt=None if t_opt is None else round(float(t_opt), 4), trace=spur_runden(M.monotone(r["trace"])))
            jsonl_anhaengen(pfad, rec)
            melde("beweis", s, wdh, {n: (rec[n]["sec"], rec[n]["bewiesen"]) for n in ("ohne", "gier", "opt")})


# ---------------------------------------------------------------- Zusammenfügen und Prüfen

def bezug_berechnen(daten):
    """Bezugswert je Instanz = bester Wert über alle Läufe der Instanz (Referenz, Arme, Wiederholmessung, Heuristik-Schalter)."""
    b: dict[str, float] = {}

    def merke(key, w):
        if w is not None:
            b[key] = min(b.get(key, 1e18), float(w))

    for key, r in daten["instanzen"].items():
        merke(key, r["ref"]["obj"])
    for liste in (daten["kurven"], daten["a_wdh"]):
        for r in liste:
            for a in r["arme"].values():
                merke(f"{r['klasse']}{r['seed']}", a["obj"])
    for r in daten["heuristiken"]:
        merke(f"{r['klasse']}{r['seed']}", r["obj"])
    return b


def stufe_assemble():
    tune = json.loads((ROH / "tune.json").read_text(encoding="utf-8"))
    instanzen = {}
    for r in jsonl_lesen(ROH / "ref.jsonl"):
        instanzen[r["key"]] = dict(klasse=r["klasse"], seed=r["seed"], pruefsumme=r["pruefsumme"], ref={k: r[k] for k in ("obj", "bound", "bewiesen", "sec", "nodes", "simplex", "status", "x")},
                                   scipy=r["scipy"])
    kurven = [r for kl in KLASSEN for r in jsonl_lesen(ROH / f"kurven_{kl}.jsonl")]
    a_wdh = [r for kl in KLASSEN for r in jsonl_lesen(ROH / f"awdh_{kl}.jsonl")]
    heur = jsonl_lesen(ROH / "heur.jsonl")
    beweis = jsonl_lesen(ROH / "beweis.jsonl")
    for kl, seeds in (("S", HEUR_SEEDS), ("G", HEUR_SEEDS)):
        for s in seeds:
            A, c = SC.instanz(kl, s)
            instanzen[f"{kl}{s}"] = dict(klasse=kl, seed=s, pruefsumme=SC.pruefsumme(A, c), ref=dict(obj=None), scipy=None)
    for s in BEWEIS_SEEDS:
        A, c = SC.instanz("L", s)
        instanzen[f"L{s}"] = dict(klasse="L", seed=s, pruefsumme=SC.pruefsumme(A, c), ref=dict(obj=None), scipy=None)
    daten = dict(
        meta=dict(erzeugt=time.strftime("%Y-%m-%d"), python=platform.python_version(), system=platform.platform(), kerne=os.cpu_count(),
                  highspy=importlib.metadata.version("highspy"), numpy=np.__version__, T=T, heur_T=HEUR_T, beweis_limit=BEWEIS_LIMIT, beweis_ref=BEWEIS_REF,
                  last="nicht gemessen; während der Läufe liefen Sitzungen anderer Bearbeiter auf demselben Rechner", threads=1),
        abstimmung=tune, instanzen=instanzen, kurven=kurven, a_wdh=a_wdh, heuristiken=heur, beweis=beweis,
    )
    daten["bezug"] = bezug_berechnen(daten)
    ENDE.write_text(json.dumps(daten, separators=(",", ":")), encoding="utf-8", newline="\n")
    melde("assembliert:", len(kurven), "Kurvensätze,", len(a_wdh), "Wiederholmessungen,", len(heur), "Schalterläufe,", len(beweis), "Beweiszeilen;", round(ENDE.stat().st_size / 1024), "KB")


def stufe_check():
    d = json.loads(ENDE.read_text(encoding="utf-8"))
    fehler = []
    pruefungen = 0

    def ok(bed, text):
        nonlocal pruefungen
        pruefungen += 1
        if not bed:
            fehler.append(text)

    ok(len(d["kurven"]) == 36 and len(d["a_wdh"]) == 36, "36 Kurvensätze und 36 Wiederholmessungen")
    cache = {}
    for key, r in d["instanzen"].items():
        A, c = SC.instanz(r["klasse"], r["seed"])
        cache[key] = (A, c)
        ok(SC.pruefsumme(A, c) == r["pruefsumme"], f"Prüfsumme {key}")
    bezug = bezug_berechnen(d)
    ok(bezug == d["bezug"], "Bezugswerte neu berechnet")
    for liste in (d["kurven"], d["a_wdh"]):
        for r in liste:
            A, c = cache[f"{r['klasse']}{r['seed']}"]
            for arm, a in r["arme"].items():
                x = np.zeros(A.shape[1])
                x[a["x"]] = 1.0
                ok(AL.deckt(A, x) and abs(AL.kosten(c, x) - a["obj"]) < 1e-9, f"Lösung {r['klasse']}{r['seed']} {r['rep']} {arm}")
                werte = [e[1] for e in a["trace"]]
                ok(werte == sorted(werte, reverse=True) and (not werte or abs(werte[-1] - a["obj"]) < 1e-9), f"Kurve fallend und endet im Endwert: {arm}")
    for r in d["heuristiken"]:
        A, c = cache[f"{r['klasse']}{r['seed']}"]
        x = np.zeros(A.shape[1])
        x[r["x"]] = 1.0
        ok(AL.deckt(A, x) and abs(AL.kosten(c, x) - r["obj"]) < 1e-9, f"Schalterlauf {r['klasse']}{r['seed']} {r['konf']}")
    for key, r in d["instanzen"].items():
        if r["ref"].get("x") is not None:
            A, c = cache[key]
            x = np.zeros(A.shape[1])
            x[r["ref"]["x"]] = 1.0
            ok(AL.deckt(A, x) and abs(AL.kosten(c, x) - r["ref"]["obj"]) < 1e-9, f"Referenzlösung {key}")
            if r["ref"]["bewiesen"]:
                ok(r["scipy"] is not None and r["scipy"]["obj"] == r["ref"]["obj"], f"scipy bestätigt {key}")
    # deterministische Teile: Gier-Start und IG mit fester Iterationszahl auf den kleinsten Instanzen neu rechnen (gleiches Ergebnis auf jeder Plattform)
    for key in ("M41", "M42", "M43"):
        A, c = cache[key]
        x1, _ = AL.gier_loesung(A, c)
        x2, _ = AL.gier_loesung(A, c)
        ok((x1 == x2).all() and AL.deckt(A, x1), f"Gier-Start deterministisch {key}")
        i1 = AL.iterated_greedy(A, c, 60.0, 141, frac=0.7, max_iter=60)
        i2 = AL.iterated_greedy(A, c, 60.0, 141, frac=0.7, max_iter=60)
        ok(i1["obj"] == i2["obj"] and (i1["x"] == i2["x"]).all() and i1["obj"] <= AL.kosten(c, x1), f"IG mit 60 Zügen deterministisch und nie schlechter {key}")
    print(f"GESAMT: {pruefungen} Prüfungen, {len(fehler)} Fehler")
    for f in fehler:
        print("FEHLER:", f)
    return 0 if not fehler else 1


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    st = sys.argv[1]
    if st == "--check":
        return stufe_check()
    if st == "tune":
        stufe_tune()
    elif st == "ref":
        stufe_ref()
    elif st == "kurven":
        stufe_kurven(sys.argv[2])
    elif st == "awdh":
        stufe_kurven(sys.argv[2], nur_a=True)
    elif st == "heur":
        stufe_heur()
    elif st == "beweis":
        stufe_beweis()
    elif st == "assemble":
        stufe_assemble()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
