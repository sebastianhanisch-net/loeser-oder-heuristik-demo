"""Szenario: erfundene Überdeckungsaufgaben (Set Covering) in vier Größenklassen. Alle Daten sind erfunden.

Aufgabe: min c·x, A·x ≥ 1, x binär. Zeilen sind zu bedienende Ziele, Spalten Touren mit Kosten (ganzzahlig, 1 bis `cmax`).
Zufall nur über SplitMix64 (`loh_rng.SplitMix64`, plattformfest), nie `hash()` oder `random`. Die Besetzung der Matrix kommt aus einem Block
(vektorisierte Zählerfassung des Stroms, geprüft gegen die Schleifenfassung in tests/test_algorithm.py), der Rest aus dem fortlaufenden Strom."""

import hashlib
from dataclasses import dataclass

import numpy as np

from loh_rng import MASK, SplitMix64

GAMMA = 0x9E3779B97F4A7C15


@dataclass(frozen=True)
class Klasse:
    """Eine Größenklasse. Gleicher Name heißt gleiche Parameter, nicht gleiche Instanzen (Instanzen sind gleich, wenn Erzeuger und Zufalls-Seed gleich sind)."""

    kurz: str
    name: str
    m: int          # Zeilen
    n: int          # Spalten
    dichte: float
    cmax: int       # Kosten 1 bis cmax


KLASSEN = {
    "L": Klasse("L", "ue_300x3000_k100", 300, 3000, 0.05, 100),
    "M": Klasse("M", "ue_200x1000_k3", 200, 1000, 0.02, 3),
    "S": Klasse("S", "ue_400x2000_k3", 400, 2000, 0.015, 3),
    "G": Klasse("G", "ue_1000x5000_k100", 1000, 5000, 0.01, 100),
}
ERZEUGER = "loh"


def sm64_block(seed: int, count: int) -> np.ndarray:
    """Die ersten `count` Ausgaben von SplitMix64(seed) als uint64-Feld: Zählerfassung, gleicher Bitstrom wie die Schleife."""
    k = np.arange(1, count + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK) + k * np.uint64(GAMMA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def sample(rng: SplitMix64, n: int, k: int) -> list[int]:
    """k verschiedene Zahlen aus 0..n-1 (Teilmischen nach Fisher-Yates), Reihenfolge wie gezogen."""
    idx = list(range(n))
    for i in range(k):
        j = i + rng.below(n - i)
        idx[i], idx[j] = idx[j], idx[i]
    return idx[:k]


def gen_sc(m: int, n: int, dichte: float, cmax: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Zufällige gewichtete Überdeckung: jedes Feld mit Wahrscheinlichkeit `dichte` besetzt; danach deckt jede Spalte mindestens eine Zeile
    und jede Zeile mindestens zwei Spalten (Nachbesserung aus dem fortlaufenden Strom); Kosten 1..cmax aus demselben Strom.
    Rückgabe (A als float32-Matrix m x n, c als float-Vektor)."""
    u = sm64_block(seed, m * n)
    p = (u >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    A = (p < dichte).reshape(m, n)
    s = SplitMix64(seed ^ 0x5DEECE66D)
    for j in range(n):
        if not A[:, j].any():
            A[s.below(m), j] = True
    for i in range(m):
        while A[i].sum() < 2:
            A[i, s.below(n)] = True
    c = np.array([1 + s.below(cmax) for _ in range(n)], dtype=float)
    return A.astype(np.float32), c


def instanz(klasse: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    k = KLASSEN[klasse]
    return gen_sc(k.m, k.n, k.dichte, k.cmax, seed)


def permutation(m: int, n: int, seed: int, wdh: int):
    """Wiederholung = dieselbe Instanz mit anderer Reihenfolge der Zeilen und Spalten (kein neuer Stichprobenpunkt).
    Wiederholung 0 ist die Ausgangsreihenfolge (Rückgabe None, None); sonst (Spaltenordnung, Zeilenordnung)."""
    if wdh == 0:
        return None, None
    s = SplitMix64(seed * 7919 + wdh)
    pc = sample(s, n, n)
    pr = sample(s, m, m)
    return pc, pr


def pruefsumme(A: np.ndarray, c: np.ndarray) -> str:
    """Prüfsumme einer Instanz (SHA-256 über die gepackte Matrix und die ganzzahligen Kosten, 16 Hexstellen): hält die eingefrorenen Daten an ihre Instanz."""
    roh = np.packbits(np.asarray(A) > 0).tobytes() + np.asarray(c).astype(np.int64).tobytes()
    return hashlib.sha256(roh).hexdigest()[:16]
