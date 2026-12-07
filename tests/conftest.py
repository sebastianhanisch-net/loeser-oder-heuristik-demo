"""Gemeinsame Fixtures: die Mini-Überdeckung, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b).

Mini-Überdeckung (erfunden): Ziele 1 bis 6; Touren a = {1,2,3} Kosten 30, b = {4,5,6} 30, X = {2,3,4,5} 38, d = {1} 20, e = {6} 20, f = {1,6} 45.
Von Hand: 63 nichtleere Mengen, 33 zulässig, Optimum 60 mit {a, b} (eindeutig); Dualschranke y = (20, 5, 5, 5, 5, 20) summiert 60;
Gier wählt X (38/4 = 9,5), dann d, dann e: 78. LP-Optimum = Optimum, x_lp = (a, b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

NAMEN = ["a", "b", "X", "d", "e", "f"]
SPALTEN = {"a": ({1, 2, 3}, 30), "b": ({4, 5, 6}, 30), "X": ({2, 3, 4, 5}, 38), "d": ({1}, 20), "e": ({6}, 20), "f": ({1, 6}, 45)}


def mini_matrix():
    A = np.zeros((6, 6), np.float32)
    for k, name in enumerate(NAMEN):
        for i in SPALTEN[name][0]:
            A[i - 1, k] = 1.0
    c = np.array([SPALTEN[name][1] for name in NAMEN], float)
    return A, c


@pytest.fixture
def mini():
    return mini_matrix()


def sel_von(namen):
    """Auswahl als bool-Feld über die Spalten der Mini-Überdeckung."""
    return np.array([name in namen for name in NAMEN])
