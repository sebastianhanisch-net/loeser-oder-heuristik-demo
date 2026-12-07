"""Eingefrorene Messungen (`loh_kurven.json`): Form, Vollständigkeit, Prüfsummen der Instanzen, jede gespeicherte Lösung gegen die Rohdaten, Bezugswerte, scipy-Bestätigung.

Die Prüfung selbst steht im Erzeuger (`tools/loh_make_tables.py --check`); dieser Test ruft sie auf und prüft zusätzlich die Form der Datei, damit eine unvollständige oder
veraltete Datei nicht still durchgeht. Geprüft wird nichts, was von der Laufzeit abhängt."""

import importlib.util
from pathlib import Path

import pytest

import loh_constants as C
import loh_evaluation as EV

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def d():
    return EV.lade_daten()


def test_der_erzeuger_prueft_die_datei_ohne_fehler(capsys):
    spec = importlib.util.spec_from_file_location("loh_make_tables", ROOT / "tools" / "loh_make_tables.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    assert modul.stufe_check() == 0, capsys.readouterr().out


def test_form_und_vollstaendigkeit(d):
    assert len(d["kurven"]) == 36 and len(d["a_wdh"]) == 36
    for klasse in C.KLASSEN:
        for seed in C.MESS_SEEDS:
            assert sorted(r["rep"] for r in d["kurven"] if r["klasse"] == klasse and r["seed"] == seed) == [0, 1, 2]
            assert f"{klasse}{seed}" in d["bezug"] and f"{klasse}{seed}" in d["instanzen"]
    for r in d["kurven"]:
        assert set(r["arme"]) == set(C.ARMS)
    assert d["meta"]["highspy"] == "1.16.1" and d["meta"]["threads"] == 1 and d["meta"]["T"] == C.T_FROZEN


def test_heuristik_und_beweis_zellen_sind_vollstaendig(d):
    for klasse in C.HEUR_KLASSEN:
        for konf in C.KONFIGS:
            assert len([r for r in d["heuristiken"] if r["klasse"] == klasse and r["konf"] == konf]) == len(C.HEUR_SEEDS) * 2, (klasse, konf)
    for seed in C.BEWEIS_SEEDS:
        zeilen = [r for r in d["beweis"] if r["seed"] == seed]
        assert zeilen, seed
        if zeilen[0]["ref_bewiesen"]:
            assert sorted(r["rep"] for r in zeilen) == [0, 1, 2]
        else:
            assert len(zeilen) == 1 and zeilen[0]["rep"] == -1


def test_bezug_ist_nie_groesser_als_ein_gespeicherter_endwert(d):
    for r in d["kurven"]:
        for a in r["arme"].values():
            assert d["bezug"][f"{r['klasse']}{r['seed']}"] <= a["obj"] + 1e-9


def test_bewiesene_referenzen_sind_von_scipy_bestaetigt(d):
    n = 0
    for key, r in d["instanzen"].items():
        if r["ref"].get("bewiesen"):
            n += 1
            assert r["scipy"] and r["scipy"]["status"] == 0 and r["scipy"]["obj"] == r["ref"]["obj"], key
    assert n >= 1
