"""Kopier-Test: `loh_rng.py` ist die unveränderte Zufallsvorlage des Website-Repos (SplitMix64, exakte Funktionen). Eine Korrektur gehört in die Vorlage und wird neu kopiert.

Fehlt das Website-Repo (CI), prüft die gespeicherte Prüfsumme der Vorlage (Stand der Kopie) dasselbe."""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
PRUEFSUMME = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def _lf(pfad: Path) -> bytes:
    """Bytes ohne CRLF (ein Checkout unter Windows darf die Zeilenenden ändern)."""
    return pfad.read_bytes().replace(b"\r\n", b"\n")


def test_zufallsvorlage_ist_bytegleich_falls_vorhanden():
    if not VORLAGE.exists():
        pytest.skip("Vorlage nicht vorhanden (CI ohne das Website-Repo)")
    assert _lf(ROOT / "loh_rng.py") == _lf(VORLAGE)


def test_kopie_hat_die_gespeicherte_pruefsumme():
    assert hashlib.sha256(_lf(ROOT / "loh_rng.py")).hexdigest() == PRUEFSUMME
