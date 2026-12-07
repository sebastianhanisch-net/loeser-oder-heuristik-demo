"""app.py ruft `modul_frisch.aktualisieren(__file__)` zweimal auf: vor und nach den Importen der Hilfsmodule (Streamlit Cloud hält nach einem Update sonst alte Module)."""

import ast
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_zwei_aufrufe_um_die_hilfsimporte():
    baum = ast.parse(APP.read_text(encoding="utf-8"))
    aufrufe, hilfsimporte = [], []
    for knoten in baum.body:
        if isinstance(knoten, ast.Expr) and isinstance(knoten.value, ast.Call) and ast.unparse(knoten.value.func) == "modul_frisch.aktualisieren":
            assert ast.unparse(knoten.value.args[0]) == "__file__"
            aufrufe.append(knoten.lineno)
        elif isinstance(knoten, (ast.Import, ast.ImportFrom)):
            namen = [a.name for a in knoten.names] if isinstance(knoten, ast.Import) else [knoten.module]
            if any(n.startswith("loh_") for n in namen):
                hilfsimporte.append(knoten.lineno)
    assert len(aufrufe) == 2 and hilfsimporte
    assert aufrufe[0] < min(hilfsimporte) and max(hilfsimporte) < aufrufe[1]
