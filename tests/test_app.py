"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])

# ---------------------------------------------------------------------------------------------------------------------------------------------
# Ergänzungen dieser Demo (der Anfang der Datei bleibt die Vorlage): Auswahlregler, Klassen mit Gegnern, Verdikte, kurze Live-Läufe.
# Die Live-Knöpfe (🔴) rechnen Sekunden; der Klick-Test der Vorlage drückt sie auf der Standardansicht ebenfalls.

import pytest  # noqa: E402

import loh_constants as C  # noqa: E402
import loh_presets as P  # noqa: E402


def _regler(at, key):
    for art in ("slider", "select_slider", "selectbox", "radio", "checkbox"):
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_app_shows_the_core_question_and_all_experiments():
    at = _fresh_app()
    texte = " ".join(e.value for e in at.subheader) + " ".join(e.value for e in at.markdown)
    for i in range(1, 6):
        assert f"Experiment {i}" in texte
    assert "Kernfrage" in texte and "Wo die Annahmen enden" in texte and any("Mathematische Formulierung" in e.label for e in at.expander)
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("state_key", [k for k, s in P.SETTING_SPECS.items() if s.choices is not None])
def test_every_choice_of_every_choice_widget_does_not_raise(state_key):
    for wert in P.SETTING_SPECS[state_key].choices:
        at = _fresh_app()
        _regler(at, state_key).set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (state_key, wert, [str(e) for e in at.exception])


def test_every_arm_checkbox_off_and_on_does_not_raise():
    for key in ("w_arm_w", "w_arm_c", "w_arm_d", "w_arm_e2"):
        at = _fresh_app()
        _regler(at, key).set_value(False).run(timeout=TIMEOUT)
        assert not at.exception, (key, [str(e) for e in at.exception])


@pytest.mark.parametrize("klasse", C.KLASSEN)
@pytest.mark.parametrize("gegner", C.GEGNER)
def test_every_class_with_every_opponent_shows_a_verdict(klasse, gegner):
    at = _fresh_app()
    _regler(at, "w_klasse").set_value(klasse)
    _regler(at, "w_gegner").set_value(gegner)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    meldungen = [m.value for m in list(at.info) + list(at.success) + list(at.warning)]
    assert any("Klasse " + klasse in m for m in meldungen), "Kernfrage-Verdikt fehlt"
    assert any("Kreuzung" in m or "Ab " in m or "holt der Löser allein" in m or "von Anfang an" in m for m in meldungen), "Kreuzungs-Verdikt fehlt"


def test_live_curves_run_with_the_smallest_budget_and_deliver_feasible_solutions():
    at = _fresh_app()
    _regler(at, "w_budget").set_value(C.BUDGET_MIN)
    for key in ("w_arm_w", "w_arm_d", "w_arm_e2"):
        _regler(at, key).set_value(False)
    at.run(timeout=TIMEOUT)
    knopf = next(b for b in at.button if b.key == "live_kurven")
    knopf.click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("Live-Lauf" in c.value for c in at.caption)


def test_live_heuristics_and_proof_buttons_run_without_error():
    at = _fresh_app()
    at.button(key="live_heur").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any(m.value.startswith("Live, ein Lauf je Zelle") for m in list(at.info) + list(at.warning) + list(at.success))


def test_live_proof_button_runs_without_error():
    at = _fresh_app()
    at.button(key="live_beweis").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
