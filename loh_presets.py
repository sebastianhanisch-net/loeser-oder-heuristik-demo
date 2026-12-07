"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler der Seitenleiste sind immer gezeichnet (keine ausblendbaren Regler, also kein KEPT-Muster nötig)."""

from dataclasses import dataclass

import streamlit as st

import loh_constants as C


def _bool(text) -> bool:
    return str(text).strip().lower() in ("1", "true", "ja", "wahr")


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: object
    default: object
    lo: float | None = None
    hi: float | None = None
    choices: tuple | None = None


SETTING_SPECS = {
    "w_klasse": SettingSpec("klasse", str, C.DEFAULTS["klasse"], choices=C.KLASSEN),
    "w_instanz": SettingSpec("inst", int, C.DEFAULTS["instanz"], 1, len(C.MESS_SEEDS)),
    "w_wdh": SettingSpec("wdh", int, C.DEFAULTS["wdh"], 1, 3),
    "w_budget": SettingSpec("budget", int, C.DEFAULTS["budget"], C.BUDGET_MIN, C.BUDGET_MAX),
    "w_arm_w": SettingSpec("w", _bool, C.DEFAULTS["arm_w"]),
    "w_arm_c": SettingSpec("c", _bool, C.DEFAULTS["arm_c"]),
    "w_arm_d": SettingSpec("d", _bool, C.DEFAULTS["arm_d"]),
    "w_arm_e2": SettingSpec("e2", _bool, C.DEFAULTS["arm_e2"]),
    "w_zeitachse": SettingSpec("achse", str, C.DEFAULTS["zeitachse"], choices=C.ZEITACHSEN),
    "w_gegner": SettingSpec("gegner", str, C.DEFAULTS["gegner"], choices=C.GEGNER),
    "w_fenster": SettingSpec("fenster", int, C.DEFAULTS["fenster"], choices=C.FENSTER),
    "w_bezug": SettingSpec("bezug", str, C.DEFAULTS["bezug"], choices=C.BEZUGSARTEN),
    "w_h_klasse": SettingSpec("hk", str, C.DEFAULTS["h_klasse"], choices=C.HEUR_KLASSEN),
    "w_h_konf": SettingSpec("hkonf", str, C.DEFAULTS["h_konf"], choices=C.KONFIGS),
    "w_h_effort": SettingSpec("heffort", float, C.DEFAULTS["h_effort"], choices=C.EFFORTS),
    "w_b_instanz": SettingSpec("binst", int, C.DEFAULTS["b_instanz"], choices=C.BEWEIS_SEEDS),
    "w_b_start": SettingSpec("bstart", str, C.DEFAULTS["b_start"], choices=C.STARTS),
}
PRESET_KEYS = {key[2:]: key for key in SETTING_SPECS}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzen(spec: SettingSpec, value):
    """Wert auf die Grenzen oder Auswahlen des Reglers begrenzen; None, wenn er nicht passt."""
    if spec.choices is not None:
        return value if value in spec.choices else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt (unpassende Werte bleiben beim Standard)."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = begrenzen(spec, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError):
                continue
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Alle Regler setzen: was das Preset nicht nennt, bekommt den Standardwert (sonst bliebe ein früherer Wert stehen und das Preset wäre nicht „aktiv“)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State.
    Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS, dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )
