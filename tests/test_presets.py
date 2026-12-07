"""Presets: Vollständigkeit, gültige Werte, erstes Preset = Standardeinstellungen, Permalink-Begrenzung."""

import pytest

import loh_constants as C
import loh_presets as P


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_for_their_widgets():
    for name, preset in C.PRESETS.items():
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert P.begrenzen(spec, wert) == wert, (name, key, wert)


def test_default_values_are_valid_for_their_widgets():
    for state_key, spec in P.SETTING_SPECS.items():
        assert P.begrenzen(spec, spec.default) == spec.default, state_key


def test_first_preset_equals_the_default_settings():
    erstes = next(iter(C.PRESETS.values()))
    for key, state_key in P.PRESET_KEYS.items():
        assert erstes.get(key, P.SETTING_SPECS[state_key].default) == P.SETTING_SPECS[state_key].default, key


def test_every_preset_differs_from_every_other_preset():
    namen = list(C.PRESETS)
    voll = [{k: C.PRESETS[n].get(k, P.SETTING_SPECS[s].default) for k, s in P.PRESET_KEYS.items()} for n in namen]
    for i in range(len(voll)):
        for j in range(i + 1, len(voll)):
            assert voll[i] != voll[j], (namen[i], namen[j])


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_budget_and_live_limits_are_consistent():
    assert C.BUDGET_MIN <= C.LIVE_BUDGET_MAX <= C.BUDGET_MAX and C.BUDGET_MIN <= C.BUDGET_DEFAULT <= C.BUDGET_MAX
    assert set(C.LIVE_KLASSEN) <= set(C.KLASSEN) and C.LIVE_HEUR_KLASSE in C.HEUR_KLASSEN and C.LIVE_BEWEIS_SEED in C.BEWEIS_SEEDS
    assert set(C.FENSTER) <= {2, 5, 10} and max(C.FENSTER) == C.T_FROZEN


@pytest.mark.parametrize("state_key,wert,erwartet", [("w_budget", 99, C.BUDGET_MAX), ("w_budget", -3, C.BUDGET_MIN), ("w_klasse", "X", None), ("w_instanz", 0, 1),
                                                     ("w_instanz", 9, len(C.MESS_SEEDS)), ("w_h_effort", 0.3, None)])
def test_permalink_values_are_clamped_or_rejected(state_key, wert, erwartet):
    assert P.begrenzen(P.SETTING_SPECS[state_key], wert) == erwartet


def test_url_params_are_unique():
    params = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(params) == len(set(params))
