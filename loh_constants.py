"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Rechenaufwand am Regler-Maximum (DEMO-PLAYBOOK §1c): Die Standardansicht liest nur eingefrorene Messungen (`loh_kurven.json`) und rechnet höchstens einen Auszug
(Wert zur Zeit t, Primalintegral, Kreuzung: je O(Ereignisse)) für 9 Läufe. Live rechnet nur, wer einen Knopf drückt: Experiment 1 höchstens 5 Arme · LIVE_BUDGET_MAX s
auf L oder M, Experiment 4 höchstens 2 Läufe · LIVE_HEUR_T s auf S, Experiment 5 höchstens 2 Läufe · LIVE_BEWEIS_LIMIT s auf L55."""

ARMS = ("A", "W", "C", "D", "E2")
ARM_NAME = {
    "A": "A Löser allein (ohne Warmstart)",
    "W": "W Löser allein mit Gier-Warmstart",
    "C": "C Iterated Greedy",
    "D": "D IG, dann Löser mit Warmstart",
    "E2": "E2 Matheuristik (RINS-artig)",
}
ARM_KURZ = {"A": "Löser allein", "W": "Löser mit Gier-Start", "C": "Iterated Greedy", "D": "Hybrid IG und Löser", "E2": "Matheuristik E2"}
GEGNER = ("C", "D", "E2", "W")

KLASSEN = ("L", "M", "S", "G")
KLASSE_TEXT = {
    "L": "L: 300 Zeilen × 3 000 Spalten, Kosten 1 bis 100",
    "M": "M: 200 × 1 000, Kosten 1 bis 3",
    "S": "S: 400 × 2 000, Kosten 1 bis 3",
    "G": "G: 1 000 × 5 000, Kosten 1 bis 100",
}
MESS_SEEDS = (41, 42, 43)
HEUR_SEEDS = (51, 52, 53, 54)
BEWEIS_SEEDS = (51, 52, 53, 54, 55)
T_FROZEN = 10.0            # Budget der eingefrorenen Kurven in Sekunden
HEUR_T = 6.0               # Budget der eingefrorenen Heuristik-Schalter-Läufe
GRENZE_PROZENT = 5.0       # „brauchbar“ = höchstens 5 % über dem Bezug
KREUZ_DT = 0.1             # Gitter der Kreuzung in Sekunden

BUDGET_MIN, BUDGET_MAX, BUDGET_DEFAULT = 2, 10, 10
LIVE_KLASSEN = ("L", "M")  # nur hier rechnet Experiment 1 live (Cloud-Grenze)
LIVE_BUDGET_MAX = 4
LIVE_HEUR_T = 3.0
LIVE_HEUR_KLASSE = "S"
LIVE_BEWEIS_SEED = 55
LIVE_BEWEIS_LIMIT = 8.0
BEWEIS_LIMIT = 25.0        # Grenze der eingefrorenen Beweisläufe in Sekunden (Erzeuger: tools/loh_make_tables.py)

FENSTER = (2, 5, 10)
BEZUG_ALLE = "Bester Wert aller Läufe der Instanz"
BEZUG_REF = "Referenzlauf des Lösers (40 s)"
BEZUGSARTEN = (BEZUG_ALLE, BEZUG_REF)
ZEITACHSEN = ("logarithmisch", "linear")
KONFIGS = ("Standard", "ohne Feasibility Jump", "ohne RINS und RENS", "ohne Root-Reduced-Cost", "alle aus")
HEUR_KLASSEN = ("S", "G")
STARTS = ("ohne Start", "Gier-Start", "Optimum als Start")
EFFORTS = (0.0, 0.05, 0.2, 0.5)

COLOR_ARM = {"A": "#1f4e79", "W": "#4c9be8", "C": "#e07b00", "D": "#9b59b6", "E2": "#2f8f5b"}
DASH_ARM = {"A": "solid", "W": "dash", "C": "solid", "D": "dot", "E2": "solid"}
COLOR_LINE = "#4c78a8"

DEFAULTS = dict(klasse="L", instanz=1, wdh=1, budget=BUDGET_DEFAULT, arm_w=True, arm_c=True, arm_d=True, arm_e2=True, zeitachse="logarithmisch",
                gegner="C", fenster=10, bezug=BEZUG_ALLE, h_klasse="S", h_konf="ohne Feasibility Jump", h_effort=0.05, b_instanz=55, b_start="Gier-Start")

PRESETS = {
    "Heuristik früh, Löser beweist (L)": dict(klasse="L", instanz=1, wdh=1, gegner="C"),
    "Anlaufzeit (G)": dict(klasse="G", instanz=1, wdh=1, gegner="C", h_klasse="G"),
    "Hilfe schadet (M)": dict(klasse="M", instanz=1, wdh=1, gegner="D"),
    "Nicht bewiesen (S)": dict(klasse="S", instanz=1, wdh=1, gegner="E2", h_klasse="S"),
}
PRESET_HELP = {
    "Heuristik früh, Löser beweist (L)": "Klasse L (3 000 Spalten): in allen eingefrorenen Läufen ist die Iterated Greedy früher höchstens 5 % über dem Bezug als der Löser allein, der Löser beweist in allen 9 Läufen bis 10 s das Optimum, und am Ende sind beide in 8 von 9 Läufen gleich. Gegner im Experiment 2: Iterated Greedy.",
    "Anlaufzeit (G)": "Klasse G (5 000 Spalten): in den ersten 0,5 bis 0,8 Sekunden (Kreuzung, Gitter 0,1 s) liegt die einfache Heuristik zeitweise vorn, der Löser allein braucht Anlaufzeit; danach ist er an jedem Gitterpunkt nicht schlechter und endet in allen 9 Läufen besser. Experiment 4 zeigt G.",
    "Hilfe schadet (M)": "Klasse M (1 000 Spalten): der Löser ist früh brauchbar; der Hybrid D hat meist das größere Primalintegral, wahrscheinlich wegen des späten Starts des Lösers nach der bezahlten IG-Phase (nicht getrennt gemessen; der Warmstart W allein hilft im Mittel). Gegner im Experiment 2: D.",
    "Nicht bewiesen (S)": "Klasse S (2 000 Spalten): der Löser beweist in keinem der 9 Läufe bis 10 s; die Matheuristik E2 endet hier häufiger besser als schlechter. Gegner im Experiment 2: E2.",
}
