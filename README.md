# Löser oder Heuristik? Anytime-Kurve und Primalintegral – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-loeser-oder-heuristik-demo.streamlit.app/)** (Streamlit-Workspace `sebastianhanisch-net`). **Repository:** `github.com/sebastianhanisch-net/loeser-oder-heuristik-demo`.

Stück der **Matheuristiken**-Linie in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Linie fragt, wann man eine Optimierungsaufgabe nicht einem Löser allein überlässt, sondern Heuristiken und Löser verbindet; dieses Stück ist das Schlussstück der Linie und fragt nach der **Verfahrenswahl**: Man misst nicht nur den Endwert, sondern die **Kurve „beste Lösung über die Zeit“**, ihr **Primalintegral** und die **Kreuzung**, ab der der Löser nicht mehr schlechter ist. Die anderen drei Demos der Linie heißen `fixieren-neu-loesen-demo`, `routenpool-auswahl-demo` und `spaltenkern-demo`; dieses Stück baut seinen Matheuristik-Arm selbst und importiert nichts aus ihnen. Verwandte, schon veröffentlichte Demos: [`primalheuristiken-demo`](https://sebastianhanisch-primalheuristiken-demo.streamlit.app/) (Runden, Tauchen, Feasibility Pump ohne Löser), [`alns-demo`](https://sebastianhanisch-alns-demo.streamlit.app/) (Zerstören und Reparieren am Tourenproblem) und [`mengenueberdeckung-lokalsuche-demo`](https://sebastianhanisch-mengenueberdeckung-lokalsuche-demo.streamlit.app/) (Finden gegen Beweisen auf derselben Aufgabenart).

**Alle Daten sind erfunden** (zufällig erzeugte Überdeckungsaufgaben); die Demo berät nicht, sie zeigt eine Messung.

## Warum dieses Problem

Ein Planer kennt die Lage: Aus vielen Tourenvorschlägen soll die billigste Menge gewählt werden, die jeden Kunden bedient (Anwendungsbeispiel: Set Covering, die Standardform dafür). Ein Löser (hier HiGHS über `highspy`) liefert irgendwann das Optimum und den Beweis, aber nicht sofort; eine einfache Heuristik liefert sofort etwas Brauchbares. Die Kernfrage: **Wann ist der Löser allein genug, und wann hilft eine Heuristik?** Die ehrliche Antwort hängt an der Messgröße (Endwert oder Kurve), am Zeitfenster und an der Klasse; die Demo zeigt, **wo** in dieser Messung die Heuristik früher vorn liegt, wo sie nichts holt und wo sie schadet, und was der Löser selbst schon an Heuristiken enthält.

## Modell

Set Covering: min c·x, A·x ≥ 1, x ∈ {0,1}ⁿ. Zeilen sind zu bedienende Ziele, Spalten Touren mit Kosten. Vier Klassen mit je 3 Instanzen (Zufalls-Seeds 41, 42, 43): L 300 × 3 000 (Kosten 1 bis 100), M 200 × 1 000 (Kosten 1 bis 3), S 400 × 2 000 (Kosten 1 bis 3), G 1 000 × 5 000 (Kosten 1 bis 100). Erzeuger `loh` mit SplitMix64 (jedes Feld der Matrix ist mit einer Dichte besetzt: L 0,05, M 0,02, S 0,015, G 0,01; danach deckt jede Spalte mindestens eine Zeile und jede Zeile mindestens zwei Spalten; die Kosten sind gleichverteilt ganzzahlig von 1 bis zur Obergrenze; Maße Zeilen × Spalten); jede Instanz läuft in 3 Wiederholungen (andere Reihenfolge von Zeilen und Spalten nur für den Löser, anderer Zufalls-Seed für die Heuristiken). **Die Wiederholungen sind keine neuen Stichprobenpunkte:** je Klasse zählen 3 Instanzen, 9 Läufe. Formeln stehen im 📐-Expander der App.

* **Lücke** = (Wert − Bezug) / Bezug. **Bezug** einer Instanz (Standard „bester Wert aller Läufe der Instanz“) = bester Wert, den irgendein Lauf auf ihr erreicht hat: Referenzlauf des Lösers (40 s), alle Arme, alle Wiederholungen und die Wiederholmessung; für die Instanzen S51 bis S54 und G51 bis G54 kommen die Läufe des Experiments 4 hinzu (der Löser mit abgeschalteten Heuristiken, „Schalter-Läufe“), für die Messinstanzen 41 bis 43 gehen sie nicht ein. Der Bezug enthält damit die Läufe der verglichenen Arme. In Experiment 3 gibt es als zweite Wahl den **Referenzlauf** (nur dieser eine Lauf des Lösers, 40 s) als Bezug. Wo der Löser nicht beweist, ist der Bezug eine beste bekannte Obergrenze: **die Lücke zum Bezug ist keine Optimalitätslücke.**
* **Primalintegral** (nach T. Berthold, ZIB-Report 13-17): Mittel der Primal-Gap-Funktion γ(t) über [0, T], also das Integral durch T geteilt (Werte nicht ohne Weiteres mit Literaturwerten vergleichbar); γ = 1 ohne Lösung, sonst |Bezug − Wert| / max(|Bezug|, |Wert|); Berthold setzt γ = 0, wenn beide Werte 0 sind, und γ = 1 bei verschiedenen Vorzeichen; beide Fälle kommen bei den positiven Kosten dieser Demo nicht vor; es hängt von Bezug und Fenster T ab (Experiment 3 zeigt beides).
* **Kreuzung** des Lösers gegen einen Gegner = kleinstes Gitter-t (Gitter 0,1 s bis T), ab dem der Löser an jedem Gitterpunkt nicht schlechter ist; „keine“, wenn er bei T schlechter ist. Vor 0,1 s und zwischen den Gitterpunkten wird nicht geprüft; Gleichstand zählt als nicht schlechter.
* **Zeit bis höchstens 5 %** = erste Zeit, zu der ein Lauf höchstens 5 % über dem Bezug liegt.

## Methodik

**Fünf Arme**, T = 10 s, ein Rechenfaden (`threads = 1`), `mip_rel_gap = 0`, die Zeit jeder Hilfe aus dem Budget bezahlt:

| Arm | Was er tut |
|---|---|
| **A** Löser allein (ohne Warmstart) | HiGHS mit Standardeinstellung; ein Rückruf meldet jede verbessernde Lösung, **ein** Lauf liefert die ganze Kurve |
| **W** Löser allein mit Gier-Warmstart | wie A, mit der gierigen Lösung als Startlösung (`setSolution`); deren Zeit zählt zum Budget |
| **C** Iterated Greedy (IG) | gierige Lösung, dann 70 % der gewählten Spalten zufällig entfernen, gierig ergänzen, Überflüssiges streichen, annehmen, wenn nicht schlechter; eine einfache Metaheuristik, nicht auf Literaturniveau |
| **D** Hybrid | IG für 20 % des Budgets, dann der Löser mit dieser Lösung als Warmstart |
| **E2** Matheuristik, RINS-artig | vereinfacht in Anlehnung an RINS (Unterschiede unter „Literatur“): IG für 20 % des Budgets, dann LP-Relaxation und viele Teil-MIPs: Spalten, bei denen Inkumbent und LP-Lösung übereinstimmen, sind fest, der Rest ist frei; jedes Teil-MIP startet mit dem Inkumbenten; nach einem Misserfolg gibt ein wachsender Anteil r der festen Spalten frei (r = 0 am Anfang und nach jedem Erfolg, nach einem Misserfolg + Schritt, höchstens 1; Schritt gewählt 0,05); die LP-Relaxation wird einmal vor den Teil-MIPs gelöst, jedes Teil-MIP läuft höchstens die Teil-MIP-Zeit (gewählt 0,1 s), die Schleife endet kurz vor dem Ende des Budgets |

„Löser allein“ steht immer in **zwei Zeilen** (A und W); der Löser enthält selbst Heuristiken (Experiment 4). **C und E2 beweisen nichts** (C ist eine einfache Metaheuristik, E2 die Matheuristik); der Hybrid D beweist nur, wo der Löser in ihm beweist (Spalte „bewiesen“). Ein *Teil-MIP* ist die Aufgabe mit festen Spalten, gelöst vom Löser; ein *Warmstart* ist eine dem Löser mitgegebene Startlösung.

**Abstimmung auf getrennten Zufalls-Seeds** (31, 32; je Klasse zwei Instanzen, nie auf den Messinstanzen), Kriterien im Kopf von `tools/loh_make_tables.py` festgehalten (dass sie vor den Messläufen standen, ist nicht belegt, siehe „Ehrliche Grenzen“). IG-Zerstörungsanteil, mittlere Endlücke nach 3 s: Zerstörungsanteil 0,1: 3,74 %, 0,3: 2,16 %, 0,5: 2,02 %, 0,7: 1,85 %, 0,9: 2,77 % (gewählt 0,7). Heuristik-Aufwand des Lösers (`mip_heuristic_effort`), mittleres Primalintegral nach 5 s: Heuristik-Aufwand 0,00: 0,0540, 0,05: 0,0538, 0,20: 0,0540, 0,50: 0,0550; die Unterschiede liegen unter 5 %, also bleibt der HiGHS-Standard 0,05 (es gibt keinen „abgestimmten Löser“ als eigenen Arm). E2, Teil-MIP-Zeit und Schritt, mittlere Endlücke nach 4 s:

| Teil-MIP-Zeit (s) | Schritt | mittlere Endlücke % |
|---|---|---|
| 0,1 | 0,05 | 0,00 |
| 0,1 | 0,20 | 0,05 |
| 0,3 | 0,05 | 0,00 |
| 0,3 | 0,20 | 0,22 |
| 1,0 | 0,05 | 0,22 |
| 1,0 | 0,20 | 0,22 |

Zwei Zellen liegen gleichauf bei 0,00 % (0,1 s und 0,3 s mit Schritt 0,05); gewählt wurde die erste in der Reihenfolge des Rasters, **0,1 s und Schritt 0,05**. Der Rand des Rasters (0,1 s) ist damit gemessen und nicht schlechter als 0,3 s; die Wahl zwischen beiden ist ein Gleichstand, keine Erkenntnis.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: `highspy` 1.16.1, Python 3.14.6, Windows, 16 Kerne, `threads = 1`, **auf einem Rechner mit fremder Last** (nicht gemessen), 4 Klassen, 3 Instanzen je Klasse, 36 Läufe je Arm, T = 10 s. **Wanduhr-Zeiten sind Befunde dieser Messung, keine Werte, die ein neuer Lauf wiederholt.** Die Zahlen sind in `tests/test_claims.py` mit denselben Auswertungsfunktionen wie die App aus `loh_kurven.json` nachgerechnet; das prüft die Übernahme der Zahlen, nicht die Definitionen.

**Kernbefund.** Auf diesen 12 erfundenen Instanzen (vier Klassen mit 1 000 bis 5 000 Spalten, je 3 Wiederholungen) ist der Löser allein ohne Warmstart (A) gegen die einfache Metaheuristik C im Endwert in 35 von 36 Läufen nicht schlechter (C gegen A endet mit 1 besser, 11 gleich, 24 schlechter). Die Hilfen ändern das Bild nur teilweise: Der Löser mit Gier-Warmstart (W) gegen A endet mit 6 besser, 28 gleich, 2 schlechter, der Hybrid D mit 7 besser, 27 gleich, 2 schlechter. Die RINS-artige Matheuristik E2 gegen A endet mit 14 besser, 19 gleich, 3 schlechter (13 davon auf S und G: S 6 besser, 1 gleich, 2 schlechter; G 7 besser, 1 gleich, 1 schlechter; auf L alle gleich, auf M 1 besser); E2 gegen W (beide mit Startlösung, aber W mit der Gier-Lösung nach höchstens 0,076 s, E2 mit der IG-Lösung nach 2 s und danach LP und Teil-MIPs; der Vergleich trennt die Wirkung der Hilfe nicht von der des Verfahrens) endet mit 11 besser, 23 gleich, 2 schlechter (36 Läufe). **Das gilt für diese vier Klassen, diese Fassung des Lösers, eine einfache Metaheuristik, einen auf zwei Instanzen je Klasse abgestimmten Matheuristik-Arm, 3 Instanzen je Klasse und einen belasteten Rechner; es ist keine Regel.** Heuristiken beweisen nichts: Wo E2 oder der Hybrid besser enden, ist der bessere Wert eine bessere Obergrenze als die des Lösers allein, kein Beweis (in den 7 Läufen, in denen D besser als A endet, ist D nicht bewiesen).

**Anlaufzeit (Zeit bis höchstens 5 % über dem Bezug, Median, in Klammern Minimum bis Maximum, in Sekunden, 9 Läufe je Klasse):**

| Arm | L | M | S | G |
|---|---|---|---|---|
| A Löser allein (ohne Warmstart) | 0,39 (0,38 bis 0,48) | 0,03 (0,02 bis 0,03) | 0,10 (0,08 bis 0,12) | 0,55 (0,45 bis 0,76) |
| W Löser allein mit Gier-Warmstart | 0,26 (0,00 bis 0,33) | 0,03 (0,02 bis 0,04) | 0,09 (0,07 bis 1,28) | 0,48 (0,35 bis 0,69) |
| C Iterated Greedy | 0,02 (0,00 bis 0,05) | 0,07 (0,01 bis 0,87) | 0,95 (0,29 bis 4,76) | 0,35 (0,09 bis 1,03) |
| D IG, dann Löser mit Warmstart | 0,02 (0,00 bis 0,05) | 0,06 (0,01 bis 0,69) | 0,97 (0,26 bis 2,13) | 0,36 (0,10 bis 1,06) |
| E2 Matheuristik (RINS-artig) | 0,02 (0,00 bis 0,05) | 0,06 (0,01 bis 0,76) | 0,97 (0,26 bis 2,25) | 0,37 (0,10 bis 1,15) |

* **Gegenlage, wo die Heuristik früher ist:** Nur auf L und G ist die IG im Median früher bei höchstens 5 % über dem Bezug (L 0,02 gegen 0,39 s, G 0,35 gegen 0,55 s); auf L in allen 9 Läufen, auf G in 8 von 9 Läufen (die Spannen überlappen sich). Auf M (0,03 gegen 0,07 s im Median; in 7 von 9 Läufen) und S (0,10 gegen 0,95 s im Median; in 9 von 9 Läufen) ist der Löser früher brauchbar. **Die erste Lösung des Lösers ist wertlos:** Die erste von ihm gemeldete Lösung (nach 0,006 bis 0,086 s) ist das 37- bis 2383-fache des Bezugs; höchstens 5 % über dem Bezug erreicht er im Median nach 0,03 s (M) bis 0,55 s (G).
* **Endlücke in % (Mittel / Maximum über 9 Läufe; bei A, W und D die Zahl der vom Löser bewiesenen Läufe):**

| Arm | L | M | S | G |
|---|---|---|---|---|
| A Löser allein (ohne Warmstart) | 0,00 / 0,00; bewiesen 9 von 9 | 0,25 / 2,22; bewiesen 6 von 9 | 1,30 / 2,94; bewiesen 0 von 9 | 0,33 / 0,61; bewiesen 0 von 9 |
| W Löser allein mit Gier-Warmstart | 0,00 / 0,00; bewiesen 9 von 9 | 0,00 / 0,00; bewiesen 5 von 9 | 1,46 / 2,94; bewiesen 0 von 9 | 0,27 / 0,61; bewiesen 0 von 9 |
| C Iterated Greedy | 0,14 / 1,27 | 1,92 / 4,26 | 3,24 / 4,41 | 2,40 / 2,95 |
| D IG, dann Löser mit Warmstart | 0,00 / 0,00; bewiesen 9 von 9 | 0,00 / 0,00; bewiesen 2 von 9 | 1,30 / 2,94; bewiesen 0 von 9 | 0,21 / 0,61; bewiesen 0 von 9 |
| E2 Matheuristik (RINS-artig) | 0,00 / 0,00 | 0,00 / 0,00 | 0,65 / 1,47 | 0,13 / 0,49 |

  Auf M liegen die Beweise am Rand von 10 s (Beweiszeit von A 6,1 bis 9,9 s): „bewiesen 6 von 9“ ist eine Wanduhr-Zahl, die Wiederholmessung von A beweist dort nur 1 von 9 Läufen; die Unterschiede zwischen A, W und D (6, 5 und 2 von 9) liegen innerhalb dieser Schwankung.

* **Primalintegral** (Mittel über 9 Läufe, T = 10 s, kleiner ist besser):

| Arm | L | M | S | G |
|---|---|---|---|---|
| A Löser allein (ohne Warmstart) | 0,0414 | 0,0079 | 0,0292 | 0,0615 |
| W Löser allein mit Gier-Warmstart | 0,0019 | 0,0046 | 0,0212 | 0,0121 |
| C Iterated Greedy | 0,0046 | 0,0231 | 0,0413 | 0,0340 |
| D IG, dann Löser mit Warmstart | 0,0027 | 0,0121 | 0,0269 | 0,0176 |
| E2 Matheuristik (RINS-artig) | 0,0027 | 0,0075 | 0,0199 | 0,0167 |

  Das mittlere Primalintegral von W ist je nach Klasse 1,4- bis 21,3-fach kleiner als das von A (Verhältnis der Klassenmittel; je Lauf streut es stark, auf M von 0,9 bis 18,5, dort ist W in 2 von 9 Läufen schlechter als A). **Gegenlage, wo die Hilfe schadet:** Auf M ist das Integral des Hybrids D größer als das von A (A/D = 0,65): D hat nur in 2 von 9 Läufen ein kleineres Primalintegral als A. Wahrscheinlich liegt das am späten Start des Lösers nach der bezahlten IG-Phase (20 % des Budgets, der Löser ist dort im Median schon nach 0,03 s brauchbar); das ist nicht getrennt gemessen, denn es gibt keinen Arm „D ohne Zeitverlust“. W ist auf M im Mittel besser als A. Auf L ist A/D 15,6-fach (das Verhältnis ändert sich mit dem Fenster kaum: A/D auf L: 16,2 bei T = 2 s, 15,6 bei 5 s, 15,6 bei 10 s).
* **Kreuzung** (Median, in Klammern Minimum bis Maximum, in Sekunden; „keine“ = Zahl der Läufe, in denen der Löser bei T = 10 s schlechter ist als der Gegner):

| Gegner | L | M | S | G |
|---|---|---|---|---|
| Löser allein gegen Iterated Greedy | 0,4 (0,4 bis 0,5) | 0,1 (0,1 bis 0,6) | 0,1 (0,1 bis 0,2), 1 keine | 0,6 (0,5 bis 0,8) |
| Löser allein gegen Hybrid IG und Löser | 0,4 (0,4 bis 0,5) | 0,1 (0,1 bis 0,6), 1 keine | 0,2 (0,1 bis 0,2), 2 keine | 0,6 (0,5 bis 0,8), 4 keine |
| Löser allein gegen Matheuristik E2 | 0,4 (0,4 bis 0,5) | 0,1 (0,1 bis 6,0), 1 keine | 0,2 (0,1 bis 5,1), 6 keine | 0,6 (0,5 bis 0,6), 7 keine |
| Löser allein gegen Löser mit Gier-Start | 0,4 (0,4 bis 0,5) | 0,1 (0,1 bis 1,4), 1 keine | 1,6 (0,1 bis 6,4) | 0,7 (0,6 bis 4,3), 5 keine |

  Die Kreuzung ist mit dem Gitter 0,1 s und einer einfachen IG als Gegner gemessen und **nicht vergleichbar** mit Kreuzungsmessungen anderer Löser, Gegner und Raster. Auf S und G holt der Löser allein die Matheuristik E2 in 6 bzw. 7 von 9 Läufen bis 10 s nicht ein.
* **Rangumkehr (Experiment 3):** Von 169 Armpaaren mit verschiedenem Endwert (36 Läufe, 5 Arme) ordnen Endwert und Primalintegral in 23 von 169 Armpaaren entgegengesetzt (Bezug = bester Wert aller Läufe, T = 10 s): L 1 von 4, M 0 von 30, S 4 von 64, G 18 von 71. Die Paare sind nicht unabhängig: C, D und E2 teilen die IG-Phase, und die 3 Wiederholungen einer Instanz zählen einzeln. Das Fenster ändert die Zahl: bei T = 2 s 70 von 177, bei T = 5 s 33 von 172; die Fenster 2 s und 5 s sind Ausschnitte des 10-s-Laufs, keine Läufe mit diesem Budget (D und E2 haben dort ihre IG-Phase von 2 s). Der Bezug ändert sie auch: mit dem Referenzlauf als Bezug 34 von 169 (S 15 von 64), aber 13 dieser 34 betreffen einen Arm, der den Referenzwert unterbietet (6 von 180 Arm-Läufen auf S42, S43 und G43): γ nimmt den Betrag, also gilt ein Wert unter dem Bezug als Lücke, und die Zunahme ist zum Teil ein Artefakt der Definition. Endwert und Primalintegral ordnen also nicht immer gleich; die Zahl der Umkehrungen hängt vom Fenster ab, vom Bezug hier im Wesentlichen nur über diesen Betrag.
* **Wiederholmessung des Lösers allein** (A ein zweites Mal gemessen, später in derselben Messkette und unter anderer Last; Median der Zeit bis 5 %, Sekunden; die Spalten sind erste und zweite Messung):

| Klasse | erste Messung | zweite Messung |
|---|---|---|
| L | 0,39 | 0,45 |
| M | 0,03 | 0,03 |
| S | 0,10 | 0,11 |
| G | 0,55 | 0,75 |

  Endwerte in allen 36 Läufen der Wiederholmessung gleich; Knotenzahl auf L in 9 von 9 Läufen gleich (der Beweis endet vor dem Zeitlimit: die Folge ist deterministisch, die Zeit nicht); Beweiszeit auf L im Median 1,59 gegen 2,08 s. Zeiten schwanken also **bis zum 1,4-Fachen** (G, Median der Zeit bis 5 %; je Lauf bis zum 1,43-Fachen) zwischen zwei Messungen derselben Einstellung. Die zweite Messung war auf L in jedem Lauf langsamer (Beweiszeit das 1,27- bis 1,34-Fache); das spricht für eine Verschiebung zwischen den beiden Messungen und nicht für Rauschen, ihre Ursache (möglicherweise Last, auch Takt oder Temperatur) wurde nicht gemessen. Zeiten sind darum nur innerhalb einer Messung vergleichbar. Knotengleichheit gilt nur auf L (auf M gleich in 1 von 9 Läufen, S 3, G 2; bei Abbruch am Zeitlimit hängen die Knoten an der Zeit). Auf M beweist A in der Wiederholmessung nur 1 von 9 Läufen statt 6 von 9; die Tests prüfen deshalb nie eine Laufzeit.
* **Zähleinheiten** (Mittel bzw. Median über 9 Läufe; A: Knoten und Simplexiterationen des Lösers; C: IG-Iterationen in 10 s; E2: Teil-MIPs und davon verbessernde):

| Klasse | IG-Iterationen | Knoten A | Simplexiterationen A | Teil-MIPs E2 | davon verbessernd |
|---|---|---|---|---|---|
| L | 4053 | 1 | 6985 | 38,6 | 0,3 |
| M | 8142 | 1810 | 132401 | 72,3 | 0,9 |
| S | 2667 | 201 | 74437 | 72,9 | 2,3 |
| G | 216 | 7 | 39744 | 41,4 | 3,1 |

* **Referenzläufe** (40 s, `mip_rel_gap = 0`): 6 von 12 Instanzen bewiesen (L41, L42, L43, M41, M42 und G41), jeder Wert von `scipy.optimize.milp` bestätigt. Bei den nicht bewiesenen liegt der Referenzwert bei S 15,0 bis 18,6 % über der Schranke des Lösers (bei M43, G42 und G43 unter 4 %); Bei 3 von 12 Instanzen (S42, S43, G43) liegt der Bezug unter dem Wert des 40-s-Referenzlaufs (ein Arm fand mehr als der Referenzlauf).
* **Der Löser und seine Heuristiken (Experiment 4)** (neue Instanzen S51 bis S54 und G51 bis G54, 2 Wiederholungen = 8 Läufe je Zelle, 6 s; Zeit bis 5 %: Median, Spanne der Läufe, die ankommen, Zahl der Läufe, die bis 6 s nie ankommen; Endlücke Mittel / Maximum in %; „nie“ = mindestens die Hälfte der Läufe kommt nicht an):

| Klasse | Einstellung | Median (s) | Spanne (s) | Läufe nie ≤ 5 % | Endlücke % |
|---|---|---|---|---|---|
| S | Standard | 0,14 | 0,11 bis 0,22 | 0 von 8 | 0,72 / 1,45 |
| S | ohne Feasibility Jump | nie | 3,93 bis 4,77 | 4 von 8 | 6,64 / 13,04 |
| S | ohne RINS und RENS | 0,14 | 0,11 bis 0,22 | 0 von 8 | 0,72 / 1,45 |
| S | ohne Root-Reduced-Cost | 0,13 | 0,11 bis 0,16 | 0 von 8 | 1,07 / 2,86 |
| S | alle aus | nie | 4,59 bis 4,59 | 7 von 8 | 6,45 / 10,00 |
| G | Standard | 0,67 | 0,40 bis 0,88 | 0 von 8 | 0,05 / 0,28 |
| G | ohne Feasibility Jump | 2,77 | 2,08 bis 5,74 | 0 von 8 | 1,41 / 2,07 |
| G | ohne RINS und RENS | 0,67 | 0,41 bis 0,89 | 0 von 8 | 0,10 / 0,69 |
| G | ohne Root-Reduced-Cost | 0,67 | 0,40 bis 0,90 | 0 von 8 | 0,10 / 0,28 |
| G | alle aus | nie | 4,87 bis 5,24 | 4 von 8 | 16,37 / 100,14 |

  „Alle aus“ heißt: die vier Schalter aus und der Heuristik-Aufwand 0. Ohne Feasibility Jump braucht der Löser auf G im Median die 4,1-fache Zeit (Faktor 4,1; S: die Hälfte der Läufe kommt nicht an). Wesentlich nach dem im Kopf von `tools/loh_make_tables.py` festgehaltenen Kriterium ist nur Feasibility Jump (Median mehr als doppelt so lang oder mehr als ein Viertel der Läufe ohne 5 %, wenn beim Standard weniger als ein Zehntel der Läufe ohne 5 % bleibt); RINS und RENS sowie Root-Reduced-Cost bleiben in 6 s auf S und G unter dieser Schwelle (Median der Zeit bis 5 % das 0,97- bis 1,04-Fache des Standards, die mittlere Endlücke unterscheidet sich um höchstens 0,4 Punkte vom Standard, am größten bei S ohne Root-Reduced-Cost: 1,07 gegen 0,72 %). Das heißt nicht, dass sie nichts ändern: Es gibt keinen Test, jede Zelle hat 8 Läufe, und die Schwelle ist absolut. Die Endlücke von S ohne Root-Reduced-Cost ist das 1,5-Fache des Standards, auf G liegen die Endlücken ohne RINS und RENS sowie ohne Root-Reduced-Cost bei 0,10 gegen 0,05 % (das Maximum ohne RINS und RENS bei 0,69 gegen 0,28 %); beim Standard von 0,05 % auf G würde auch 0,55 % noch unter der Schwelle liegen. Die Marke „5 % in 6 s“ liegt bei den „alle aus“-Läufen nahe der Budgetgrenze und ist Wanduhr. Dass der Löser durch seine eingebauten Heuristiken (vor allem Feasibility Jump) früh gute Lösungen liefert, ist eine **Deutung**, kein Messergebnis, und gemessen nur auf S und G, nicht auf L und M.
* **Finden und Beweisen (Experiment 5)** (neue Instanzen L51 bis L55, je 3 Wiederholungen = 15 Läufe, Grenze 25 s; alle 15 Läufe aller drei Fassungen bewiesen, nichts zensiert): Das Verhältnis w der Beweiszeit mit Start zu der ohne Start, je mit dem Band 1/s bis s, s = Streuung der Instanz (mindestens 1,1; Streuung der Beweiszeit ohne Start je Instanz (größte durch kleinste von 3 Wiederholungen): 1,10; 1,07; 1,47; 1,21; 1,08):
  * Gier-Start: im Median das 0,98-fache (0,82 bis 1,31); im Rahmen 11, länger 1, kürzer 3
  * Optimum als Start: im Median das 1,09-fache (0,82 bis 1,60); im Rahmen 10, länger 4, kürzer 1

  Der beste Wert liegt vor dem Beweis vor, im Median nach 37 % der Beweiszeit (Spanne 5 bis 67 %). Das **Beweisen** verkürzt ein Start in dieser Messung nicht erkennbar; das **Finden** (Zeit bis zum besten Wert) ist hier nicht Teil der Tabelle, aus denselben Läufen gerechnet aber mit dem Gier-Start im Median das 0,87-Fache, in 13 von 15 Läufen kürzer, in 2 länger, und die Zeit bis höchstens 5 % über dem besten Wert ist in 15 von 15 Läufen kürzer. Ein Optimum als Start verlängert das Beweisen in 4 von 15 Läufen und verkürzt es in 1; bei der gewählten Bandbreite (aus nur 3 Läufen je Instanz, die tatsächliche Streuung kann größer sein) ist das kein belastbarer Unterschied. Die App zeigt je Instanz das Verhältnis der Mediane (Beweis mit Start gegen ohne Start), diese README das Verhältnis je Lauf. Dieselbe Zahl ist je nach Streuung anders zu lesen: w = 1,25 wäre bei der Streuung 1,10 „länger“ und bei 1,47 „im Rahmen“ (beide Streuungen sind gemessen, siehe oben).

## Befunde und Korrekturen

Der Plan nannte Erwartungen aus einer Vormessung (anderer Erzeuger, anderer Rechner, andere Last). Neu gemessen; Abweichungen:

* **E2 gegen A:** Plan 12 besser, 23 gleich, 1 schlechter; gemessen 14 besser, 19 gleich, 3 schlechter (vorher 11 davon auf S und G, jetzt 13). Gegen W: Plan 9/26/1, gemessen 11/23/2. Der Positivbefund auf S und G bleibt, die Zahlen sind andere Instanzen.
* **Abstimmung:** Der Plan hatte 0,3 s Teil-MIP-Zeit am Rand des Rasters gewählt und 0,1 s nicht nachgemessen. Gemessen: 0,1 s und 0,3 s liegen gleichauf (je 0,00 % Endlücke); gewählt ist 0,1 s, weil die erste Zelle im Raster bei Gleichstand zählt. Der Punkt „Rand des Rasters“ ist damit geschlossen; der Heuristik-Aufwand bleibt beim Standard.
* **Heuristik-Schalter:** Plan: ohne Feasibility Jump S 4,84 s Median (3 von 8 nie), G 2,70 gegen 0,64 s (Faktor 4,2). Gemessen: S Median „nie“ (4 von 8 nie), G 2,77 gegen 0,67 s (Faktor 4,1). „Alle aus“: S 7 von 8 nie (wie im Plan), G 4 von 8 (wie im Plan), der größte Lauf 100,14 % statt 92 %.
* **Finden und Beweisen:** Plan: Gier-Start im Median 0,97 (0,79 bis 1,25), Optimum als Start 1,08 (0,76 bis 1,66); gemessen 0,98 (0,82 bis 1,31) und 1,09 (0,82 bis 1,60). Im Rahmen: Plan 10 und 8 von 15, gemessen 11 und 10. Anteil bis zum besten Wert: Plan 37 % (6 bis 66), gemessen 37 % (5 bis 67).
* **Rangumkehr:** Plan 31 von 254 Armpaaren (sechs Arme, einschließlich eines Platzhalter-Arms E); gemessen 23 von 169 (fünf Arme, nur Paare mit verschiedenem Endwert). M bleibt bei 0.
* **Primalintegral A/D auf L und Fenster:** Der Plan nannte 14,8-fach bei T = 10 s und eine Abhängigkeit vom Fenster (Anteil der ersten 0,45 s am Integral von A). Gemessen: 15,6-fach bei T = 10 s und **kaum eine Abhängigkeit vom Fenster** (16,2 bei 2 s, 15,6 bei 5 s, 15,6 bei 10 s). Die Fensterabhängigkeit zeigt sich stattdessen in der Rangumkehr (70, 33, 23 Armpaare).
* **Beweis auf M:** M43 wurde im 40-s-Referenzlauf nicht bewiesen (Schranke 44 gegen 45); in den 10-s-Läufen beweist A auf M in 6 von 9 Läufen, W in 5, D in 2, aber die Beweise des Lösers liegen auf M am Rand des Budgets (Beweiszeit von A 6,1 bis 9,9 s), und eine Wiederholmessung von A beweist nur 1 von 9. Der Unterschied zwischen A, W und D liegt damit innerhalb der Schwankung der Messkette (6 gegen 1 bei gleicher Einstellung); eine Wirkung der bezahlten Hilfe (bei W und D zählt sie zum Budget) ist daraus nicht belegt.
* **Im Wesentlichen bestätigt (gleiche Zählungen, Zeiten um Zehntel verschoben):** W gegen A 6/28/2; C gegen A 1/11/24; die Gegenlage auf L und G (IG früher) und M, S (Löser früher); D schadet auf M; Zeit bis 5 % für A (L 0,39, M 0,03, S 0,10, G 0,55 s gegen 0,45, 0,03, 0,11, 0,58 im Plan); die Kreuzung gegen die IG (L 0,4, M 0,1, S 0,1 mit 1 keine, G 0,6 gegen 0,5, 0,1, 0,2 mit 1 keine, 0,6 im Plan).

## Ehrliche Grenzen

* **Eine Aufgabenart:** nur Mengenüberdeckung auf erfundenen Daten; Zuordnung, Standortplanung und Routen sind nicht gemessen. „Nicht gemessen“ heißt nicht „kein Fall“.
* **3 Instanzen je Klasse (12 insgesamt), 9 Läufe je Klasse und Arm:** Wiederholungen sind keine neuen Stichprobenpunkte (die Umordnung von Zeilen und Spalten gilt nur für den Löser, also A, W und den Löser-Teil von D; C, die IG-Phase von D und E2 samt LP und Teil-MIPs sowie der Gier-Start von W rechnen auf der Ausgangsmatrix und unterscheiden sich nur im Zufalls-Seed, der Gier-Start gar nicht); es gibt keine Signifikanztests. Wenige Instanzen rechtfertigen keine Schlagzeile.
* **Eine einfache Metaheuristik:** Iterated Greedy ist nicht auf Literaturniveau; eine starke Metaheuristik (etwa eine Lagrange-Heuristik oder ein Rangkern-Verfahren) wurde nicht gegengemessen. „Heuristik schlägt Löser“ gilt in der Demo nur für diese IG und nur dort, wo es steht (Anlaufzeit auf L und G).
* **E2 ist auf zwei Instanzen je Klasse abgestimmt** (getrennte Zufalls-Seeds, ein Lauf je Zelle, Gleichstand an der Spitze) und auf je 3 Instanzen gemessen; ein anderer Aufbau kann anders abschneiden.
* **Löser und Umgebung:** HiGHS 1.16.1, ein Faden, 10 s, Windows und Python 3.14; Linux, Python 3.12, mehrere Fäden, längere Budgets und andere Löserfassungen sind nicht gemessen. Der Löser entwickelt sich (neue Primalheuristiken): Aussagen über „den Löser“ sind versionsabhängig.
* **Wanduhr auf einem belasteten Rechner:** Zeiten schwanken (Wiederholmessung bis zum 1,4-Fachen; Beweiszeit derselben Instanz bis zum 1,47-Fachen); Zählungen in Knoten und Iterationen sind stabiler. Die Last wurde nicht gemessen. Der Rückruf-Zeitstempel zählt ab `run()` (ob das Presolve eingeschlossen ist, ist nicht getrennt geprüft); der Instanzaufbau in Python ist in den Zeiten nicht enthalten. Der Aufbau des HiGHS-Modells (auf G rund 0,05 s) liegt bei A, W und D vor der Stoppuhr und zählt nicht, bei E2 (LP und Teil-MIP-Modell) zählt er; das begünstigt die Löserarme gegenüber C leicht und ändert keine hier genannte Aussage.
* **Beweise am Rand des Budgets:** Auf M liegen die Beweise des Lösers bei 6,1 bis 9,9 s; die Zahl bewiesener Läufe auf M (6, 5 und 2 von 9, Wiederholmessung von A 1 von 9) ist eine Wanduhr-Zahl und belegt keinen Unterschied zwischen den Armen.
* **„Vorab“ ist nicht belegt:** Abstimmung auf getrennten Zufalls-Seeds ist geprüft; dass die Kriterien (Kopf von `tools/loh_make_tables.py`) vor den Messläufen festgelegt wurden, ist nicht belegt, denn das Repository begann mit einem einzigen Commit, der Kriterien und Messdaten zusammen enthält.
* **Bekannte Randfälle im Code, ohne Wirkung auf die Daten** (in den eingefrorenen Messungen kommt keiner vor und keiner wurde behoben): `rangumkehr` zählt bei verschiedenem Endwert und gleichem Primalintegral je nach Reihenfolge der Arme nur in einer Richtung (das Verdikt der App ordnet dann nicht); `kreuzung` gibt 0,1 s, wenn beide Arme gar keine Lösung haben (beide gelten als nicht schlechter); der Betrag im Primalintegral bestraft Werte unter dem Bezug (relevant nur beim Bezug „Referenzlauf“, siehe Rangumkehr).
* **Nicht untersucht:** die Ursache des „alle aus“-Laufs mit 100,14 % Lücke auf G; die Ursache abweichender Treppenwerte zwischen Rückruf-Lauf und Einzellauf; `random_seed`, mehr Fäden, `mip_heuristic_effort` über 0,5.
* **Kein Optimalitätsbeweis bei Heuristiken und Matheuristiken:** Wo die App eine Lücke zeigt, ist sie die zum Bezug, nicht zur Schranke; wo der Löser nicht beweist, ist der Bezug nur eine beste bekannte Obergrenze (S: der Referenzwert liegt 15,0 bis 18,6 % über der Schranke des Lösers).
* **Live-Läufe** (Knöpfe in der App) sind Einzelläufe auf dem Rechner der Sitzung und gehen in keine Zahl dieser README ein.

## Verifikation

- **Kern gegen Handrechnung und Aufzählung:** `tests/test_algorithm.py` (Mini-Überdeckung des Plans: 63 Mengen, 33 zulässig, Optimum 60 mit {a, b}, Dualschranke 60, Gier 78, RINS-Nachbarschaft von Hand, beide Rückrufwege, `highspy`-Fallen wie falsche Argumentzahl, `node_limit`, `threads` nach `run()`), `tests/test_measures.py` (Primalintegral 0,395, konstant 90 gegen 60 gleich 1/3, Rangumkehr, Kreuzung, zweite Rechenwege).
- **Orakel:** `tests/test_oracle_loeser_oder_heuristik.py` gegen die Definition: Aufzählung aller Teilmengen (bis 14 Spalten), `scipy.optimize.milp` als zweiter Löser, Zulässigkeit auf Mengen statt auf der Matrix, Dualschranke nie über dem Optimum, Primalintegral gegen Riemann-Summe.
- **Zahlen:** `tests/test_claims.py` rechnet die Zahlen dieser README mit denselben Auswertungsfunktionen wie die App aus `loh_kurven.json` nach (das prüft die Übernahme der Zahlen, nicht die Definitionen; das Primalintegral prüft der Orakel-Test gegen eine Riemann-Summe); `tests/test_tabellen.py` und `tools/loh_make_tables.py --check` prüfen Form, Prüfsummen der Instanzen, jede gespeicherte Lösung gegen die Rohdaten, die Bezugswerte, die scipy-Bestätigung und deterministische Teile (Gier-Start, IG mit fester Zugzahl).
- **Verdikte, Randfälle, Presets, Oberfläche:** `tests/test_verdicts.py` (jede Schwelle an der Grenze, jede Zahl im Text), `tests/test_edge_cases.py` (keine Lösung, Lösung bei t = 0, genau bei T, Bezug 0, gleiche Kurven, Instanz mit einer Spalte), `tests/test_presets.py`, `tests/test_layout.py`, `tests/test_app.py` (AppTest: jeder Knopf außer den Live-Knöpfen, jeder Regler am Rand, jede Auswahl, jede Klasse mit jedem Gegner, kurze Live-Läufe), `tests/test_footer.py`, `tests/test_runtime_imports.py`, `tests/test_copies.py` (Zufallsvorlage unverändert), `tests/test_modul_frisch.py`.
- **Umfang:** Die Suite hat 230 Tests (Kern, Maße, Orakel, Zahlen, Verdikte, Randfälle, Zweige, Presets, Oberfläche); sie lief zuletzt seriell in rund 75 Sekunden (eine Messung, Wanduhr, hängt von der Last ab).
- **Keine Laufzeitschwellen:** Die Tests prüfen deterministische Einheiten (Wert, Knotenzahl mit `mip_max_nodes`, Zähler) oder die eingefrorenen Zahlen.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets, Rohdaten der Messung |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (fester Kopf, Schnellstart, fünf Experimente, Grenzen, 📐) |
| `loh_algorithm.py` | Kern: Gier, Iterated Greedy, Löser mit Rückruf, LP-Relaxation, RINS-artiger Arm, die fünf Arme |
| `loh_constants.py` | Regler-Grenzen, Namen der Arme, Farben, Presets |
| `loh_evaluation.py` | Auswertung der eingefrorenen Messungen und Verdikte (reine Funktionen) |
| `loh_layout.py` | Fester Kopf (Stylesheet) |
| `loh_live.py` | Live-Läufe auf Knopfdruck (kurz, Wanduhr) |
| `loh_measures.py` | Primalintegral, Kreuzung, Zeit bis zu einer Lücke |
| `loh_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben) |
| `loh_rng.py` | SplitMix64 (unveränderte Kopie der Vorlage) |
| `loh_scenario.py` | Erzeuger der Instanzen, Umordnung, Prüfsumme |
| `loh_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `loh_kurven.json` | eingefrorene Messungen (Erzeuger `tools/loh_make_tables.py`) |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `requirements.txt` | Laufzeit (`highspy` fest auf 1.16.1) |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy (nur als Gegenprobe in Tests) |
| `tools/loh_make_tables.py` | Erzeuger und Prüfer der eingefrorenen Messungen (`tune`, `ref`, `kurven`, `awdh`, `heur`, `beweis`, `assemble`, `--check`) |
| `tests/` | siehe Verifikation |

## Bewusst nicht umgesetzt

* Eine starke Metaheuristik (Rangkern, Lagrange-Heuristik) als weiterer Gegner; die Demo bleibt bei einer einfachen IG und sagt es.
* Löserfassungen, Fäden, Budgets über 10 s und andere Aufgabenarten (Zuordnung, Standortplanung, Routen).
* Ein „abgestimmter Löser“ als eigener Arm: Der HiGHS-Standard blieb in der Abstimmung der beste Wert innerhalb des Rauschens.
* Live-Läufe für S und G und über 4 s Budget: zu lang für die Cloud; diese Kurven sind eingefroren.
* Beratung: Die Demo sagt nicht, welches Verfahren man wählen soll; sie zeigt eine Messung.

## Literatur

* Primalintegral: T. Berthold, *Measuring the impact of primal heuristics*, ZIB-Report 13-17, Zuse-Institut Berlin, 2013 (gelesen). Die Demo teilt das Integral durch T.
* RINS: E. Danna, E. Rothberg, C. Le Pape, *Exploring relaxation induced neighborhoods to improve MIP solutions*, Mathematical Programming 102 (2005), 71–90; die Arbeit selbst ist hier nicht gelesen, zitiert wird sie nach T. Berthold, *Heuristic algorithms in global MINLP solvers*, Dissertation, TU Berlin, 2014, Kapitel 6 (gelesen). RINS hält im Suchbaum die ganzzahligen Variablen fest, die im Inkumbenten und in der LP-Lösung des Knotens gleich sind, und löst den Rest als Teil-MIP. E2 ist daran nur angelehnt: Es läuft außerhalb des Suchbaums, löst die LP-Relaxation einmal und gibt nach Misserfolgen zusätzlich einen zufälligen Anteil der festen Spalten frei.
* Löserdokumentation: HiGHS-Optionen `mip_heuristic_run_rins`, `mip_heuristic_run_rens`, `mip_heuristic_run_feasibility_jump`, `mip_heuristic_run_root_reduced_cost` (standardmäßig an), `mip_heuristic_effort` (Standard 0,05).

Die Quellen sind keine Neuheitsaussage dieser Demo; Zahlen aus der Literatur kommen hier nicht vor.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Messung neu erzeugen (mehr als eine Stunde, immer nur ein Rechenprozess, `OMP_NUM_THREADS=1`): `python tools/loh_make_tables.py tune`, dann `ref`, `kurven L` bis `kurven G`, `awdh L` bis `awdh G`, `heur`, `beweis`, `assemble`; Prüfung der Datei: `python tools/loh_make_tables.py --check`. Live-Läufe in der App zeigen sich nur auf Knopfdruck; höchstens 4 s je Arm (Experiment 1), 3 s (Experiment 4) und 8 s (Experiment 5).

Gebaut mit Streamlit, Plotly, NumPy und `highspy`.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Matheuristiken: Löser als Baustein erklärt](https://sebastianhanisch.net/konzepte-matheuristiken.html).
