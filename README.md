# Darts-Strategie-Optimierung

Optimale Darts-Strategien mittels Monte-Carlo-Simulation und Markov Decision Process (MDP),
basierend auf:

> **Baird, G. (2020).** Optimising darts strategy using Markov decision processes
> and reinforcement learning. *Journal of the Operational Research Society*, 71:6, 1020-1037.

---

## Schnellstart

```bash
python darts_game.py
```

Das ist alles. Beim ersten Start werden automatisch:
1. die Wurf-Wahrscheinlichkeiten per Monte-Carlo-Simulation berechnet und gecacht,
2. die optimale Strategie per Value Iteration berechnet und gecacht.

Alle weiteren Starts laden die Caches und sind sofort spielbereit.

> **Optional:** Mit `python setup.py` lassen sich Caches für mehrere Skill-Level
> vorab generieren (z.B. alle vier vordefinierten Level auf einmal).

### Eingabe-Beispiele

| Eingabe | Bedeutung |
|---------|-----------|
| `T20`   | Treble 20 (60 Punkte) |
| `D16`   | Double 16 (32 Punkte) |
| `20`    | Single 20 |
| `BULL`  | Inner Bull (50 Punkte) |
| `25`    | Outer Bull (25 Punkte) |
| `0`     | Verfehlt |
| `QUIT`  | Spiel beenden |

---

## Architektur

```
config.py             Zentrale Konfiguration (alle Parameter an einer Stelle)
dartboard_config.py   Dartboard-Geometrie, Score-Berechnung, Konstanten
monte_carlo.py        Monte-Carlo-Simulation der Wurf-Wahrscheinlichkeiten
mdp_solver.py         MDP mit Value Iteration zur Strategie-Optimierung
darts_game.py         Interaktives Spiel mit Wurf-Empfehlungen
setup.py              Optionales Setup (generiert Caches für mehrere Skill-Level)
ensure_numpy.py       Automatische NumPy-Installation falls nicht vorhanden
delete_all_cache.py   Hilfsskript zum Löschen aller Cache-Dateien
```

---

## Funktionsweise

### 1. Monte-Carlo-Simulation (`monte_carlo.py`)

Für jeden Aim Point werden Würfe simuliert. Die Streuung folgt einer
bivariaten Normalverteilung mit Standardabweichung σ (Skill-Level):

```
Wurf-Position ~ N(μ = Aim Point, σ)
P(Score = s | Aim = p) ≈ Anzahl Treffer / Anzahl Simulationen
```

### 2. Markov Decision Process (`mdp_solver.py`)

**State Space:** `S = (St, t, S1)` mit:
- `St` — aktueller Score (2–250, oberhalb greift Greedy-Heuristik)
- `t` — Wurfnummer im Turn (1, 2, 3)
- `S1` — Score zu Beginn des Turns (für Bust-Reset)

**Action Space:** alle ~501 Aim Points

**Bellman-Gleichung:**
```
V(S) = min_p Σ_{S'} [V(S') + C(S')] · P(S' | S, p)
```

Value Iteration konvergiert zur optimalen Policy, die für jeden
Spielzustand den besten Aim Point bestimmt.

### 3. Bust-Regeln

Ein Bust (Zurücksetzen auf den Turn-Start-Score) tritt ein, wenn:
- der Wurf mehr Punkte erzielt als der aktuelle Score,
- genau 0 erreicht wird, aber nicht mit einem Double, oder
- Score 1 übrig bleibt (nicht per Double abschließbar).

---

## Parameter

Alle Parameter werden zentral in `config.py` konfiguriert:

| Parameter | Default | Beschreibung |
|-----------|---------|--------------|
| `N_SIMULATIONS` | 10.000 | Simulationen pro Aim Point |
| `MAX_ITERATIONS` | 8 | Value-Iteration-Durchläufe |
| `TOLERANCE` | 0.1 | Konvergenzschwelle |
| `MDP_MAX_SCORE` | 250 | Oberhalb greift Greedy-Heuristik |
| `N_WORKERS` | CPU-Kerne - 1 | Parallele Prozesse |

### Demo vs. Paper

| Aspekt | Diese Implementierung | Original-Paper |
|--------|----------------------|----------------|
| Simulationen pro Aim Point | 10.000 | 1.000.000 |
| Value Iteration | 8 Iterationen, Toleranz 0.1 | 100+, Toleranz 0.01 |
| Aim Points | ~501 (1 Linie pro Sektor) | 600+ (3 Linien pro Sektor) |
| Laufzeit (gesamt) | ca. 5 Minuten | mehrere Stunden |

Die Demo-Parameter genügen zur Veranschaulichung der Konzepte.
Für genauere Ergebnisse die Werte in `config.py` erhöhen.

---

## Cache

Das Programm speichert zwei Cache-Dateien pro Skill-Level im Ordner `cache/`:
- `probabilities_sigma_<σ>.pkl` — Wurf-Wahrscheinlichkeiten (Monte Carlo)
- `value_function_sigma_<σ>.pkl` — optimale Strategie (Value Iteration)

Beide werden automatisch beim ersten Spielstart erzeugt.
Zum Zurücksetzen: `python delete_all_cache.py` oder `rm -rf cache/`

---

## Literatur

- Baird, G. (2020). Optimising darts strategy using Markov decision processes and reinforcement learning. *JORS*, 71:6, 1020-1037.
- Kohler, D. (1982). Optimal strategies for the game of darts. *JORS*, 33:10, 871-884.
- Tibshirani, R. et al. (2011). A statistician plays darts. *JRSS-A*, 174:1, 213-226.
