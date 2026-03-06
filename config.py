"""
Zentrale Konfiguration für die Darts-Strategie-Optimierung.

Alle Simulationsparameter, Spielregeln und Solver-Einstellungen
werden hier definiert. Änderungen hier wirken sich auf das gesamte
Programm aus (setup.py, darts_game.py, mdp_solver.py).
"""

import os

# ---------------------------------------------------------------------------
# Spielparameter
# ---------------------------------------------------------------------------

# Start-Score eines 501-Spiels (Standard: 501)
STARTING_SCORE = 501

# ---------------------------------------------------------------------------
# Monte Carlo Simulation
# ---------------------------------------------------------------------------

# Anzahl Simulationen pro Aim Point.
# Höher = genauere Wahrscheinlichkeiten, aber längere Setup-Dauer.
# 10_000 ist ein guter Kompromiss für Demo-Zwecke (~2-3 Min. pro Sigma).
N_SIMULATIONS = 100_000

# ---------------------------------------------------------------------------
# MDP / Value Iteration
# ---------------------------------------------------------------------------

# Bis zu diesem Score berechnet das MDP optimale Aim Points (inkl. Checkout).
# Oberhalb greift die Greedy-Heuristik (maximiere erwarteten Score pro Wurf).
MDP_MAX_SCORE = 250

# Maximale Anzahl Value-Iteration-Durchläufe.
# 8 liefert gute Ergebnisse; mehr Iterationen verbessern die Policy kaum noch.
MAX_ITERATIONS = 50

# Konvergenzschwelle: Iteration stoppt früher, wenn alle Wert-Änderungen
# kleiner als TOLERANCE sind.
TOLERANCE = 0.1

# ---------------------------------------------------------------------------
# Parallelisierung
# ---------------------------------------------------------------------------

# Anzahl paralleler Worker-Prozesse für MC-Simulation und Value Iteration.
# Default: alle Kerne minus 1 (einen für den Main-Prozess freilassen).
# Auf 1 setzen, um Multiprocessing zu deaktivieren.
N_WORKERS = max(1, os.cpu_count() - 1)

# ---------------------------------------------------------------------------
# Skill-Level Definitionen
# ---------------------------------------------------------------------------

# Vordefinierte Spieler-Level: (sigma_mm, Beschreibung)
SKILL_LEVELS = [
    (12.5, "Profi          (σ = 12.5 mm) → Greedy empfiehlt T20"),
    (20.0, "Fortgeschritten (σ = 20 mm)  → Greedy empfiehlt T20 oder T19"),
    (30.0, "Amateur        (σ = 30 mm)   → Greedy empfiehlt T19 oder Bull"),
    (40.0, "Anfänger       (σ = 40 mm)   → Greedy empfiehlt Bull"),
]
