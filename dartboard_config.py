"""
Dartboard Konfiguration basierend auf dem Paper
Alle Maße in Millimeter
"""

import numpy as np
from pathlib import Path

# Cache-Verzeichnis relativ zum Projektordner
CACHE_DIR = Path(__file__).parent / "cache"


def get_cache_path(sigma, prefix="probabilities"):
    """Gibt den Pfad zur Cache-Datei für ein bestimmtes Sigma zurück."""
    return str(CACHE_DIR / f"{prefix}_sigma_{sigma}.pkl")

# Dartboard Dimensionen (in mm)
INNER_BULL_RADIUS = 6.35
OUTER_BULL_RADIUS = 15.9
INNER_SINGLE_START = 15.9
INNER_SINGLE_END = 99
TREBLE_START = 99
TREBLE_END = 107
OUTER_SINGLE_START = 107
OUTER_SINGLE_END = 162
DOUBLE_START = 162
DOUBLE_END = 170

# Sektoren im Uhrzeigersinn von 12 Uhr (0°)
SECTORS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]

# Winkel für jeden Sektor (Mittelpunkt)
# Sektor 20 ist bei 0° (12 Uhr Position)
SECTOR_ANGLES = {}
for i, sector in enumerate(SECTORS):
    angle = i * 18  # Jeder Sektor ist 18° breit
    SECTOR_ANGLES[sector] = angle

# Radiale Distanzen für Aim Points (aus dem Paper, in mm)
# Mittelpunkte der Ringe werden aus den Board-Dimensionen abgeleitet
RADIAL_DISTANCES = {
    'outer_bull': [(INNER_BULL_RADIUS + OUTER_BULL_RADIUS) / 2],
    'inner':   [16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96],
    'treble':  [(TREBLE_START + TREBLE_END) / 2],
    'outer':   [108, 116, 124, 132, 140, 148, 156],
    'double':  [(DOUBLE_START + DOUBLE_END) / 2],
    'outside': [175, 185, 195, 5000],  # 5000 = absichtlicher Fehlwurf
}

def get_scores_from_positions(xs, ys):
    """
    Berechnet Scores für Arrays von Positionen.

    Args:
        xs, ys: NumPy Arrays mit Koordinaten in mm

    Returns:
        np.ndarray: Array mit Scores
    """
    r = np.sqrt(xs**2 + ys**2)
    angles = (np.degrees(np.arctan2(xs, ys)) + 360) % 360

    scores = np.zeros(len(xs), dtype=int)

    # Inner Bull
    scores[r <= INNER_BULL_RADIUS] = 50

    # Outer Bull
    mask_ob = (r > INNER_BULL_RADIUS) & (r <= OUTER_BULL_RADIUS)
    scores[mask_ob] = 25

    # Sektor-Bereich: alles zwischen Outer Bull und Double End
    mask_sectors = (r > OUTER_BULL_RADIUS) & (r <= DOUBLE_END)

    if np.any(mask_sectors):
        # Sektor-Index aus Winkel berechnen: jeder Sektor 18° breit
        sector_indices = ((angles[mask_sectors] + 9) / 18).astype(int) % 20
        sectors_array = np.array(SECTORS)
        sector_values = sectors_array[sector_indices]

        # Multiplikator basierend auf Ring bestimmen
        r_sect = r[mask_sectors]
        multipliers = np.zeros(len(r_sect), dtype=int)
        multipliers[(r_sect > INNER_SINGLE_START) & (r_sect < INNER_SINGLE_END)] = 1
        multipliers[(r_sect >= TREBLE_START) & (r_sect <= TREBLE_END)] = 3
        multipliers[(r_sect > OUTER_SINGLE_START) & (r_sect < OUTER_SINGLE_END)] = 1
        multipliers[(r_sect >= DOUBLE_START) & (r_sect <= DOUBLE_END)] = 2

        scores[mask_sectors] = sector_values * multipliers

    return scores


def is_double_vectorized(xs, ys):
    """
    Prüft ob Positionen im Double-Ring oder Inner Bull liegen.

    Args:
        xs, ys: NumPy Arrays mit Koordinaten in mm

    Returns:
        np.ndarray: Boolean Array
    """
    r = np.sqrt(xs**2 + ys**2)
    return (r <= INNER_BULL_RADIUS) | ((r >= DOUBLE_START) & (r <= DOUBLE_END))
