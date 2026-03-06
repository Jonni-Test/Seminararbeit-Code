"""
Monte Carlo Simulation für Dart-Würfe
Berechnet Wahrscheinlichkeiten für verschiedene Scores bei gegebenen Aim Points
"""

import numpy as np
import pickle
from collections import Counter
from pathlib import Path
from multiprocessing import Pool
import config
from dartboard_config import (
    SECTORS, SECTOR_ANGLES, RADIAL_DISTANCES,
    get_scores_from_positions, is_double_vectorized, get_cache_path,
)


def _simulate_aim_point_worker(args):
    """
    Worker-Funktion für parallele MC-Simulation eines einzelnen Aim Points.
    Muss auf Modul-Ebene stehen, damit multiprocessing sie pickling kann.
    """
    aim_x, aim_y, label, sigma, n_simulations, seed = args
    rng = np.random.RandomState(seed)
    actual_x = rng.normal(aim_x, sigma, n_simulations)
    actual_y = rng.normal(aim_y, sigma, n_simulations)
    scores = get_scores_from_positions(actual_x, actual_y)
    doubles = is_double_vectorized(actual_x, actual_y)
    score_counts = Counter(scores.tolist())
    score_probs = {}
    double_info = {}
    for score, count in score_counts.items():
        score_probs[score] = count / n_simulations
        mask = scores == score
        double_info[score] = int(np.sum(doubles[mask])) / count
    return (aim_x, aim_y), label, score_probs, double_info

class AimPointGenerator:
    """Generiert Aim Points für das Dartboard"""
    
    def __init__(self):
        self.aim_points = []
        self._generate_aim_points()
    
    def _generate_aim_points(self):
        """Generiert vereinfachte Aim Points (nur eine Linie pro Sektor)"""
        points = []

        # Bull (zentral, keine sektorabhängigkeit)
        # Nur ein Aim Point im Zentrum (0,0) - Inner Bull und Outer Bull
        # haben denselben Zielpunkt, die Streuung (sigma) bestimmt ob
        # IB oder OB getroffen wird.
        points.append((0, 0, 0, 'BULL'))

        # Für jeden Sektor: nur die Mittellinie
        for sector in SECTORS:
            angle_deg = SECTOR_ANGLES[sector]
            angle_rad = np.radians(angle_deg)

            # Outer Bull (sektorabhängig: Streufehler biased Richtung Sektor)
            for dist in RADIAL_DISTANCES['outer_bull']:
                x = dist * np.sin(angle_rad)
                y = dist * np.cos(angle_rad)
                points.append((x, y, dist, f'OB{sector}'))

            # Inner Single
            for dist in RADIAL_DISTANCES['inner']:
                x = dist * np.sin(angle_rad)
                y = dist * np.cos(angle_rad)
                points.append((x, y, dist, f'I{sector}'))

            # Treble
            for dist in RADIAL_DISTANCES['treble']:
                x = dist * np.sin(angle_rad)
                y = dist * np.cos(angle_rad)
                points.append((x, y, dist, f'T{sector}'))

            # Outer Single
            for dist in RADIAL_DISTANCES['outer']:
                x = dist * np.sin(angle_rad)
                y = dist * np.cos(angle_rad)
                points.append((x, y, dist, f'O{sector}'))

            # Double
            for dist in RADIAL_DISTANCES['double']:
                x = dist * np.sin(angle_rad)
                y = dist * np.cos(angle_rad)
                points.append((x, y, dist, f'D{sector}'))

            # Outside: absichtlich daneben zielen (Score = 0)
            # Strategisch relevant z.B. bei Score 3, Wurf 1:
            # Scoring riskiert Bust, gezieltes Verfehlen sichert den Turn.
            for dist in RADIAL_DISTANCES['outside']:
                x = dist * np.sin(angle_rad)
                y = dist * np.cos(angle_rad)
                points.append((x, y, dist, f'X{sector}'))

        self.aim_points = points
        print(f"Generierte {len(points)} Aim Points (vereinfacht)")
    
    def get_aim_points(self):
        """Gibt Liste aller Aim Points zurück"""
        return self.aim_points


class MonteCarloSimulator:
    """
    Simuliert Dart-Würfe mit Monte Carlo Methode
    Verwendet 2D-Normal-Verteilung für Wurf-Fehler
    """
    
    def __init__(self, sigma, n_simulations=config.N_SIMULATIONS, seed=42):
        """
        Args:
            sigma: Standard-Abweichung der Würfe in mm (Skill-Level)
            n_simulations: Anzahl der Simulationen pro Aim Point (default aus config)
            seed: Random Seed für Reproduzierbarkeit (default: 42)
        """
        self.sigma = sigma
        self.n_simulations = n_simulations
        self.rng = np.random.RandomState(seed)
        self.aim_point_generator = AimPointGenerator()
        self.probabilities = {}
        
    def compute_all_probabilities(self, cache_file=None):
        """
        Berechnet Wahrscheinlichkeiten für alle Aim Points (parallelisiert).

        Args:
            cache_file: Pfad zum Cache-File (optional)
        """
        if cache_file and Path(cache_file).exists():
            print(f"Lade Wahrscheinlichkeiten aus Cache: {cache_file}")
            with open(cache_file, 'rb') as f:
                self.probabilities = pickle.load(f)
            return

        aim_points = self.aim_point_generator.get_aim_points()
        n = len(aim_points)
        n_workers = config.N_WORKERS
        print(f"Berechne Wahrscheinlichkeiten für σ={self.sigma}mm "
              f"({n} Aim Points, {self.n_simulations:,} Samples, {n_workers} Worker)...")

        # Jeder Aim Point bekommt einen eigenen Seed (deterministisch, unabhängig)
        worker_args = [
            (x, y, label, self.sigma, self.n_simulations, 42 + i)
            for i, (x, y, dist, label) in enumerate(aim_points)
        ]

        with Pool(processes=n_workers) as pool:
            for (aim_x, aim_y), label, score_probs, double_info in pool.imap_unordered(
                _simulate_aim_point_worker, worker_args, chunksize=10
            ):
                self.probabilities[(aim_x, aim_y)] = {
                    'scores': score_probs,
                    'doubles': double_info,
                    'label': label,
                }

        print(f"  Berechnung abgeschlossen ({n} Aim Points).")

        # Cache speichern
        if cache_file:
            print(f"Speichere Cache: {cache_file}")
            Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump(self.probabilities, f)
    
    def get_all_probabilities_for_aim(self, aim_point):
        """
        Gibt alle Wahrscheinlichkeiten für einen Aim Point zurück
        
        Args:
            aim_point: tuple (x, y)
        
        Returns:
            dict: Alle Score-Wahrscheinlichkeiten
        """
        if aim_point not in self.probabilities:
            return {}
        return self.probabilities[aim_point]['scores']


def generate_probability_cache(sigma_values, n_simulations=config.N_SIMULATIONS):
    """
    Generiert Caches für verschiedene Skill-Levels

    Args:
        sigma_values: Liste von Sigma-Werten (Skill-Levels)
        n_simulations: Anzahl Simulationen pro Aim Point (default aus config)
    """
    for sigma in sigma_values:
        cache_file = get_cache_path(sigma)
        simulator = MonteCarloSimulator(sigma, n_simulations)
        simulator.compute_all_probabilities(cache_file)


if __name__ == "__main__":
    # Beispiel: Generiere Cache nur für σ=12.5mm (Profi-Level)
    # Mit 10.000 Simulationen für schnelle Demo (~2-3 Minuten)
    print("Generiere Wahrscheinlichkeiten für Skill-Level σ=12.5mm...")
    print("Hinweis: 10.000 Simulationen - ausreichend für Demonstrations-Zwecke")
    generate_probability_cache([12.5])
