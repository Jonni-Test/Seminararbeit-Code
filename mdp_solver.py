"""
Markov Decision Process für Darts-Strategie
Verwendet Value Iteration zur Bestimmung optimaler Aim Points
"""

import time
from pathlib import Path
import pickle
from multiprocessing import Pool
import config
from dartboard_config import get_cache_path
from monte_carlo import MonteCarloSimulator

# ── Modul-level Globals für Worker-Prozesse ────────────────────────────────────
# Werden über Pool(initializer=_init_worker, initargs=(...)) gesetzt.
# Das funktioniert plattformübergreifend (Linux fork AND Windows spawn).
_mp_probs = None   # simulator.probabilities
_mp_aims  = None   # Liste aller Aim Points
_mp_V     = None   # V-Snapshot als {(St, t, S1): float}


def _init_worker(probs, aims, V):
    """
    Pool-Initializer: setzt Modul-Globals in jedem Worker-Prozess.
    Wird einmal pro Worker aufgerufen, nicht einmal pro Task.
    Funktioniert sowohl mit fork (Linux) als auch spawn (Windows).
    """
    global _mp_probs, _mp_aims, _mp_V
    _mp_probs = probs
    _mp_aims  = aims
    _mp_V     = V


def _next_state_key(St, t, S1, score, was_double):
    """
    Pure-Function-Version von get_next_state; gibt Tuple-Key zurück.
    Kein Objekt-Overhead, direkt in Worker-Schleifen nutzbar.
    """
    went_bust = (score > St
                 or (score == St and not was_double)
                 or (St - score == 1))
    if went_bust:
        return (S1, 1, S1)
    new_score = St - score
    if new_score == 0:          # war zwingend was_double=True (bust sonst schon gefangen)
        return (0, 1, 0)
    if t < 3:
        return (new_score, t + 1, S1)
    return (new_score, 1, new_score)


def _process_state_chunk(state_keys):
    """
    Worker-Funktion: berechnet für jeden State in state_keys den Aim Point
    mit den geringsten erwarteten Kosten.

    Optimierungen:
    - Liest _mp_probs, _mp_aims, _mp_V aus Modul-Globals (fork-geerbt, kein Pickle)
    - Next-State-Caching: get_next_state hängt NICHT vom Aim Point ab →
      wird einmal pro (State, Score, was_double) berechnet, nicht 481×

    Returns:
        Liste von ((St, t, S1), best_cost, best_aim_idx)
    """
    results = []
    for St, t, S1 in state_keys:
        next_cache = {}          # (score, was_double) → (St', t', S1') tuple
        best_cost = float('inf')
        best_aim_idx = -1

        for ap_idx, aim_point in enumerate(_mp_aims):
            aim_x, aim_y = aim_point[0], aim_point[1]
            prob_data = _mp_probs.get((aim_x, aim_y))
            if not prob_data:
                continue

            score_probs = prob_data['scores']
            double_info = prob_data['doubles']

            ec = 0.0
            for score, prob in score_probs.items():
                p_d  = double_info.get(score, 0.0)
                p_sd  = prob * p_d
                p_snd = prob - p_sd

                if p_sd > 0:
                    k = (score, True)
                    if k not in next_cache:
                        next_cache[k] = _next_state_key(St, t, S1, score, True)
                    ns = next_cache[k]
                    add = 1 if ns[1] == 1 and ns[0] > 0 else 0
                    ec += p_sd * (_mp_V.get(ns, 100.0) + add)

                if p_snd > 0:
                    k = (score, False)
                    if k not in next_cache:
                        next_cache[k] = _next_state_key(St, t, S1, score, False)
                    ns = next_cache[k]
                    add = 1 if ns[1] == 1 and ns[0] > 0 else 0
                    ec += p_snd * (_mp_V.get(ns, 100.0) + add)

            if ec < best_cost:
                best_cost = ec
                best_aim_idx = ap_idx

        results.append(((St, t, S1), best_cost, best_aim_idx))
    return results

class DartsGameState:
    """Repräsentiert einen Spielzustand (St, t, S1)"""
    
    def __init__(self, current_score, throw_num, initial_score):
        """
        Args:
            current_score (St): Aktueller Score
            throw_num (t): Wurfnummer (1, 2, oder 3)
            initial_score (S1): Score zu Beginn des Turns
        """
        self.St = current_score
        self.t = throw_num
        self.S1 = initial_score
    
    def __hash__(self):
        return hash((self.St, self.t, self.S1))
    
    def __eq__(self, other):
        return (self.St == other.St and 
                self.t == other.t and 
                self.S1 == other.S1)
    
    def __repr__(self):
        return f"State(St={self.St}, t={self.t}, S1={self.S1})"


class DartsMDP:
    """
    Markov Decision Process für Darts
    Implementiert Value Iteration aus dem Paper
    """
    
    def __init__(self, sigma, cache_file=None, max_score=None):
        """
        Args:
            sigma: Skill-Level (Standard-Abweichung in mm)
            cache_file: Pfad zum Wahrscheinlichkeits-Cache
            max_score: Maximaler Score für MDP State Space
                       (default: config.MDP_MAX_SCORE, oberhalb greift Greedy-Heuristik)
        """
        if max_score is None:
            max_score = config.MDP_MAX_SCORE
        self.sigma = sigma
        self.max_score = max_score
        
        # Monte Carlo Simulator laden/initialisieren
        self.simulator = MonteCarloSimulator(sigma)
        if cache_file:
            self.simulator.compute_all_probabilities(cache_file)
        else:
            print("WARNUNG: Kein Cache geladen, Berechnung kann lange dauern!")
            self.simulator.compute_all_probabilities()
        
        # Aim Points (vom Simulator wiederverwenden statt doppelt zu erstellen)
        self.aim_points = self.simulator.aim_point_generator.get_aim_points()
        
        # Value Function: V[state] = erwartete Anzahl weiterer Turns
        self.V = {}
        
        # Policy: optimal_policy[state] = (aim_x, aim_y, label)
        self.optimal_policy = {}
        
        # Initialisiere States
        self._initialize_states()
    
    def _initialize_states(self):
        """Initialisiert alle möglichen States"""
        print("Initialisiere States...")
        
        # Terminalzustand (0 weitere Turns benötigt)
        terminal_state = DartsGameState(0, 1, 0)
        self.V[terminal_state] = 0.0
        
        # Initialisiere alle anderen States mit hohem Wert
        for St in range(2, self.max_score + 1):
            for t in [1, 2, 3]:
                # S1 muss >= St sein (kann nicht mehr Score haben als zu Beginn)
                for S1 in range(St, min(St + 181, 502)):  # Max 3x Treble 20 = 180 pro Turn
                    state = DartsGameState(St, t, S1)
                    self.V[state] = 100.0  # Hohe initiale Schätzung
        
        print(f"  {len(self.V)} States initialisiert")
    
    def get_next_state(self, current_state, score_achieved, was_double):
        """
        Berechnet den nächsten State nach einem Wurf
        
        Args:
            current_state: Aktueller DartsGameState
            score_achieved: Erreichter Score
            was_double: Bool, ob es ein Double war
        
        Returns:
            DartsGameState: Nächster State
        """
        St = current_state.St
        t = current_state.t
        S1 = current_state.S1
        
        # Prüfe auf Bust
        went_bust = False
        
        # Fall 1: Score zu hoch
        if score_achieved > St:
            went_bust = True
        
        # Fall 2: Genau 0 erreicht, aber nicht mit Double
        elif score_achieved == St and not was_double:
            went_bust = True
        
        # Fall 3: Tally von 1 übrig (kann nicht mit Double beendet werden)
        elif St - score_achieved == 1:
            went_bust = True
        
        # Bust: Zurück zu S1, nächster Turn
        if went_bust:
            return DartsGameState(S1, 1, S1)
        
        # Erfolg: Ausgecheckt
        new_score = St - score_achieved
        if new_score == 0 and was_double:
            return DartsGameState(0, 1, 0)  # Terminal State
        
        # Normaler Wurf: Score reduziert, nächster Wurf
        if t < 3:
            return DartsGameState(new_score, t + 1, S1)
        else:
            return DartsGameState(new_score, 1, new_score)
    
    def compute_expected_cost(self, state, aim_point):
        """
        Berechnet die erwarteten Kosten (weitere Turns) für einen Aim Point
        
        Args:
            state: DartsGameState
            aim_point: tuple (x, y, dist, label)
        
        Returns:
            float: Erwartete Anzahl weiterer Turns
        """
        aim_x, aim_y, _, _ = aim_point
        
        # Hole alle möglichen Outcomes und deren Wahrscheinlichkeiten
        score_probs = self.simulator.get_all_probabilities_for_aim((aim_x, aim_y))
        
        if not score_probs:
            return 1000.0  # Sehr hohe Kosten wenn keine Daten
        
        expected_cost = 0.0
        
        for score, prob in score_probs.items():
            # Bestimme ob es ein Double war
            double_info = self.simulator.probabilities[(aim_x, aim_y)]['doubles']
            prob_double_given_score = double_info.get(score, 0.0)
            
            # Erwartungswert über Double/Non-Double
            # P(Score) = P(Score, Double) + P(Score, Non-Double)
            prob_score_and_double = prob * prob_double_given_score
            prob_score_and_not_double = prob * (1 - prob_double_given_score)
            
            # Nächster State bei Double
            if prob_score_and_double > 0:
                next_state_double = self.get_next_state(state, score, was_double=True)

                # Cost = V(next_state) + additional_turn_cost
                # St > 0 ausschließen: Terminal-State (St=0) kostet keinen weiteren Turn
                additional_cost = 1 if next_state_double.t == 1 and next_state_double.St > 0 else 0
                expected_cost += prob_score_and_double * (self.V.get(next_state_double, 100.0) + additional_cost)

            # Nächster State bei Non-Double
            if prob_score_and_not_double > 0:
                next_state_no_double = self.get_next_state(state, score, was_double=False)

                # Cost = V(next_state) + additional_turn_cost
                # St > 0 ausschließen: Terminal-State (St=0) kostet keinen weiteren Turn
                additional_cost = 1 if next_state_no_double.t == 1 and next_state_no_double.St > 0 else 0
                expected_cost += prob_score_and_not_double * (self.V.get(next_state_no_double, 100.0) + additional_cost)
        
        return expected_cost
    
    def value_iteration(self, max_iterations=config.MAX_ITERATIONS, tolerance=config.TOLERANCE, cache_file=None):
        """
        Value Iteration Algorithmus aus dem Paper – parallelisiert über States.

        Jede Iteration verteilt die ~135k States auf config.N_WORKERS Prozesse.
        Innerhalb jedes Workers werden Next-States gecacht (einmal pro State,
        nicht einmal pro Aim Point), was ~480× redundante Aufrufe eliminiert.

        Args:
            max_iterations: Maximale Anzahl Iterationen (default: config.MAX_ITERATIONS)
            tolerance: Konvergenz-Schwelle (default: config.TOLERANCE)
            cache_file: Pfad zum Cache-File für Value Function (optional)
        """
        # Versuche vorhandenen Cache zu laden
        if cache_file and Path(cache_file).exists():
            print(f"Lade gespeicherte Value Function aus: {cache_file}")
            with open(cache_file, 'rb') as f:
                cached = pickle.load(f)
                self.V = cached['V']
                self.optimal_policy = cached['optimal_policy']
            print("✓ Value Function geladen - keine Berechnung nötig!")
            return

        n_workers = config.N_WORKERS
        print(f"Starte Value Iteration (max {max_iterations} Iterationen, {n_workers} Worker)...")

        t0 = time.time()
        for iteration in range(max_iterations):
            max_delta = 0.0

            # States als Tuple-Keys für Worker (leichtgewichtig, kein Objekt-Overhead)
            states_to_update = [
                (s.St, s.t, s.S1) for s in self.V.keys() if s.St > 0
            ]

            # V-Snapshot mit Tuple-Keys: wird via initializer an jeden Worker
            # übergeben. Funktioniert auf Linux (fork) und Windows (spawn).
            V_snapshot = {(s.St, s.t, s.S1): v for s, v in self.V.items()}

            # States in Chunks aufteilen: genug Chunks für gute Lastverteilung,
            # aber nicht so viele, dass der IPC-Overhead dominiert.
            chunk_size = max(100, len(states_to_update) // (n_workers * 8))
            chunks = [
                states_to_update[i:i + chunk_size]
                for i in range(0, len(states_to_update), chunk_size)
            ]

            with Pool(
                processes=n_workers,
                initializer=_init_worker,
                initargs=(self.simulator.probabilities, self.aim_points, V_snapshot),
            ) as pool:
                for chunk_results in pool.imap_unordered(
                    _process_state_chunk, chunks, chunksize=1
                ):
                    for (St, t, S1), best_cost, aim_idx in chunk_results:
                        state = DartsGameState(St, t, S1)
                        old_value = self.V[state]
                        self.V[state] = best_cost
                        if aim_idx >= 0:
                            self.optimal_policy[state] = self.aim_points[aim_idx]
                        delta = abs(old_value - best_cost)
                        if delta > max_delta:
                            max_delta = delta

            print(f"  Iteration {iteration + 1} abgeschlossen. Max Delta: {max_delta:.4f}")

            # Prüfe Konvergenz
            if max_delta < tolerance:
                print(f"Konvergiert nach {iteration + 1} Iterationen!")
                break

        elapsed_min = (time.time() - t0) / 60
        print(f"Value Iteration abgeschlossen! (Dauer: {elapsed_min:.1f} Minuten)")

        # Speichere Cache falls gewünscht
        if cache_file:
            print(f"Speichere Value Function in: {cache_file}")
            Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump({
                    'V': self.V,
                    'optimal_policy': self.optimal_policy,
                    'sigma': self.sigma,
                    'max_score': self.max_score
                }, f)
            print("✓ Value Function gespeichert!")
    
    def _get_greedy_aim_point(self):
        """
        Greedy-Heuristik für Scores oberhalb von MDP_MAX_SCORE (config):
        Wähle den Aim Point mit dem höchsten erwarteten Score pro Wurf.
        Bei σ=12.5mm ist das T20, bei schwächeren Spielern ggf. T19 oder Bull.
        Wird gecacht, da das Ergebnis nur vom Skill-Level abhängt.
        """
        if hasattr(self, '_greedy_cache'):
            return self._greedy_cache

        best_expected = 0
        best_aim_point = None

        for aim_point in self.aim_points:
            aim_x, aim_y, dist, label = aim_point
            if (aim_x, aim_y) not in self.simulator.probabilities:
                continue
            score_probs = self.simulator.probabilities[(aim_x, aim_y)]['scores']
            expected_score = sum(s * p for s, p in score_probs.items())
            if expected_score > best_expected:
                best_expected = expected_score
                best_aim_point = aim_point

        if best_aim_point is None:
            best_aim_point = (0, 0, 0, 'BULL')

        self._greedy_cache = best_aim_point
        return best_aim_point

    def get_optimal_aim_point(self, current_score, throw_num, initial_score):
        """
        Gibt den optimalen Aim Point für einen gegebenen State zurück
        
        Args:
            current_score: Aktueller Score
            throw_num: Wurfnummer (1-3)
            initial_score: Score zu Beginn des Turns
        
        Returns:
            tuple: (x, y, dist, label, expected_turns)
        """
        # Für Scores oberhalb des MDP-Bereichs: Greedy-Heuristik
        # (maximiere erwarteten Score pro Wurf, da MDP keine Policy hat)
        if current_score > self.max_score:
            aim_point = self._get_greedy_aim_point()
            return (*aim_point, float('inf'))

        state = DartsGameState(current_score, throw_num, initial_score)

        if state in self.optimal_policy:
            aim_point = self.optimal_policy[state]
            expected_turns = self.V.get(state, float('inf'))
            return (*aim_point, expected_turns)

        # Fallback: Berechne on-the-fly für States im Bereich
        best_cost = float('inf')
        best_aim_point = None

        for aim_point in self.aim_points:
            cost = self.compute_expected_cost(state, aim_point)
            if cost < best_cost:
                best_cost = cost
                best_aim_point = aim_point

        if best_aim_point:
            return (*best_aim_point, best_cost)

        # Letzter Fallback: Ziele auf Bull
        return (0, 0, 0, 'BULL', float('inf'))


if __name__ == "__main__":
    # Beispiel für σ=12.5mm (Profi-Level)
    sigma = 12.5
    cache_file = get_cache_path(sigma)

    print(f"Initialisiere MDP für Skill-Level σ={sigma}mm...")
    mdp = DartsMDP(sigma, cache_file)

    print("\nFühre Value Iteration durch...")
    mdp.value_iteration()
    
    print("\nBeispiel-Abfragen:")
    test_states = [
        (40, 1, 40),
        (32, 1, 32),
        (16, 1, 16),
        (50, 2, 110)
    ]
    
    for St, t, S1 in test_states:
        x, y, dist, label, exp_turns = mdp.get_optimal_aim_point(St, t, S1)
        print(f"State (St={St}, t={t}, S1={S1}): Aim {label} @ ({x:.1f}, {y:.1f}), "
              f"Erwartete weitere Turns: {exp_turns:.2f}")
