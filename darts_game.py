"""
Interaktives Darts-Spiel mit Wurfempfehlungen
Fragt nach jedem Wurf nach dem Ergebnis und gibt neue Empfehlungen
"""

from pathlib import Path

import ensure_numpy  # noqa: F401 — stellt sicher, dass NumPy installiert ist

import config
from dartboard_config import get_cache_path
from monte_carlo import generate_probability_cache
from mdp_solver import DartsMDP

class DartsGame:
    """Interaktives Darts-Spiel mit MDP-basierten Empfehlungen"""

    def __init__(self, sigma, starting_score=None):
        """
        Args:
            sigma: Skill-Level des Spielers (in mm)
            starting_score: Start-Score (default: config.STARTING_SCORE)
        """
        if starting_score is None:
            starting_score = config.STARTING_SCORE
        self.sigma = sigma
        self.starting_score = starting_score
        self.current_score = starting_score
        self.turn_start_score = starting_score
        self.throw_num = 1
        self.turn_number = 1
        self.total_throws = 0
        self._mdp_entry_turn = None   # Turn, in dem Score erstmals ≤ MDP_MAX_SCORE
        self._mdp_entry_score = None  # Score zu diesem Zeitpunkt
        self._mdp_entry_expected = None  # V(state) an diesem Punkt

        # Lade MDP
        cache_file = get_cache_path(sigma)
        value_cache_file = get_cache_path(sigma, prefix="value_function")

        if not Path(cache_file).exists():
            print(f"\nKein Cache für σ={sigma}mm gefunden – wird jetzt generiert...")
            print("(Dies wird nur beim ersten Mal benötigt.)\n")
            generate_probability_cache([sigma])

        print(f"Lade Strategie für Skill-Level σ={sigma}mm...")
        self.mdp = DartsMDP(sigma, cache_file)

        self.mdp.value_iteration(cache_file=value_cache_file)

    def get_recommendation(self):
        """
        Gibt die aktuelle Wurfempfehlung zurück

        Returns:
            dict: Empfehlungs-Informationen
        """
        x, y, dist, label, exp_turns = self.mdp.get_optimal_aim_point(
            self.current_score,
            self.throw_num,
            self.turn_start_score
        )

        return {
            'label': label,
            'x': x,
            'y': y,
            'distance': dist,
            'expected_turns': exp_turns
        }

    def display_recommendation(self, rec):
        """Zeigt Empfehlung übersichtlich an"""
        print("\n" + "="*60)
        print(f"WURF-EMPFEHLUNG")
        print("="*60)
        print(f"Ziel: {rec['label']}")
        print(f"Position: ({rec['x']:.1f}, {rec['y']:.1f}) mm vom Zentrum")
        print(f"Radiale Distanz: {rec['distance']:.1f} mm")
        exp = rec['expected_turns']
        exp_str = "N/A (Greedy-Modus)" if exp == float('inf') else f"{exp:.2f}"
        print(f"Erwartete weitere Turns: {exp_str}")
        print("="*60)

    def parse_user_input(self, user_input):
        """
        Parst Benutzer-Eingabe für geworfenen Score

        Args:
            user_input: String, z.B. "T20", "D16", "25", "0"

        Returns:
            tuple: (score, is_double)
        """
        user_input = user_input.strip().upper()

        # Spezialfälle
        if user_input == "0" or user_input == "MISS":
            return 0, False

        if user_input in ("BULL", "IB", "50"):
            return 50, True  # Inner Bull = Double zum Auschecken

        if user_input in ("25", "OB"):
            return 25, False  # Outer Bull

        # Treble (T20, T19, etc.) – Basis muss 1–20 sein
        if user_input.startswith("T"):
            try:
                base = int(user_input[1:])
                if 1 <= base <= 20:
                    return base * 3, False
            except ValueError:
                pass
            return None, None

        # Double (D20, D16, D25=Bull, etc.) – Basis muss 1–20 oder 25 sein
        if user_input.startswith("D"):
            try:
                base = int(user_input[1:])
                if 1 <= base <= 20 or base == 25:
                    return base * 2, True
            except ValueError:
                pass
            return None, None

        # Single (nur Zahl 1–20) – D/T-Prefix für Doubles/Trebles erforderlich
        try:
            score = int(user_input)
            if 1 <= score <= 20:
                return score, False
        except ValueError:
            pass
        return None, None

    def process_throw(self, score, is_double):
        """
        Verarbeitet einen geworfenen Dart

        Args:
            score: Erreichter Score
            is_double: Ob es ein Double war

        Returns:
            str: Status ('continue', 'bust', 'finish', 'next_turn')
        """
        self.total_throws += 1

        # Prüfe auf Bust
        went_bust = False

        if score > self.current_score:
            went_bust = True
            print(f"  → BUST! Score {score} ist größer als verbleibender Score {self.current_score}")

        elif score == self.current_score and not is_double:
            went_bust = True
            print(f"  → BUST! Auf 0 gekommen, aber nicht mit Double!")

        elif self.current_score - score == 1:
            went_bust = True
            print(f"  → BUST! Score 1 verbleibt (kann nicht mit Double beendet werden)")

        if went_bust:
            print(f"  → Score zurückgesetzt auf {self.turn_start_score}")
            self.current_score = self.turn_start_score
            self.throw_num = 1
            self.turn_number += 1
            return 'bust'

        # Update Score
        self.current_score -= score
        print(f"  → Neuer Score: {self.current_score}")

        # Prüfe auf Finish
        if self.current_score == 0 and is_double:
            return 'finish'

        # Nächster Wurf im aktuellen Turn
        if self.throw_num < 3:
            self.throw_num += 1
            return 'continue'

        # Turn zu Ende, nächster Turn
        self.throw_num = 1
        self.turn_start_score = self.current_score
        self.turn_number += 1
        return 'next_turn'

    def display_game_state(self):
        """Zeigt aktuellen Spielstand an"""
        print("\n" + "─"*60)
        print(f"Turn {self.turn_number} │ Wurf {self.throw_num}/3 │ "
              f"Aktueller Score: {self.current_score} │ "
              f"Turn-Start: {self.turn_start_score}")
        print("─"*60)

    def play(self):
        """Hauptspiel-Schleife"""
        print("\n" + "█"*60)
        print("  DARTS STRATEGIE-BERATER")
        print("  Optimiert mit Markov Decision Process")
        print("█"*60)
        print(f"\nStart-Score: {self.starting_score}")
        print(f"Dein Skill-Level: σ = {self.sigma} mm\n")

        print("EINGABE-FORMAT:")
        print("  Treble: T20, T19, etc.")
        print("  Double: D20, D16, etc.")
        print("  Single: 20, 19, 5, etc.")
        print("  Bulls: BULL (50), 25")
        print("  Miss: 0 oder MISS")
        print("  Beenden: QUIT\n")

        while True:
            self.display_game_state()

            # Zeige Empfehlung
            rec = self.get_recommendation()

            # Ersten Turn im MDP-Bereich merken (nur zu Turn-Beginn, t=1)
            if (self._mdp_entry_turn is None
                    and self.throw_num == 1
                    and rec['expected_turns'] < float('inf')):
                self._mdp_entry_turn = self.turn_number
                self._mdp_entry_score = self.current_score
                self._mdp_entry_expected = rec['expected_turns']

            self.display_recommendation(rec)

            # Frage nach Wurf-Ergebnis
            while True:
                user_input = input("\nWas hast du geworfen? >>> ").strip()

                if user_input.upper() == "QUIT":
                    print("\nSpiel beendet.")
                    print(f"Gesamte Würfe: {self.total_throws}")
                    print(f"Gesamte Turns: {self.turn_number - 1}")
                    return

                score, is_double = self.parse_user_input(user_input)

                if score is None:
                    print("  ⚠ Ungültige Eingabe! Gültige Formate: 20, T20, D20, BULL/50, 25, 0")
                    continue

                print(f"  ✓ Geworfen: {score} Punkte" +
                      (" (Double)" if is_double else ""))
                break

            # Verarbeite Wurf
            status = self.process_throw(score, is_double)

            if status == 'finish':
                print("\n" + "█"*60)
                print("  🎯 SPIEL BEENDET! HERZLICHEN GLÜCKWUNSCH! 🎯")
                print("█"*60)
                print(f"\nStatistiken:")
                print(f"  Gesamte Würfe: {self.total_throws}")
                print(f"  Gesamte Turns: {self.turn_number}")
                print(f"  Durchschn. Würfe pro Turn: {self.total_throws/self.turn_number:.2f}")

                # Vergleich mit MDP-Erwartung
                if self._mdp_entry_turn is not None:
                    turns_in_mdp = self.turn_number - self._mdp_entry_turn + 1
                    diff = turns_in_mdp - self._mdp_entry_expected
                    print(f"\nMDP-Vergleich (ab Turn {self._mdp_entry_turn}, Score {self._mdp_entry_score}):")
                    print(f"  MDP-Prognose: {self._mdp_entry_expected:.1f} Turns")
                    print(f"  Tatsächlich:  {turns_in_mdp} Turns")
                    if diff < -0.05:
                        print(f"  → {abs(diff):.1f} Turns besser als erwartet!")
                    elif diff > 0.05:
                        print(f"  → {diff:.1f} Turns schlechter als erwartet.")
                    else:
                        print(f"  → Exakt wie erwartet!")
                    print(f"  (Hinweis: Die MDP-Prognose ist erst ab ausreichend vielen")
                    print(f"   Value-Iteration-Durchläufen (z.B. 40+) aussagekräftig.)")
                return

            elif status == 'next_turn':
                print(f"\n→ Turn beendet. Neuer Turn beginnt mit Score {self.current_score}")

            elif status == 'bust':
                print(f"→ BUST! Neuer Turn beginnt mit Score {self.current_score}")


def _ask_sigma():
    """Fragt den Benutzer nach dem Skill-Level und gibt das entsprechende Sigma zurück."""
    print("\nWähle dein Skill-Level:")
    for i, (sigma, label) in enumerate(config.SKILL_LEVELS, 1):
        print(f"  {i}) {label}")
    print("  5) Eigenen Wert eingeben")

    while True:
        choice = input("\nDeine Wahl (1-5): ").strip()
        if choice in ("1", "2", "3", "4"):
            return config.SKILL_LEVELS[int(choice) - 1][0]
        if choice == "5":
            while True:
                raw = input("σ in mm (z.B. 15): ").strip()
                try:
                    sigma = float(raw)
                    if sigma > 0:
                        return sigma
                except ValueError:
                    pass
                print("  Bitte eine positive Zahl eingeben.")
        print("  Ungültige Auswahl. Bitte 1–5 eingeben.")


def main():
    """Hauptfunktion"""
    print("\n" + "="*60)
    print("  DARTS STRATEGIE-BERATER")
    print("  Basierend auf: Baird (2020), JORS")
    print("="*60)

    sigma = _ask_sigma()
    print(f"\nSkill-Level: σ = {sigma} mm")

    # Starte Spiel
    game = DartsGame(sigma)
    game.play()


if __name__ == "__main__":
    main()
