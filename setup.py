"""
Setup-Skript für Darts-Strategie-Optimierung
Generiert Wahrscheinlichkeits-Caches für wählbare Skill-Level via Monte Carlo.

Optimiert für Demonstrations-Zwecke (Dauer: ca. 2-3 Minuten pro Sigma-Wert).
"""

import time
from pathlib import Path

import ensure_numpy  # noqa: F401 — stellt sicher, dass NumPy installiert ist

import config
from dartboard_config import get_cache_path
from monte_carlo import generate_probability_cache

# Vordefinierte Skill-Level aus zentraler Konfiguration
SIGMA_OPTIONS = {str(i): entry for i, entry in enumerate(config.SKILL_LEVELS, 1)}


def _ask_sigma_values():
    """Fragt welche Sigma-Werte generiert werden sollen.

    Returns:
        list[float]: Liste der gewählten Sigma-Werte
    """
    print("\nFür welche Skill-Level sollen Caches generiert werden?")
    print("(Mehrere Nummern mit Leerzeichen trennen, z.B. '1 2 3')\n")
    for key, (sigma, label) in SIGMA_OPTIONS.items():
        exists = Path(get_cache_path(sigma)).exists()
        status = " ✓ bereits vorhanden" if exists else ""
        print(f"  {key}) {label}{status}")
    print("  5) Eigenen Wert eingeben")
    print("  a) Alle obigen Werte")

    while True:
        raw = input("\nDeine Wahl: ").strip().lower()
        if raw == "a":
            return [sigma for sigma, _ in SIGMA_OPTIONS.values()]

        selected = []
        valid = True
        for token in raw.split():
            if token in SIGMA_OPTIONS:
                selected.append(SIGMA_OPTIONS[token][0])
            elif token == "5":
                while True:
                    custom = input("  Eigenes σ in mm (z.B. 15): ").strip()
                    try:
                        sigma = float(custom)
                        if sigma > 0:
                            selected.append(sigma)
                            break
                    except ValueError:
                        pass
                    print("  Bitte eine positive Zahl eingeben.")
            else:
                print(f"  Ungültige Auswahl: '{token}'")
                valid = False
                break

        if valid and selected:
            return list(dict.fromkeys(selected))  # Duplikate entfernen
        if valid:
            print("  Bitte mindestens eine Auswahl treffen.")


def main():
    print("="*70)
    print("  SETUP: Darts-Strategie-Optimierung")
    print("="*70)
    print("\nDieses Skript generiert Wahrscheinlichkeits-Caches mittels Monte Carlo")
    print("Simulation. Verschiedene Sigma-Werte ergeben unterschiedliche")
    print("Greedy-Empfehlungen (T20, T19, Bull) für verschiedene Spieler-Level.")

    print("\n" + "-"*70)
    print("KONFIGURATION:")
    print("-"*70)
    print("\nDIESE IMPLEMENTATION IST FÜR DEMONSTRATIONS-ZWECKE OPTIMIERT")
    print("Ziel: Paper-Konzepte veranschaulichen, nicht perfekte Empfehlungen")

    sigma_values = _ask_sigma_values()

    # Nur Werte berechnen, die noch keinen Cache haben
    missing = [s for s in sigma_values if not Path(get_cache_path(s)).exists()]
    already_done = [s for s in sigma_values if Path(get_cache_path(s)).exists()]

    if already_done:
        print(f"\nBereits vorhanden (werden übersprungen): "
              f"{', '.join(f'σ={s}mm' for s in already_done)}")

    if not missing:
        print("\nAlle gewählten Caches sind bereits vorhanden.")
        print("Du kannst jetzt 'python darts_game.py' ausführen!")
        return

    print("\n" + "="*70)
    print("ZUSAMMENFASSUNG:")
    print("="*70)
    print(f"Zu generierende Sigma-Werte: {', '.join(f'{s}mm' for s in missing)}")
    print(f"Simulationen pro Aim Point:  {config.N_SIMULATIONS:,}")
    print(f"Geschätzte Gesamtdauer:      max. 2-3 Minuten")
    print("="*70)

    confirm = input("\nMöchtest du fortfahren? (ja/nein): ").strip().lower()
    if confirm not in ['ja', 'j', 'yes', 'y']:
        print("\nAbgebrochen.")
        return

    # Starte Berechnung
    print("\n" + "="*70)
    print("STARTE BERECHNUNG")
    print("="*70)
    print("\nDies kann eine Weile dauern. Bitte nicht unterbrechen!")
    cache_dir = Path(get_cache_path(missing[0])).parent
    print(f"Die Caches werden in {cache_dir}/ gespeichert.\n")

    start_time = time.time()

    try:
        generate_probability_cache(missing)
    except KeyboardInterrupt:
        print("\n\n⚠ Berechnung abgebrochen!")
        return
    except Exception as e:
        print(f"\n\n❌ FEHLER: {e}")
        import traceback
        traceback.print_exc()
        return

    elapsed = time.time() - start_time

    print("\n" + "="*70)
    print("  ✓ BERECHNUNG ABGESCHLOSSEN!")
    print("="*70)
    print(f"\nDauer: {elapsed/60:.1f} Minuten")
    for s in missing:
        print(f"  Cache: {get_cache_path(s)}")
    print("\nDu kannst jetzt 'python darts_game.py' ausführen!")
    print("="*70)


if __name__ == "__main__":
    main()
