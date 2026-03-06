"""
CACHE FINDER & LÖSCHER
======================
Findet alle Caches und löscht sie
"""

import os
import shutil
from pathlib import Path
from dartboard_config import CACHE_DIR

# Basisverzeichnis ist immer das Verzeichnis dieses Skripts,
# unabhängig davon, von wo es aufgerufen wird.
BASE_DIR = Path(__file__).parent


def main():
    print("="*70)
    print("  CACHE FINDER & LÖSCHER")
    print("="*70)

    deleted_something = False

    # 1. Python Code Cache (__pycache__)
    print("\n1. Suche Python Code Cache (__pycache__)...")
    for root, dirs, files in os.walk(BASE_DIR):
        if '__pycache__' in dirs:
            cache_dir = Path(root) / '__pycache__'
            print(f"   Gefunden: {cache_dir}")
            try:
                shutil.rmtree(cache_dir)
                print(f"   ✓ Gelöscht!")
                deleted_something = True
            except Exception as e:
                print(f"   ✗ Fehler: {e}")

    # 2. .pyc Dateien
    print("\n2. Suche .pyc Dateien...")
    for root, dirs, files in os.walk(BASE_DIR):
        for file in files:
            if file.endswith('.pyc'):
                pyc_file = Path(root) / file
                print(f"   Gefunden: {pyc_file}")
                try:
                    pyc_file.unlink()
                    print(f"   ✓ Gelöscht!")
                    deleted_something = True
                except Exception as e:
                    print(f"   ✗ Fehler: {e}")

    # 3. Daten Cache (cache/ Ordner mit .pkl Dateien)
    print("\n3. Suche Daten Cache (cache/ Ordner)...")

    possible_cache_locations = [
        BASE_DIR / 'cache',
        CACHE_DIR,
    ]

    seen = set()
    for cache_path in possible_cache_locations:
        resolved = cache_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)

        if cache_path.exists():
            print(f"\n   ✓ Gefunden: {cache_path.absolute()}")

            # Zeige Dateien
            pkl_files = list(cache_path.glob('*.pkl'))
            if pkl_files:
                print(f"   Enthält {len(pkl_files)} Cache-Dateien:")
                for file in pkl_files:
                    size_mb = file.stat().st_size / (1024*1024)
                    print(f"     - {file.name} ({size_mb:.1f} MB)")

                # Frage ob löschen
                answer = input("\n   Diesen Cache-Ordner löschen? (ja/nein): ").strip().lower()
                if answer in ['ja', 'j', 'yes', 'y']:
                    try:
                        shutil.rmtree(cache_path)
                        print(f"   ✓ Cache-Ordner gelöscht!")
                        deleted_something = True
                    except Exception as e:
                        print(f"   ✗ Fehler beim Löschen: {e}")
                else:
                    print(f"   → Übersprungen")
            else:
                print(f"   (Ordner existiert aber ist leer)")

    # 4. Value Function Cache (separate .pkl Dateien)
    print("\n4. Suche einzelne .pkl Dateien im Programm-Ordner...")
    for file in BASE_DIR.glob('*.pkl'):
        print(f"   Gefunden: {file}")
        size_mb = file.stat().st_size / (1024*1024)
        print(f"   Größe: {size_mb:.1f} MB")

        answer = input("   Löschen? (ja/nein): ").strip().lower()
        if answer in ['ja', 'j', 'yes', 'y']:
            try:
                file.unlink()
                print(f"   ✓ Gelöscht!")
                deleted_something = True
            except Exception as e:
                print(f"   ✗ Fehler: {e}")

    # Zusammenfassung
    print("\n" + "="*70)
    if deleted_something:
        print("✓ CACHE GELÖSCHT!")
        print("="*70)
        print("\nNächste Schritte:")
        print("  1. python -B setup.py          # Cache neu erstellen")
        print("  2. python -B darts_game.py     # Spiel starten")
    else:
        print("ℹ KEIN CACHE GEFUNDEN")
        print("="*70)
        print("\nDer Cache wurde entweder schon gelöscht oder")
        print("existiert an einem anderen Ort.")
        print("\nProjekt-Verzeichnis: " + str(BASE_DIR))

    print("="*70)


if __name__ == "__main__":
    main()
