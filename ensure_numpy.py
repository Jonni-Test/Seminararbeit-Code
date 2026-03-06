"""
Stellt sicher, dass NumPy installiert ist.
Importiere dieses Modul vor allen numpy-abhängigen Imports.
"""

import sys


def ensure_numpy():
    """Versucht NumPy zu importieren und installiert es bei Bedarf."""
    try:
        import numpy  # noqa: F401
        return
    except ImportError:
        pass

    print("=" * 70)
    print("NumPy wird benötigt aber ist nicht installiert.")
    print("Versuche automatische Installation...")
    print("=" * 70)

    import subprocess

    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "numpy"],
            stderr=subprocess.DEVNULL,
        )
        print("✓ NumPy erfolgreich installiert!\n")
        return
    except subprocess.CalledProcessError:
        pass

    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--user", "numpy"],
            stderr=subprocess.DEVNULL,
        )
        print("✓ NumPy erfolgreich installiert (User-Modus)!\n")
        return
    except subprocess.CalledProcessError:
        pass

    print("\n" + "=" * 70)
    print("❌ Automatische Installation fehlgeschlagen")
    print("=" * 70)
    print("\nBitte installiere NumPy manuell:")
    print("  pip install numpy")
    print("  oder: pip install --user numpy")
    print("\nDanach starte das Programm erneut.")
    print("=" * 70)
    sys.exit(1)


ensure_numpy()
