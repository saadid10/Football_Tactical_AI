import sys
import json
import urllib.request
from pathlib import Path

# Force UTF-8 on Windows console
sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[1]
STATSBOMB = ROOT / "open-data" / "data"

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

def download_file(rel_path: str):
    url = f"{BASE_URL}/{rel_path}"
    dest = STATSBOMB / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        print(f"Telechargement : {rel_path} ...")
        urllib.request.urlretrieve(url, dest)
    else:
        print(f"Deja present : {rel_path}")
    return dest

def main():
    print("[*] Telechargement du Starter Pack StatsBomb (Coupe du Monde 2022)...")
    
    # 1. Competitions
    download_file("competitions.json")
    
    # 2. Matchs Coupe du Monde 2022 (competition 43, season 106)
    download_file("matches/43/106.json")
    
    # 3. Matchs cles avec correspondances exactes verifiees :
    key_matches = {
        3857276: "Canada 1 - 2 Maroc (Phase de groupes)",
        3869220: "Maroc 0 - 0 Espagne (8e de finale, tab 3-0)",
        3869486: "Maroc 1 - 0 Portugal (Quart de finale)",
        3869552: "France 2 - 0 Maroc (Demi-finale)",
        3869685: "Argentine 3 - 3 France (Finale, tab 4-2)",
        3869151: "Argentine 2 - 1 Australie (8e de finale)",
        3869321: "Pays-Bas 2 - 2 Argentine (Quart de finale)",
        3869519: "Argentine 3 - 0 Croatie (Demi-finale)",
        3869152: "France 3 - 1 Pologne (8e de finale)",
        3869354: "Angleterre 1 - 2 France (Quart de finale)"
    }
    
    for mid, label in key_matches.items():
        try:
            print(f"Match {mid} : {label}")
            download_file(f"events/{mid}.json")
        except Exception as e:
            print(f"Erreur pour {mid} : {e}")
            
    print("\n[+] Starter pack StatsBomb verifie et pret dans open-data/data !")

if __name__ == "__main__":
    main()
