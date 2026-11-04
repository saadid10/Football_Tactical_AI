import sys
import json
import urllib.request
from pathlib import Path

# Fix Windows console UTF-8 output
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
    print("[*] Telechargement d'un starter pack StatsBomb (Coupe du Monde 2022)...")
    
    # 1. Competitions
    download_file("competitions.json")
    
    # 2. Matchs Coupe du Monde 2022 (competition 43, season 106)
    download_file("matches/43/106.json")
    
    # 3. Matchs phares Coupe du Monde 2022 (Maroc + Finale)
    key_matches = [
        3857276, # Canada vs Maroc
        3869151, # Maroc vs Espagne
        3869321, # Maroc vs Portugal
        3869519, # France vs Maroc
        3869685  # Argentine vs France (Finale)
    ]
    
    for mid in key_matches:
        try:
            download_file(f"events/{mid}.json")
            download_file(f"three-sixty/{mid}.json")
        except Exception as e:
            print(f"Note: pas pu charger pour {mid} ({e})")
            
    print("\n[+] Starter pack StatsBomb pret dans open-data/data !")

if __name__ == "__main__":
    main()
