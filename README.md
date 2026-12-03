# Odczyt wyników badań laboratoryjnych ze zdjęć do JSONa

NuExtract3 odczytuje zdjęcie, a RapidOCR potwierdza każde badanie. Opis podejścia, wyniki i pomiary są w `raport.pdf`.

## Zawartość

- `scripts/` - kod
- `wyniki/` - wyniki JSON dla zdjęć testowych (RunPod, NVIDIA L4, limit 1 min na zdjęcie)
- `wyniki_bez_limitu/` - te same zdjęcia bez limitu czasu
- `results_gold/` - ręcznie przygotowane poprawne odpowiedzi do oceny
- `raport.pdf` - raport

## Uruchomienie (Linux, np. RunPod)

Python 3.12+ i karta NVIDIA.

```
bash scripts/runpod_setup.sh
mkdir -p data
```

`runpod_setup.sh` instaluje pakiety, pobiera model (~9 GB, tylko raz) i raz uruchamia model na próbę. Zdjęcia wgraj do `data/`.

Jedno zdjęcie:

```
python3 scripts/extract.py data/zdjecie.jpg > wynik.json
```  

Wszystkie zdjęcia z folderu (model ładuje się raz, wyniki trafiają do `moje_wyniki/`):

```
python3 scripts/extract.py data/ --out-dir moje_wyniki
```

Ocena względem `results_gold/` (dla zdjęć testowych); `--raw` ocenia samą odpowiedź modelu, bez sprawdzenia przez OCR:

```
python3 scripts/evaluate.py moje_wyniki
python3 scripts/evaluate.py moje_wyniki --raw
```

Po pobraniu modelu program działa offline. Na każde zdjęcie przypada najwyżej 55 s (`--time-budget`); przy jednym zdjęciu limit liczy się od startu programu, razem z ładowaniem modelu. Wynik zawsze jest poprawnym JSON-em, a czasy i zużycie pamięci program wypisuje na ekran.
