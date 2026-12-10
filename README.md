# Projekt Rozpoznawania obiektów - Nvidia Jetson i Renode

## Cel projektu  

---

Projekt ma za zadanie doprowadzenie do rozpoznawania unikalnych obiektów z obrazu kamer na różnych urządzeniach NVIDIA Jetson, wykorzystując ustalony model widzenia komputerowego oraz technologię Antmicro Renode do rozpoznawania jednego obiektu mimo różnych osadzeń obrazu obiektu.

  

## Uruchomienie

Jednorazowo, w aktywnym środowisku wirtualnym:

```bash
pip install -r requirements.txt
pip install -e .
```

Wagi modeli wklej do `artifacts/models/` (szczegóły w `artifacts/README.md`). Konfiguracja: `configs/default.yaml`.

```bash
python -m jetson_reid                                  # GUI (domyślnie)
python -m jetson_reid --mode camera                    # podgląd z kamery z ReID
python -m jetson_reid --mode camera --video plik.mp4   # ReID na pliku wideo
python -m jetson_reid --mode camera --video plik.mp4 --reset   # j.w., od ID #1
python -m jetson_reid --mode analyze --image obraz.jpg
python -m jetson_reid --mode collect                   # GUI zbierania embeddingów
```

Komenda działa tak samo na Linuksie (Jetson) i Windowsie. Zamiast `python -m jetson_reid` można też pisać `jetson-reid`.

## Struktura repozytorium

| Folder | Zawartość |
|---|---|
| `src/jetson_reid/` | kod systemu (detekcja, ReID, GUI) |
| `configs/` | pliki konfiguracyjne |
| `research/` | badania i eksperymenty, m.in. `detection_benchmark/` – porównanie modeli detekcji |
| `tests/` | testy automatyczne (`pytest`) |
| `examples/` | przykłady użycia pakietu |
| `artifacts/` | modele, baza embeddingów, nagrania (lokalnie, poza gitem) |
| `docs/` | dokumentacja i notatki (Obsidian Vault) |

## Bootowanie trzech Jetson Orin Nano
---

Jetson1 wersja Jetson Orin Developer Kit 6.2.1

Jetson2 - wersja Jetson Orin Nano Developer Kit 5.1.3

Jetson3 - wersja Jetson Orin Developer Kit 5.1.3


## Postępy po bootwaniu

Jetson3 - instalacja VScode

Jetson1 - instalacja VScode, przeglądarka

  
## Kwestie podziału etapu II - modele i ich walidacja

Etap - Model rozpoznawania obiektu

Etap - Operacje Elektroniką

  
## Uczenie modelu

### Testowanie i porównanie

Wykorzystanie modeli między innymi YOLO. Ustalenie typów obrazu do uczenia modeli - podział ludzie, pojazdy. Sprawdzenie różnych modeli oraz jak działają pod kątem jakości. Ewentualne douczanie

---

### Kryteria klasyfikacji unikalnego obiektu:
kształt (sylwetka), kolorystyka

### Wybór modelu najlepszego (ewentualnie do 2 max. zadowalających)

Wstawienie najlepiej rozpoznającego modelu (rozponanie osoby z różnych perspektyw)

---

## Elektronika

Proste podpięcia - np. kamery do jetson-ów

"Złaczenie" modeli do jetsonów i ich konfiguracja.

próbny film do rozpoznawania obrazów

  

wykorzystanie renode'a do synchronizacji przetworzeń kilku jetsonów

  

Rozwiązywanie potencjalnych problemów końcowych

  

## Walidacja działania systemu jetsonów względem założeń początkowych

  

# Przy pomyślnej walidacji zakończenie projektu