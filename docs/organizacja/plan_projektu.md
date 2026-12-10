# Plan projektu

Przeniesione z głównego README.

## Cel projektu

Projekt ma za zadanie doprowadzenie do rozpoznawania unikalnych obiektów z obrazu kamer na różnych urządzeniach NVIDIA Jetson, wykorzystując ustalony model widzenia komputerowego oraz technologię Antmicro Renode do rozpoznawania jednego obiektu mimo różnych osadzeń obrazu obiektu.

## Kwestie podziału etapu II – modele i ich walidacja

- Etap – Model rozpoznawania obiektu
- Etap – Operacje Elektroniką

## Uczenie modelu

### Testowanie i porównanie

Wykorzystanie modeli między innymi YOLO. Ustalenie typów obrazu do uczenia modeli – podział ludzie, pojazdy. Sprawdzenie różnych modeli oraz jak działają pod kątem jakości. Ewentualne douczanie.

### Kryteria klasyfikacji unikalnego obiektu

Kształt (sylwetka), kolorystyka.

### Wybór modelu najlepszego (ewentualnie do 2 max. zadowalających)

Wstawienie najlepiej rozpoznającego modelu (rozpoznanie osoby z różnych perspektyw).

## Elektronika

- Proste podpięcia – np. kamery do Jetsonów
- „Złączenie” modeli do Jetsonów i ich konfiguracja
- Próbny film do rozpoznawania obrazów
- Wykorzystanie Renode'a do synchronizacji przetworzeń kilku Jetsonów
- Rozwiązywanie potencjalnych problemów końcowych

## Walidacja działania systemu Jetsonów względem założeń początkowych

Przy pomyślnej walidacji – zakończenie projektu.
