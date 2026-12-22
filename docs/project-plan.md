# Project 3 — plan do oddania

**Pytanie badawcze:** czy GAT odróżnia dzieci urodzone przedwcześnie od urodzonych o czasie na podstawie konektomów z dMRI i które połączenia wpływają na jego predykcje? Wszystkie porównania końcowe oprzemy na jednej kohorcie dHCP Release 2. Zakres projektu opisują [strony 5–6 PDF-u](../Projects2026.pdf#page=5).

## 1. Pierwszy konektom i wizualizacja

**Gotowe dla jednej sesji.** Macierz z 49 regionami Draw-EM zawiera 259 połączeń między regionami, zbudowanych z 6 381 trajektorii. Co najmniej jedno połączenie ma 43 regiony. Krawędź waży tyle, ile trajektorii ją tworzy. Model 3D pokazuje 35 krawędzi o największej liczbie trajektorii i przykładowe przebiegi traktografii.

```bash
uv run --locked --extra connectome python scripts/run_connectome.py
```

Wyniki są lokalnie w `outputs/release2-connectome/`. Otwórz `connectome-3d.html` dla modelu 3D, `registration-qc.png` dla przekrojów rejestracji, `connectome.csv` dla macierzy i `qc.json` dla parametrów oraz liczebności. Skrypt zapisuje także listę krawędzi, trajektorie w formacie TrackVis i mapy FA, MD, AD oraz RD w przestrzeni DWI.

Użyliśmy transformacji FLIRT dostarczonej przez dHCP. Dopasowanie tensora wykorzystuje pomiary z b = 0, 400 i 1000 s/mm². Pilotażowa traktografia deterministyczna CSA wykorzystuje b = 0 i 2600 s/mm², z punktami startowymi w istocie białej. Po filtrowaniu długości do 10–120 mm oba końce udało się przypisać do regionów dla 45,3% trajektorii przy promieniu 2 mm. Do grafu weszły trajektorie przypisane do dwóch różnych regionów. Nazwy i identyfikatory regionów pochodzą z [tablicy Draw-EM](https://github.com/MIRTK/DrawEM/blob/37a94ad629f6525675f06a45bed83bad04b544a5/label_names/all_labels.csv).

## 2. Kohorta i przetwarzanie obrazów

- Połączyć metadane uczestników i sesji z manifestami pakietów dMRI i anatomii. Wyznaczyć etykietę z wieku ciążowego przy urodzeniu (`<37 tygodni` oznacza wcześniactwo). Policzyć liczebności klas oraz rozkłady wieku postmenstruacyjnego przy skanowaniu (PMA) i płci. Ustalić regułę wyboru sesji i sposób kontroli PMA przed oceną modeli.
- Pobrać potrzebne pliki partiami. Przeprowadzić kontrolę jakości obrazów, masek, rejestracji i traktografii. Zapisać przyczyny wykluczeń. Na pierwszej partii zmierzyć czas i rozmiar danych, aby zaplanować przetwarzanie całej kohorty.
- Na pierwszej partii sprawdzić wrażliwość grafów na regułę przypisywania końców. Porównać odsetek przypisanych końców, liczbę regionów z krawędziami oraz pokrycie połączeń między półkulami. Ustalić parametry przed przetwarzaniem całej kohorty.
- Obliczyć mapy FA, MD, AD i RD. Wyznaczyć cechy dyfuzyjne regionów i połączeń oraz pomiary wybranych pęczków istoty białej, które można powtarzalnie rozpoznać. Zapisać graf regionalny i graf oparty na cechach pęczków.

**Gotowe, gdy** każda zakwalifikowana sesja ma sprawdzone metadane, komplet cech i wynik kontroli jakości, a raport pokazuje liczebność kohorty przed i po wykluczeniach.

## 3. Porównanie modeli

- Porównać klasyczny model na cechach dyfuzyjnych i traktowych, model oparty na mapach dyfuzyjnych oraz GCN i GAT. Dla modelu obrazowego punktem wyjścia może być klasyfikator wykorzystujący cechy z przestrzennie dopasowanych map FA i MD.
- Użyć tych samych podziałów według dzieci we wszystkich porównaniach. Wszystkie sesje jednego dziecka muszą trafić do tej samej części podziału. Skalowanie, dobór cech, strojenie i wybór progu wykonywać na danych treningowych danego podziału.
- Sprawdzić model oparty na samym PMA i powtórzyć główne porównanie w grupach o porównywalnym PMA, jeśli pozwoli na to liczebność. Ocenić wpływ płci i parametrów akwizycji, jeśli są dostępne. Wiek ciążowy przy urodzeniu służy do wyznaczenia etykiety, więc nie trafia do predyktorów.

**Gotowe, gdy** jedna tabela porównuje modele i reprezentacje grafowe na tych samych danych testowych, podając ROC-AUC, balanced accuracy, czułość, swoistość i F1.

## 4. Wyjaśnienia predykcji

- Na odłożonych dzieciach porównać wagi uwagi GAT z wyjaśnieniami uzyskanymi za pomocą metody grafowej i atrybucji cech. Sprawdzić, o ile zmienia się predykcja po usunięciu wysoko ocenionych połączeń w porównaniu z usunięciem tylu samo losowych połączeń.
- Ocenić powtarzalność ważnych regionów, krawędzi i pęczków między podziałami walidacji. Pokazać wybrane wyniki na anatomii 3D i zestawić je z przykładem, w którym model się myli.

**Gotowe, gdy** raport pokazuje wpływ wskazanych połączeń na predykcję oraz ich powtarzalność, a wizualizacje pozwalają zlokalizować je na mózgu.

## 5. Oddanie i prezentacja

- Udokumentować wersję danych, kryteria kontroli jakości, parametry i komendy uruchomienia. Złożyć końcowy raport i demonstrację w kolejności obraz dyfuzyjny, konektom, porównanie modeli, wyjaśnienie predykcji.
- Podsumować wyniki razem z ograniczeniami kohorty, kontrolą PMA i zakresem wniosków z traktografii.

**Gotowe, gdy** zespół potrafi odtworzyć wynik dla sesji przykładowej i wskazać w raporcie dane, podziały oraz ustawienia, z których pochodzą tabela i wizualizacje.
