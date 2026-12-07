# Z5 – uzasadniony wybór modelu

System wspomagający wybór ścieżki specjalizacji na studiach (IWiMU, laboratorium 5).
Kontynuacja Z4: dane i podział pochodzą z poprzedniego etapu.

## Struktura

- `ml/dane.csv`, `ml/podzial.json` – dane i podział z Z4 (trening 640 / test 160)
- `ml/strojenie.py` – strojenie GridSearchCV (StratifiedGroupKFold, 5 foldów, `f1_macro`)
- `ml/wyniki_cv.csv` – wyniki wszystkich 21 ustawień (trening, CV średnia ± odchylenie)
- `ml/glebokosc.png`, `ml/roc.png` – wykres głębokości i krzywa ROC (OvR)
- `ml/model.joblib` – zamrożony Pipeline (kodowanie + drzewo)
- `ml/model_info.json` – parametry, raport klas OOF, macierz pomyłek, ROC, lista klas
- `se/`, `wiedza/` – silnik i baza wiedzy z wcześniejszych etapów

## Uruchomienie

```text
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install scikit-learn joblib pandas matplotlib
.venv/Scripts/python ml/strojenie.py
```

## Wybrany model

`DecisionTreeClassifier(criterion="gini")` w Pipeline z `OneHotEncoder`,
`max_depth = 5`, `min_samples_leaf = 5` (11 liści).

Uzasadnienie: najwyższe macro-F1 z walidacji krzyżowej = **0,9473 ± 0,1053**.
Na szczycie remisuje 8 ustawień, więc wybrano model prostszy (mniejsza głębokość,
większy liść). Mniejsza głębokość niedoucza (dla 2–4 CV spada do 0,45–0,89),
większa nie poprawia walidacji. Na predykcjach out-of-fold:
macro-F1 = 0,9606, balanced accuracy = 0,9609; najsłabsza klasa to DATA SCIENCE
(recall 0,805) mylona z BACKEND.

Zbiór testowy z `ml/podzial.json` pozostaje zamknięty do Z6.
