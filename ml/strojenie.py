"""Strojenie drzewa decyzyjnego na treningu z Z4 — zadanie Z5.

Wybór parametrów robimy wyłącznie walidacją krzyżową na treningu
(StratifiedGroupKFold: identyczne wejścia zawsze w jednym foldzie).
Metryka wyboru, macro-F1, jest ustalona z góry. Zbiór testowy z
ml/podzial.json pozostaje nietknięty do Z6.

Uruchom: .venv/Scripts/python.exe ml/strojenie.py
Wyniki: ml/wyniki_cv.csv, ml/model.joblib, ml/model_info.json,
        ml/glebokosc.png, ml/roc.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # rysowanie bez okna — działa też w terminalu

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import (balanced_accuracy_score,  # noqa: E402
                             classification_report,
                             confusion_matrix,
                             f1_score,
                             roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV,  # noqa: E402
                                     StratifiedGroupKFold,
                                     cross_val_predict)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "se"))
from silnik import wczytaj_baze  # noqa: E402

SEED = 42
FOLDY = 5
METRYKA = "f1_macro"
TOLERANCJA_REMISU = 1e-3  # różnica CV, przy której uznajemy remis

PLIK_BAZY = ROOT / "wiedza" / "moja_dziedzina.json"
PLIK_DANYCH = ROOT / "ml" / "dane.csv"
PLIK_PODZIALU = ROOT / "ml" / "podzial.json"
PLIK_WYNIKOW = ROOT / "ml" / "wyniki_cv.csv"
PLIK_MODELU = ROOT / "ml" / "model.joblib"
PLIK_INFO = ROOT / "ml" / "model_info.json"
PLIK_GLEBOKOSCI = ROOT / "ml" / "glebokosc.png"
PLIK_ROC = ROOT / "ml" / "roc.png"

SIATKA = {
    "drzewo__max_depth": [2, 3, 4, 5, 6, 8, None],
    "drzewo__min_samples_leaf": [1, 5, 10],
}


def cechy_wejsciowe(baza):
    """Cechy X — bez atrybutów typu 'wniosek' i bez kolumn technicznych."""
    return [n for n, opis in baza["atrybuty"].items()
            if opis["typ"] in {"liczba", "wybor"}]


def zbuduj_model(baza, cechy):
    """Kodowanie kategorii i drzewo w jednym Pipeline; fit tylko w foldzie."""
    symboliczne = [n for n in cechy
                   if baza["atrybuty"][n]["typ"] != "liczba"]
    kod = ColumnTransformer(
        [("sym", OneHotEncoder(handle_unknown="ignore"), symboliczne)],
        remainder="passthrough",  # liczby bez zmian — drzewo samo znajdzie próg
    )
    return Pipeline([
        ("kod", kod),
        ("drzewo", DecisionTreeClassifier(criterion="gini",
                                          random_state=SEED)),
    ])


def wczytaj_trening(df, podzial):
    """Wiersze treningowe z Z4; test zostaje zamknięty do Z6."""
    trening_id = set(podzial["trening_id"])
    test_id = set(podzial["test_id"])
    if trening_id & test_id:
        raise ValueError("Ten sam wiersz w treningu i teście")
    trening = df[df["sample_id"].isin(trening_id)].reset_index(drop=True)
    if set(trening["sample_id"]) & test_id:
        raise ValueError("Do strojenia trafiły wiersze testowe")
    if len(trening) != len(trening_id):
        raise ValueError("Liczba wierszy treningu nie zgadza się z podzial.json")
    grupy = trening[podzial["klucz_grupy"]].astype(str).agg("|".join, axis=1)
    return trening, grupy


def klucz_zlaczenia(parametry):
    """Prostszy model wygrywa remis: mniejsza głębokość, większy liść."""
    return (parametry["max_depth"] if parametry["max_depth"] is not None
            else 10 ** 6,
            -parametry["min_samples_leaf"])


def wybierz_najlepszy(szukaj, cv):
    """Najwyższa średnia CV; przy remisie prostsze drzewo (mniej liści)."""
    tabela = pd.DataFrame({
        "max_depth": [0 if p is None else p
                      for p in cv["param_drzewo__max_depth"]],
        "min_samples_leaf": cv["param_drzewo__min_samples_leaf"],
        "f1_trening": cv["mean_train_score"],
        "f1_cv_srednia": cv["mean_test_score"],
        "f1_cv_odchylenie": cv["std_test_score"],
    }).sort_values(["f1_cv_srednia", "max_depth", "min_samples_leaf"],
                   ascending=[False, True, False], ignore_index=True)
    tabela["max_depth"] = tabela["max_depth"].replace(0, None)

    najlepsza = tabela["f1_cv_srednia"].iloc[0]
    remisy = tabela[tabela["f1_cv_srednia"] >= najlepsza - TOLERANCJA_REMISU]
    wybrany = min(
        remisy.itertuples(),
        key=lambda w: klucz_zlaczenia({"max_depth": w.max_depth,
                                      "min_samples_leaf": w.min_samples_leaf}))
    parametry = {"max_depth": wybrany.max_depth,
                 "min_samples_leaf": int(wybrany.min_samples_leaf)}
    return tabela, parametry, len(remisy)


def predykcje_oof(model, X, y, grupy, cv):
    """Out-of-fold: każdy wiersz przewidziany przez model wytrenowany bez jego folda."""
    y_pred = cross_val_predict(model, X, y, groups=grupy, cv=cv, n_jobs=-1)
    y_proba = cross_val_predict(model, X, y, groups=grupy, cv=cv, n_jobs=-1,
                                method="predict_proba")
    return y_pred, y_proba


def rysuj_glebokosc(tabela, wybrany, min_leaf):
    """macro-F1 na treningu i w CV względem max_depth (min_samples_leaf stały)."""
    pod = tabela[tabela["min_samples_leaf"] == min_leaf].sort_values(
        "max_depth", na_position="last")
    etykiety = ["bez limitu" if d is None else str(int(d))
                for d in pod["max_depth"]]
    x = np.arange(len(pod))
    srednia, odchylenie = pod["f1_cv_srednia"].to_numpy(), pod["f1_cv_odchylenie"].to_numpy()

    plt.figure(figsize=(9, 5))
    plt.plot(x, pod["f1_trening"], "o-", label="trening", color="#3973BA")
    plt.plot(x, srednia, "s-", label="walidacja (CV)", color="#D05A2B")
    plt.fill_between(x, srednia - odchylenie, srednia + odchylenie,
                     color="#D05A2B", alpha=0.18)
    indeks = int(x[list(pod["max_depth"].values).index(wybrany["max_depth"])])
    plt.axvline(indeks, color="gray", linestyle="--", linewidth=1,
                label=f"wybór: max_depth={etykiety[indeks]}")
    plt.xticks(x, etykiety)
    plt.xlabel("max_depth (min_samples_leaf = %d)" % min_leaf)
    plt.ylabel("macro-F1")
    plt.title("Głębokość drzewa a wynik: trening vs walidacja krzyżowa")
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLIK_GLEBOKOSCI, dpi=160)
    plt.close()


def rysuj_roc(klasa, y, y_proba, klasy):
    """ROC one-vs-rest dla jednej klasy z predykcji out-of-fold."""
    y_bin = (y == klasa).astype(int)
    proba = y_proba[:, klasy.index(klasa)]
    fpr, tpr, _ = roc_curve(y_bin, proba)
    auc = roc_auc_score(y_bin, proba)
    support = int(y_bin.sum())

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color="#3973BA", lw=2,
             label=f"{klasa} (OvR), AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="losowy model")
    plt.xlabel("odsetek fałszywych alarmów (FPR)")
    plt.ylabel("czułość (TPR)")
    plt.title(f"ROC {klasa} (one-vs-rest), support = {support}")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLIK_ROC, dpi=160)
    plt.close()
    return {"klasa": klasa, "strategia": "one-vs-rest", "support": support,
            "auc": round(float(auc), 4), "zbior": "CV out-of-fold (trening)"}


def main():
    baza = wczytaj_baze(PLIK_BAZY)
    cel = baza["cel"]
    cechy = cechy_wejsciowe(baza)
    df = pd.read_csv(PLIK_DANYCH)
    podzial = json.loads(PLIK_PODZIALU.read_text(encoding="utf-8"))
    trening, grupy = wczytaj_trening(df, podzial)

    X = trening[cechy]
    y = trening[cel]
    cv = StratifiedGroupKFold(n_splits=FOLDY, shuffle=True, random_state=SEED)

    szukaj = GridSearchCV(zbuduj_model(baza, cechy), SIATKA, scoring=METRYKA,
                          cv=cv, return_train_score=True, n_jobs=-1)
    szukaj.fit(X, y, groups=grupy)

    tabela, wybrany, liczba_remisow = wybierz_najlepszy(szukaj, szukaj.cv_results_)
    tabela.to_csv(PLIK_WYNIKOW, index=False, float_format="%.4f")

    model = zbuduj_model(baza, cechy)
    model.set_params(**{"drzewo__max_depth": wybrany["max_depth"],
                        "drzewo__min_samples_leaf": wybrany["min_samples_leaf"]})
    model.fit(X, y)
    drzewo = model.named_steps["drzewo"]
    joblib.dump(model, PLIK_MODELU)

    y_pred, y_proba = predykcje_oof(model, X, y, grupy, cv)
    klasy = [str(k) for k in drzewo.classes_]
    raport = classification_report(y, y_pred, output_dict=True, zero_division=0)
    etykiety = sorted(set(y))

    f1_oof = f1_score(y, y_pred, average="macro")
    bal_acc = balanced_accuracy_score(y, y_pred)
    najslabsza = min(klasy, key=lambda k: raport[k]["f1-score"])
    roc = rysuj_roc(najslabsza, y.to_numpy(), y_proba, klasy)

    wiersz = tabela[tabela["max_depth"].eq(wybrany["max_depth"]) &
                    tabela["min_samples_leaf"].eq(wybrany["min_samples_leaf"])].iloc[0]
    rysuj_glebokosc(tabela, wybrany, wybrany["min_samples_leaf"])

    info = {
        "wybrane_parametry": wybrany,
        "metryka_wyboru": METRYKA,
        "f1_macro_cv": {"srednia": round(float(wiersz["f1_cv_srednia"]), 4),
                        "odchylenie": round(float(wiersz["f1_cv_odchylenie"]), 4)},
        "f1_macro_trening": round(float(wiersz["f1_trening"]), 4),
        "f1_macro_oof": round(float(f1_oof), 4),
        "balanced_accuracy_oof": round(float(bal_acc), 4),
        "liczba_lisci": int(drzewo.get_n_leaves()),
        "faktyczna_glebokosc": int(drzewo.tree_.max_depth),
        "liczba_ustawien": int(len(tabela)),
        "liczba_remisow": int(liczba_remisow),
        "klasy": klasy,
        "raport_klas": {k: {m: round(float(v), 4) for m, v in raport[k].items()}
                        for k in klasy},
        "macierz_pomylek": {
            "etykiety": [str(e) for e in etykiety],
            "wiersze_prawda_kolumny_predykcja": confusion_matrix(y, y_pred).tolist(),
        },
        "roc": roc,
        "foldy": FOLDY,
        "ziarno": SEED,
        "test": "zamknięty do Z6",
    }
    PLIK_INFO.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")

    print(f"Trening: {len(trening)} wierszy, {grupy.nunique()} grup, "
          f"{FOLDY} foldów")
    print(f"Ustawień: {len(tabela)} (remisy przy szczycie: {liczba_remisow})")
    print("Wybór:", wybrany)
    print(f"macro-F1 CV: {info['f1_macro_cv']['srednia']:.4f} "
          f"± {info['f1_macro_cv']['odchylenie']:.4f}")
    print()
    print(classification_report(y, y_pred, zero_division=0))
    print(f"macro-F1 (OOF): {f1_oof:.4f}   balanced accuracy: {bal_acc:.4f}")
    print("Macierz pomyłek (wiersze: prawda, kolumny: predykcja), "
          f"etykiety: {etykiety}")
    print(confusion_matrix(y, y_pred))
    print(f"ROC: {roc['klasa']}, AUC={roc['auc']:.4f}, support={roc['support']}")
    print(f"Zapisano: {PLIK_WYNIKOW.name}, {PLIK_MODELU.name}, "
          f"{PLIK_INFO.name}, {PLIK_GLEBOKOSCI.name}, {PLIK_ROC.name}")


if __name__ == "__main__":
    main()
