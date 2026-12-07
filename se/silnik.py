"""Silnik wnioskujący — do uzupełnienia na spotkaniu 2. Miejsca do uzupełnienia oznaczono TODO."""
import json
import operator
from pathlib import Path

OPERATORY = {
    "==": operator.eq, "!=": operator.ne,
    ">": operator.gt, ">=": operator.ge,
    "<": operator.lt, "<=": operator.le,
}


def wczytaj_baze(sciezka):
    return json.loads(Path(sciezka).read_text(encoding="utf-8-sig"))


def warunek_spelniony(warunek, fakty):
    """warunek to lista [atrybut, operator, wartość], np. ["temperatura", ">", 22]."""
    atrybut, op, wartosc = warunek
    return atrybut in fakty and fakty[atrybut] is not None and OPERATORY[op](fakty[atrybut], wartosc)


def regula_spelniona(regula, fakty):
    return all(warunek_spelniony(warunek, fakty) for warunek in regula["jesli"])


def wnioskuj_w_przod(baza, fakty):
    """Zwraca (fakty po wnioskowaniu, lista id odpalonych reguł)."""
    fakty = dict(fakty)
    slad = []
    zmiana = True
    while zmiana:
        zmiana = False
        for regula in baza["reguly"]:
            atrybut, wartosc = regula["to"]
            if atrybut not in fakty and regula_spelniona(regula, fakty):
                fakty[atrybut] = wartosc
                slad.append(regula["id"])
                zmiana = True
    return fakty, slad


def wnioskuj_wstecz(baza, cel, fakty, zapytaj, slad=None, powod=None):
    """Ustala wartość atrybutu `cel`. Brakujące dane pobiera funkcją zapytaj(atrybut, powod)."""
    if slad is None:
        slad = []
    if cel in fakty:                                   # już wiemy — nie pytamy drugi raz
        return fakty[cel]
    if cel not in baza["atrybuty"]:
        raise ValueError(f"Niezadeklarowany atrybut: {cel}")

    reguly = [r for r in baza["reguly"] if r["to"][0] == cel]

    # Wniosek bez reguł to luka w bazie: nie pytamy użytkownika o gotową decyzję.
    if not reguly and baza["atrybuty"][cel]["typ"] == "wniosek":
        fakty[cel] = None
        return None

    if not reguly:
        fakty[cel] = zapytaj(cel, powod)
        return fakty[cel]

    for regula in reguly:
        spelniona = True
        for atrybut, op, wartosc in regula["jesli"]:
            znana = wnioskuj_wstecz(baza, atrybut, fakty, zapytaj, slad, regula)
            if znana is None or not OPERATORY[op](znana, wartosc):
                spelniona = False
                break
        if spelniona:
            fakty[cel] = regula["to"][1]
            slad.append(regula["id"])
            return fakty[cel]

    fakty[cel] = None
    return None


def zapytaj_konsola(baza):
    """Pytanie w konsoli. Sprawdza odpowiedź, bo literówka („Tak”, „popoludnie”) dałaby ciche None."""
    def zapytaj(atrybut, powod):
        opis = baza["atrybuty"].get(atrybut, {})
        podpowiedz = f" ({'/'.join(opis['wartosci'])})" if "wartosci" in opis else ""
        while True:
            odp = input(f"{opis.get('pytanie', atrybut)}{podpowiedz} ").strip()
            if odp == "?":
                if isinstance(powod, dict):
                    print("   Pytam, bo sprawdzam regułę:", opisz_regule(powod))
                else:
                    print("   Pytam, bo potrzebuję tej wartości.")
                continue
            if opis.get("typ") == "liczba":
                try:
                    return float(odp.replace(",", "."))
                except ValueError:
                    print("   Podaj liczbę.")
                    continue
            if "wartosci" in opis and odp not in opis["wartosci"]:
                print("   Dozwolone:", ", ".join(opis["wartosci"]))
                continue
            return odp
    return zapytaj


def opisz_regule(regula):
    """Opis reguły w formacie: R1: JEŚLI a op w TO atr = 'wart'."""
    warunki = " ORAZ ".join(f"{a} {op} {w!r}" for a, op, w in regula["jesli"])
    atrybut, wartosc = regula["to"]
    return f"{regula['id']}: JEŚLI {warunki} TO {atrybut} = {wartosc!r}"


def wyjasnij_jak(baza, slad):
    """Zwraca listę kroków wyjaśniających 'jak?' na podstawie śladu reguł."""
    po_id = {r["id"]: r for r in baza["reguly"]}
    kroki = []
    for nr, id_reguly in enumerate(slad, start=1):
        regula = po_id.get(id_reguly)
        if not isinstance(regula, dict):
            continue
        kroki.append(f"{nr}. {opisz_regule(regula)}\n   → {regula.get('metafora', '')}")
    return kroki


def coto(baza, slad):
    """Zwraca opis 'co to?' z ostatniej reguły śladu, która ma pole 'coto'."""
    po_id = {r["id"]: r for r in baza["reguly"]}
    wynik = None
    for id_reguly in slad or []:
        regula = po_id.get(id_reguly)
        if isinstance(regula, dict) and str(regula.get("coto", "")).strip():
            wynik = regula["coto"]
    return wynik


if __name__ == "__main__":
    # Część 5 instrukcji: tu podmieniasz plik bazy i przykładowe fakty na swoje.
    PLIK_BAZY = Path(__file__).parent.parent / "wiedza" / "moja_dziedzina.json"
    FAKTY = {"preferowany_obszar": "programowanie", "ocena_matematyki": 4.2, "tryb_pracy": "zespolowy", "znajomosc_programowania": "podstawowa"}

    baza = wczytaj_baze(PLIK_BAZY)
    cel = baza["cel"]

    print("=== Wnioskowanie w przód ===")
    fakty, slad = wnioskuj_w_przod(baza, FAKTY)
    print("Wynik:", fakty.get(cel), "| reguły:", " -> ".join(slad))

    print("\n=== Wnioskowanie wstecz ===")
    slad = []
    print("Polecam:", wnioskuj_wstecz(baza, cel, {}, zapytaj_konsola(baza), slad))
    print("Reguły:", " -> ".join(slad))

