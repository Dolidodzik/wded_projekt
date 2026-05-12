def discretization(df):
    """
    algorithm.py:
    0. musi miec funkcję def discretization(df):
    1. ona dokonuje dyskretyzacji danych pod wzgledem najlepszego dopasowania do parametru decyzyjnego, majac jak najwiecej cięć, w jak najszybszym czasie
    2. jako argument dostaje pandasową ramkę danych mającą indexy - na pewno będzie ona miała przynajmniej jedną kolumnę ilościową (dowolne numeryczne pandasowe dtypes, najczesciej float32/64, ewentualnie int32/64) i dokładnie jedną kolumnę decyzyjną typu "str", która dzieli na klasy (tak jak "variety" w iris.csv). One napewno będą, nie trzeba tego sprawdzać. Wiadomo też, że decyzyjna to będzie ostatnia kolumna, a wszystkie pozostałe to kolumny liczbowe warunkowe. 
    3. ta funkcja musi zwrócić dla wszystkich możliwych poprawnych danych:
    3.1 zdyskretyzowaną ramkę danych (wszystkie kolumny ilościowe -> jakościowe (krotki), konkretne nazwy powstałych klas są dowolne), kolejność rzędów musi być taka jak w oryginale, nazwy kolumn muszą zostać jak w oryginale, zgodnie z tym co jest w pdf.
    Nie zwracamy słownika który opisuje jakie są cięcia - te krotki są zawarte w zwracanej ramce danych.

    np. jakis przykladowy output by był taki:
    df = pd.DataFrame({
        "sepal_length": [(-math.inf, 2), (2, 5), (5, math.inf)],
        ...
        ...
    })

    i taki output opisuje takie przedziały/cięcia:
    (-inf, 2)
    <2, 5)
    <5, +inf)

    LEWOSTRONNIE DOMKIETE
    
    Kolejność i ilość rzędów musi być taka jak w oryginale, nazwy kolumn muszą zostać jak w oryginale, zgodnie z tym co jest w pdf - niemożna kasować konfliktów.
    Indexy muszą zostać takie jak w oryginale.
    """
    out_df = df.copy()

    # napisalem losowe petle co zajmuja czas tylko, do usuniecia
    for idx, row in df.iterrows():
        for idx, row in df.iterrows():
            pass

    return out_df