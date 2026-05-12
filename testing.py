'''
podane .csv ma miec 1 lub wiecej kolumn tylko liczbowych
podane .csv ma miec dokładnie 1 kolumne decyzyjna np. "variety" dla iris

przykład poprawnej .csv:

# source https://gist.github.com/netj/8836201
"sepal_length","sepal_width","petal_length","petal_width","variety"
5.1,3.5,1.4,.2,"Setosa"
4.9,3,1.4,.2,"Setosa"
'''

import pandas as pd
import algorithm
import time

CSV_FILE_INPUT = "iris.csv"
CSV_FILE_OUTPUT = "output.csv"

input_df = pd.read_csv(CSV_FILE_INPUT)
print(f"Załadowano plik {CSV_FILE_INPUT}")
print(input_df)
print(input_df.dtypes)

print("\n===============\n")
print("wykonuję algorytm dyskretyzujacy:")
start = time.perf_counter()
result_df = algorithm.discretization(input_df)
end = time.perf_counter()

algorithm_time = end - start
print(f"algorytm zajął: {algorithm_time:.6f} sekund")

print("\nZdyskretyzowana ramka danych:")
print(result_df)
print(result_df.dtypes)

# sprawdzenie tego co w pdf, żeby było wszystko to co jest w pdf:

# 0. sprawdzenie i odrzucenie algorytmu który nie spełnia reguły poprawności algorytmu z pdf odpowiedni handling tego
# 1. wypisanie konfliktow tak jak jest w pdf
# 2. wypisanie liczby konfliktow tak jak jest w pdf

# Sprawdzenie algo dyskretyzującego po:
# Liczbie przedziałów
# Czasie wykonania
# Ilości konfliktów