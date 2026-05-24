import os
from datetime import datetime

import numpy as np
import pandas as pd
import algorithm
import time

CSV_FILE_INPUT = "credit_card_15k.csv"
#CSV_FILE_INPUT = "iris_konflikty.csv"
OUTPUT_FILE = "output.csv"


def log(msg, fh):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"{ts} | {msg}"
    print(line)
    fh.write(line + "\n")
    fh.flush()


def log_raw(msg, fh):
    print(msg)
    fh.write(msg + "\n")
    fh.flush()


def format_interval(x):
    a, b = x

    def f(v):
        if v == -np.inf:
            return "-inf"
        if v == np.inf:
            return "inf"
        return str(float(v))

    return f"[{f(a)}, {f(b)})"


def conflict_report(df, title, fh):
    decision_col = df.columns[-1]
    feature_cols = list(df.columns[:-1])

    if title:
        log(title, fh)

    grouped = df.groupby(feature_cols, sort=False, dropna=False)

    conflict_rows = 0
    decision_values = df[decision_col].to_numpy()

    for idxs in grouped.indices.values():
        if len(idxs) <= 1:
            continue

        decisions = decision_values[idxs]

        if not (decisions == decisions[0]).all():
            conflict_rows += len(idxs)
            log_raw(", ".join(map(str, idxs)), fh)

    log(f"Liczba konfliktujących wierszy: {conflict_rows}", fh)
    return conflict_rows


def chi_square_score(df):
    decision_col = df.columns[-1]
    feature_cols = list(df.columns[:-1])

    if len(feature_cols) == 0:
        return 0.0, 0.0

    table = pd.crosstab([df[c] for c in feature_cols], df[decision_col])
    obs = table.to_numpy(dtype=float)
    total = obs.sum()

    if total == 0:
        return 0.0, 0.0

    row_sum = obs.sum(axis=1, keepdims=True)
    col_sum = obs.sum(axis=0, keepdims=True)
    exp = row_sum @ col_sum / total

    mask = exp > 0
    chi2 = (((obs - exp) ** 2) / exp)[mask].sum()

    r, c = obs.shape
    denom = total * max(1, min(r - 1, c - 1))
    cramers_v = float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0

    return float(chi2), cramers_v


def main():
    os.makedirs("logs", exist_ok=True)
    log_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S.log")
    log_path = os.path.join("logs", log_name)

    with open(log_path, "w", encoding="utf-8") as fh:
        input_df = pd.read_csv(CSV_FILE_INPUT)

        log(f"Załadowano plik {CSV_FILE_INPUT}", fh)
        log("Konflikty przed dyskretyzacją:", fh)
        conflict_report(input_df, "", fh)
        log("", fh)

        log("Wykonuję algorytm dyskretyzujący:", fh)
        start = time.perf_counter()
        result_df = algorithm.discretization(input_df)
        end = time.perf_counter()

        algorithm_time = end - start
        log(f"Algorytm zajął: {algorithm_time:.6f} sekund", fh)
        log("", fh)

        if not isinstance(result_df, pd.DataFrame):
            raise SystemExit("BŁĄD: algorytm nie zwrócił pandas DataFrame.")

        if result_df.shape != input_df.shape:
            raise SystemExit(
                f"BŁĄD: inny shape. Input={input_df.shape}, output={result_df.shape}"
            )

        if not result_df.columns.equals(input_df.columns):
            raise SystemExit("BŁĄD: inne kolumny w wyjściu niż w wejściu.")

        if not result_df.index.equals(input_df.index):
            raise SystemExit("BŁĄD: zmieniony index lub kolejność wierszy.")

        decision_col = input_df.columns[-1]
        if not result_df[decision_col].equals(input_df[decision_col]):
            raise SystemExit("BŁĄD: zmieniona kolumna decyzyjna.")


        # SPRAWDZENIE CZY PRZEDZIAŁY SĄ ZGODNE Z ETYKIETAMI 
        feature_cols = input_df.columns[:-1]
        for col in feature_cols:
            res_col = result_df[col].to_numpy()
            inp_col = input_df[col].to_numpy()

            for i, cell in enumerate(res_col):
                if not isinstance(cell, tuple) or len(cell) != 2:
                    idx = input_df.index[i]
                    raise SystemExit(f"BŁĄD: komórka {idx}, {col} nie jest tuple.")

            left_bounds = np.array([c[0] for c in res_col], dtype=float)
            right_bounds = np.array([c[1] for c in res_col], dtype=float)

            valid = (left_bounds <= inp_col) & (inp_col < right_bounds)
            if not valid.all():
                bad_i = np.where(~valid)[0][0]
                idx = input_df.index[bad_i]
                cell = res_col[bad_i]
                value = inp_col[bad_i]
                raise SystemExit(
                    f"BŁĄD: wartość {value} nie należy do przedziału {cell} "
                    f"w komórce {idx}, {col}."
                )

        log("Konflikty po dyskretyzacji:", fh)
        conflict_report(result_df, "", fh)
        log("", fh)
        
        log("Obliczanie chi2 i Cramer's V:", fh)
        chi2, v = chi_square_score(result_df)
        log(f"Chi2: {chi2:.6f}", fh)
        log(f"Cramer's V: {v:.6f}", fh)
        log("", fh)

        for col in feature_cols:
            col_intervals = result_df[col].nunique()
            log(f"Liczba przedziałów dla kolumny {col}: {col_intervals}", fh)

        total_intervals = sum(result_df[col].nunique() for col in feature_cols)
        log(f"Liczba przedziałów: {total_intervals}", fh)
        log("", fh)

        output_df = result_df.copy()
        for col in feature_cols:
            output_df[col] = output_df[col].map(format_interval)

        output_df.to_csv(OUTPUT_FILE, index=False)
        log(f"Zapisano wynik do {OUTPUT_FILE}", fh)


if __name__ == "__main__":
    main()