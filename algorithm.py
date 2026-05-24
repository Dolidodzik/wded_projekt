import numpy as np
import pandas as pd


def discretization(df):
    out_df = df.copy()

    decision_col = df.columns[-1]
    feature_cols = df.iloc[:, :-1].select_dtypes(include="number").columns

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[decision_col].to_numpy()

    n = len(df)

    # ============================
    # PARAMETRY
    # ============================
    EXACT_LIMIT = 5000
    MAX_PAIRS_LARGE = 300_000
    MAX_CUTS_PER_COL_SMALL = 64
    MAX_CUTS_PER_COL_LARGE = 32

    if n <= EXACT_LIMIT:
        max_pairs = None
        max_cuts_per_col = MAX_CUTS_PER_COL_SMALL
    else:
        max_pairs = MAX_PAIRS_LARGE
        max_cuts_per_col = MAX_CUTS_PER_COL_LARGE

    def intervals_from_cuts(cuts):
        if len(cuts) == 0:
            return [(-np.inf, np.inf)]
        bounds = sorted(set(cuts))
        intervals = [(-np.inf, float(bounds[0]))]
        for i in range(len(bounds) - 1):
            intervals.append((float(bounds[i]), float(bounds[i + 1])))
        intervals.append((float(bounds[-1]), np.inf))
        return intervals

    # ============================
    # PARY RÓŻNYCH DECYZJI
    # ============================
    if max_pairs is None:
        idx_i, idx_j = np.triu_indices(n, k=1)
        mask = y[idx_i] != y[idx_j]
        pairs_i = idx_i[mask]
        pairs_j = idx_j[mask]
    else:
        rng = np.random.default_rng(42)

        pairs_i_list = []
        pairs_j_list = []

        batch = max_pairs * 3

        while len(pairs_i_list) < max_pairs:
            i = rng.integers(0, n, size=batch)
            j = rng.integers(0, n, size=batch)

            mask = (i != j) & (y[i] != y[j])

            good_i = i[mask]
            good_j = j[mask]

            need = max_pairs - len(pairs_i_list)

            pairs_i_list.extend(good_i[:need])
            pairs_j_list.extend(good_j[:need])

        pairs_i = np.asarray(pairs_i_list, dtype=np.int32)
        pairs_j = np.asarray(pairs_j_list, dtype=np.int32)

    pair_count = len(pairs_i)

    if pair_count == 0:
        for col in feature_cols:
            out_df[col] = (-np.inf, np.inf)
        return out_df

    # ============================
    # KANDYDACI NA CIĘCIA
    # tylko midpointy tam, gdzie zmienia się decyzja
    # ============================
    cut_cols = []
    cut_vals = []

    for col_idx in range(X.shape[1]):
        vals = X[:, col_idx]

        order = np.argsort(vals)
        vals_sorted = vals[order]
        y_sorted = y[order]

        change_idx = np.where(y_sorted[:-1] != y_sorted[1:])[0]

        candidates = []

        for i in change_idx:
            if vals_sorted[i] != vals_sorted[i + 1]:
                candidates.append((vals_sorted[i] + vals_sorted[i + 1]) / 2.0)

        if len(candidates) == 0:
            continue

        candidates = np.unique(np.asarray(candidates, dtype=np.float64))

        if len(candidates) > max_cuts_per_col:
            candidates = np.percentile(
                candidates,
                np.linspace(0, 100, max_cuts_per_col)
            )
            candidates = np.unique(candidates)

        for c in candidates:
            cut_cols.append(col_idx)
            cut_vals.append(c)

    cut_cols = np.asarray(cut_cols, dtype=np.int32)
    cut_vals = np.asarray(cut_vals, dtype=np.float64)

    cut_count = len(cut_vals)

    if cut_count == 0:
        for col in feature_cols:
            out_df[col] = (-np.inf, np.inf)
        return out_df

    # ============================
    # MACIERZ SEPARACJI
    # sep_matrix[cut, pair] = True/False
    # ============================
    sep_matrix = np.zeros((cut_count, pair_count), dtype=bool)

    for c in range(cut_count):
        col_idx = cut_cols[c]
        cut = cut_vals[c]

        vals = X[:, col_idx]

        left_i = vals[pairs_i] <= cut
        left_j = vals[pairs_j] <= cut

        sep_matrix[c] = left_i ^ left_j

    # ============================
    # GREEDY SET COVER
    # wybieramy cięcie separujące najwięcej aktywnych par
    # ============================
    active_pairs = np.ones(pair_count, dtype=bool)
    active_cuts = np.ones(cut_count, dtype=bool)

    cut_score = sep_matrix.sum(axis=1).astype(np.int64)

    selected = []

    while np.any(active_pairs):
        scores = cut_score.copy()
        scores[~active_cuts] = -1

        best = int(np.argmax(scores))
        best_score = scores[best]

        if best_score <= 0:
            break

        selected.append(best)
        active_cuts[best] = False

        covered = sep_matrix[best] & active_pairs

        active_pairs[covered] = False

        if np.any(covered):
            cut_score -= sep_matrix[:, covered].sum(axis=1)

    # ============================
    # REDUKCJA ZBĘDNYCH CIĘĆ
    # sprawdzamy czy da się wyrzucić każde wybrane cięcie
    # ============================
    final_selected = selected.copy()

    changed = True

    while changed:
        changed = False

        for cut in final_selected.copy():
            test = [c for c in final_selected if c != cut]

            if len(test) == 0:
                continue

            covered_by_others = np.any(sep_matrix[test], axis=0)

            if np.all(covered_by_others):
                final_selected.remove(cut)
                changed = True

    # ============================
    # SŁOWNIK CIĘĆ PER KOLUMNA
    # ============================
    raw_cuts = {col: [] for col in feature_cols}

    for c in final_selected:
        col_idx = cut_cols[c]
        col_name = feature_cols[col_idx]
        raw_cuts[col_name].append(float(cut_vals[c]))

    for col in raw_cuts:
        raw_cuts[col] = sorted(set(raw_cuts[col]))

    # ============================
    # DYSKRETYZACJA + FORMAT WYJŚCIA
    # ============================
    for col_idx, col_name in enumerate(feature_cols):
        vals = X[:, col_idx]
        cuts = raw_cuts[col_name]

        intervals = intervals_from_cuts(cuts)

        interval_idx = np.digitize(vals, cuts, right=False)
        out_df[col_name] = [intervals[i] for i in interval_idx]

    return out_df