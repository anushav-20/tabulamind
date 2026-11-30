"""Turn arbitrary tabular input (DataFrame / ndarray, NaNs, strings) into what the model expects."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif


class Preprocessor:
    """Fitted on the support set: column typing, imputation, categorical codes, feature selection."""

    def __init__(self, max_features: int = 16, max_cardinality: int = 16, categorical: list | None = None):
        self.max_features, self.max_card, self.categorical = max_features, max_cardinality, categorical

    def fit(self, X, y) -> Preprocessor:
        df = pd.DataFrame(X).copy()
        self.columns_ = list(df.columns)
        forced = set(self.categorical or [])
        self.is_cat_ = np.array([(c in forced) or pd.api.types.is_bool_dtype(df[c]) or not pd.api.types.is_numeric_dtype(df[c]) for c in self.columns_])
        self.cat_maps_, self.medians_ = {}, {}
        for j, c in enumerate(self.columns_):
            if self.is_cat_[j]:
                vals = df[c].astype("object").where(df[c].notna(), None)
                top = pd.Series(vals).value_counts().index[: self.max_card]
                self.cat_maps_[j] = {v: i + 1 for i, v in enumerate(top)}
            else:
                self.medians_[j] = float(pd.to_numeric(df[c], errors="coerce").median()) if df[c].notna().any() else 0.0
        arr = self._encode(df)
        self.keep_ = np.arange(arr.shape[1])
        if arr.shape[1] > self.max_features:
            mi = mutual_info_classif(np.nan_to_num(arr), np.asarray(y), discrete_features=self.is_cat_, random_state=0)
            self.keep_ = np.sort(np.argsort(-mi)[: self.max_features])
        return self

    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), len(self.columns_)), dtype=np.float32)
        for j, c in enumerate(self.columns_):
            col = df[c]
            if self.is_cat_[j]:
                m = self.cat_maps_[j]
                out[:, j] = [m.get(v, 0) if pd.notna(v) else 0 for v in col.astype("object")]
            else:
                v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float32)
                out[:, j] = np.where(np.isnan(v), self.medians_[j], v)
        return out

    def transform(self, X) -> tuple[np.ndarray, list[int]]:
        df = pd.DataFrame(X)
        df.columns = self.columns_
        arr = self._encode(df)[:, self.keep_]
        return arr, [i for i, j in enumerate(self.keep_) if self.is_cat_[j]]
