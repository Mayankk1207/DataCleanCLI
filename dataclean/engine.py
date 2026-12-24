import csv
import hashlib
import io
import re
from collections import Counter

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    keys: list[str] = []
    numeric: list[str] = []
    categorical: list[str] = []
    ranges: dict[str, tuple[float, float]] = {}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    raw = path.read_bytes()
    ext = path.suffix.lower()
    if ext == ".csv":
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        names = next(rows, [])
        check(
            names and all(names) and len(names) == len(set(names)), "Check CSV headers"
        )
        check(all(len(row) == len(names) for row in rows), "Inconsistent CSV row width")
        df = pl.read_csv(raw, infer_schema=False).with_columns(
            pl.all().replace("", None)
        )
    else:
        check(ext == ".parquet", "Choose CSV or Parquet")
        df = pl.read_parquet(io.BytesIO(raw))
        check(all(not t.is_nested() for t in df.dtypes), "Nested data unsupported")
    return df, hashlib.sha256(raw).hexdigest()


def numeric(s):
    try:
        x = np.array([np.nan if v is None else float(v) for v in s])
        return (
            x
            if np.isfinite(x).sum() == len(s) - s.null_count() and np.isfinite(x).any()
            else None
        )
    except (TypeError, ValueError, OverflowError):
        return None


def missing_mask(s):
    mask = s.is_null()
    if s.dtype.is_float():
        return mask | s.is_nan()
    if s.dtype == pl.String:
        return mask | (s.str.strip_chars().str.to_lowercase() == "nan")
    return mask


class DropMissing:
    def __init__(self, columns, threshold):
        self.cols = columns
        self.threshold = threshold

    def run(self, df, fit=True):
        if fit:
            self.schema = df.schema
        check(df.schema == self.schema, "Input schema differs from training data")
        if self.threshold is None:
            mask = pl.repeat(False, df.height, eager=True)
            for c in self.cols:
                mask = mask | missing_mask(df[c])
            result = df.filter(~mask)
            counts = {"rows_removed": df.height - result.height}
        else:
            if fit:
                self.dropped = [
                    c for c in self.cols
                    if df.height and 100 * missing_mask(df[c]).sum() >= self.threshold * df.height
                ]
            check(len(self.dropped) < df.width, "Would remove every column")
            result = df.drop(self.dropped)
            counts = {"columns_removed": len(self.dropped), "names": self.dropped}
        check(result.height, "No rows would remain")
        return result, None, counts


def profile(df, schema, *, include_nan=False):
    names = schema.keys + schema.numeric + schema.categorical + list(schema.ranges)
    check(set(names) <= set(df.columns), "Unknown schema column")
    check(
        not set(schema.numeric).intersection(schema.categorical),
        "Conflicting column roles",
    )
    result = dict(rows=df.height, duplicates=df.height - df.unique().height, columns={})
    for c in df.columns:
        s = df[c]
        x = numeric(s)
        info = dict(missing=s.null_count(), numeric=x is not None, trim=0, outliers=0)
        if include_nan:
            info["missing"] = missing_mask(s).sum()
        if s.dtype == pl.String:
            values = set(s.drop_nulls())
            info["trim"] = sum(
                bool(v.strip()) and v != v.strip() for v in s.drop_nulls()
            )
            info["case_variants"] = len(values) - len({v.casefold() for v in values})
        if x is not None:
            low, high = np.nanpercentile(x, [25, 75])
            span = 1.5 * (high - low)
            info["outliers"] = int(((x < low - span) | (x > high + span)).sum())
        if c in schema.ranges:
            a, b = schema.ranges[c]
            check(a <= b, "Invalid range")
            info["outside_range"] = sum(
                not a <= float(v) <= b if numeric_one(v) else True
                for v in s.drop_nulls()
            )
        result["columns"][c] = info
    return result


def numeric_one(v):
    try:
        return np.isfinite(float(v))
    except (ValueError, TypeError, OverflowError):
        return False


def features(df, schema, protected):
    if schema.numeric:
        return [c for c in schema.numeric if c not in protected]
    return [
        c
        for c in df.columns
        if c not in protected
        and c not in schema.categorical
        and not re.search(r"(^id$|_id$|^zip|phone|postal|^target$|^label$)", c, re.I)
        and numeric(df[c]) is not None
        and not any(re.match(r"^0\d", str(v)) for v in df[c].drop_nulls())
    ]


def matrix(df, cols):
    xs = [numeric(df[c]) for c in cols]
    check(
        cols and all(x is not None for x in xs),
        "Choose finite numeric features with observations",
    )
    return np.column_stack(xs)


def mode(s):
    counts = Counter(s.drop_nulls()).most_common(2)
    check(
        counts and (len(counts) == 1 or counts[0][1] > counts[1][1]),
        "Mode missing or tied",
    )
    return counts[0][0]


def replace_missing(df, c, values):
    s = df[c]
    if s.dtype == pl.String:
        values = [str(v) for v in values]
    elif s.dtype.is_integer():
        check(
            all(float(v).is_integer() for v in values),
            "Fractional fill for integer field",
        )
        values = [int(v) for v in values]
    elif s.dtype.is_float():
        values = [float(v) for v in values]
    it = iter(values)
    out = pl.Series(
        c, [v if v is not None else next(it) for v in s], dtype=s.dtype, strict=True
    )
    check(
        not out.null_count() and out.filter(s.is_not_null()).equals(s.drop_nulls()),
        "Fill validation failed",
    )
    if s.dtype.is_float():
        check(out.is_finite().all(), "Nonfinite fill")
    return df.with_columns(out)


class Pipeline:
    def __init__(self, ops, cols, constant=None, k=5, components=None):
        self.ops, self.cols, self.constant, self.k, self.components = (
            ops,
            cols,
            constant,
            k,
            components,
        )
        self.fills = {}

    def run(self, df, fit=True):
        if fit:
            self.schema = df.schema
        check(df.schema == self.schema, "Input schema differs from training data")
        counts = {}
        if "deduplicate" in self.ops:
            n = df.height
            df = df.unique(maintain_order=True)
            counts["deduplicate"] = n - df.height
        original = df
        for key, c in self.ops.items():
            if key.startswith("trim:"):
                x = pl.col(c)
                stripped = x.str.strip_chars()
                df = df.with_columns(
                    pl.when(stripped != "").then(stripped).otherwise(x).alias(c)
                )
                counts[key] = int((original[c] != df[c]).sum())
        knn = [c for key, c in self.ops.items() if key.startswith("knn:")]
        if knn:
            X = matrix(df, self.cols) if fit else transform_matrix(df, self.cols)
            if fit:
                self.scale = StandardScaler().fit(X)
                self.imputer = KNNImputer(n_neighbors=self.k).fit(
                    self.scale.transform(X)
                )
            predicted = self.scale.inverse_transform(
                self.imputer.transform(self.scale.transform(X))
            )
        for key, c in self.ops.items():
            method = key.split(":")[0]
            if method in ("deduplicate", "trim"):
                continue
            s = df[c]
            n = s.null_count()
            if method == "knn":
                vals = predicted[s.is_null().to_numpy(), self.cols.index(c)]
            else:
                if fit:
                    if method == "constant":
                        self.fills[c] = self.constant
                    elif method == "mode":
                        self.fills[c] = mode(s)
                    else:
                        x = matrix(df, [c])
                        self.fills[c] = float(
                            (np.nanmedian if method == "median" else np.nanmean)(x)
                        )
                vals = [self.fills[c]] * n
            df = replace_missing(df, c, vals)
            counts[key] = n
        scores = None
        if self.components is not None:
            X = matrix(df, self.cols)
            check(np.isfinite(X).all(), "Impute missing features before PCA")
            if fit:
                check(
                    len(X) > 1 and np.any(np.ptp(X, axis=0) > 0),
                    "PCA needs varying observations",
                )
                self.standard = StandardScaler().fit(X)
                self.pca = PCA(n_components=self.components, svd_solver="full").fit(
                    self.standard.transform(X)
                )
            Y = self.pca.transform(self.standard.transform(X))
            check(np.isfinite(Y).all(), "Invalid PCA scores")
            scores = pl.DataFrame({f"PC{i + 1}": v for i, v in enumerate(Y.T)})
        return df, scores, counts


def transform_matrix(df, cols):
    return np.array(
        [
            [np.nan if v is None else float(v) for v in row]
            for row in df.select(cols).rows()
        ]
    )
