"""Minimal reader for R data frames that pyreadr cannot convert.

The Senn et al. (2018) file holds a data frame with a one-column matrix (the output
of R's scale()), which pyreadr and rdata's default converter both reject. This walks
the parsed object directly.
"""
import warnings

import numpy as np
import pandas as pd
import rdata
from rdata.parser import RObjectType as T


def _attrs(node) -> dict:
    out = {}
    while node is not None and node.info.type == T.LIST:
        tag = node.tag.value
        key = tag.value.decode() if hasattr(tag, "value") else str(tag)
        out[key] = node.value[0]
        node = node.value[1]
    return out


def _strings(node) -> list:
    return [None if s.value is None else s.value.decode("utf-8", "replace") for s in node.value]


def _column(col):
    attrs = _attrs(col.attributes) if col.attributes is not None else {}
    if col.info.type == T.STR:
        return _strings(col)
    values = np.asarray(col.value).reshape(-1)
    if "levels" in attrs:  # factor: 1-based integer codes into levels
        levels = np.array(_strings(attrs["levels"]), dtype=object)
        return levels[values.astype(int) - 1]
    if col.info.type == T.INT:
        return pd.array(np.where(values == -(2**31), pd.NA, values), dtype="Int64")
    return values.astype(float)


def read_rda_frame(path, name: str | None = None) -> pd.DataFrame:
    """Read one data frame from an .Rda file (the first one if name is None)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        node = rdata.parser.parse_file(path).object
    while node is not None and node.info.type == T.LIST:
        tag = node.tag.value.value.decode()
        if name is None or tag == name:
            frame = node.value[0]
            names = _strings(_attrs(frame.attributes)["names"])
            return pd.DataFrame({n: _column(c) for n, c in zip(names, frame.value)})
        node = node.value[1]
    raise KeyError(name)
