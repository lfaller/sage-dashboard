"""Tests for loading NCBI-generated GEO RNA-seq count matrices."""

import gzip
import io
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

from sage.ncbi_counts import (
    MARKER_GENE_IDS,
    counts_url,
    fetch_marker_expression,
    marker_expression,
    read_counts,
)

# XIST=7503, RPS4Y1=6192; 1 is a filler gene. GSM1 female, GSM2 male.
COUNTS_TSV = "GeneID\tGSM1\tGSM2\n7503\t500\t0\n6192\t0\t300\n1\t999500\t999700\n"


def _counts():
    return read_counts(io.StringIO(COUNTS_TSV))


def test_counts_url():
    assert counts_url("GSE164073") == (
        "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts"
        "&acc=GSE164073&format=file&file=GSE164073_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    )


def test_counts_url_rejects_non_gse():
    with pytest.raises(ValueError):
        counts_url("GSM123")


def test_read_counts_indexes_by_gene_id():
    counts = _counts()
    assert list(counts.columns) == ["GSM1", "GSM2"]
    assert counts.loc[7503, "GSM1"] == 500


def test_marker_ids_cover_plan_genes():
    for gene in ["XIST", "RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "UTY", "USP9Y", "ZFY"]:
        assert gene in MARKER_GENE_IDS


def test_marker_expression_cpm_uses_full_library_size():
    expr = marker_expression(_counts(), genes=["XIST", "RPS4Y1"])
    assert list(expr.index) == ["GSM1", "GSM2"]
    assert expr.loc["GSM1", "XIST"] == pytest.approx(500.0)  # 500 / 1e6 reads
    assert expr.loc["GSM2", "RPS4Y1"] == pytest.approx(300.0)
    assert expr.loc["GSM2", "XIST"] == 0.0


def test_marker_expression_raw_counts():
    expr = marker_expression(_counts(), genes=["XIST"], normalize=None)
    assert expr.loc["GSM1", "XIST"] == 500


def test_missing_gene_is_nan_not_zero():
    """A gene absent from the matrix is unknown, not unexpressed."""
    expr = marker_expression(_counts(), genes=["XIST", "DDX3Y"])
    assert np.isnan(expr.loc["GSM1", "DDX3Y"])


def test_unknown_gene_symbol_raises():
    with pytest.raises(KeyError):
        marker_expression(_counts(), genes=["NOTAGENE"])


def test_read_counts_gzip_bytes():
    buf = io.BytesIO(gzip.compress(COUNTS_TSV.encode()))
    assert read_counts(buf, compression="gzip").loc[6192, "GSM2"] == 300


def test_fetch_marker_expression_returns_none_when_unavailable():
    err = HTTPError(counts_url("GSE1"), 404, "Not Found", {}, None)
    with patch("sage.ncbi_counts._download", side_effect=err):
        assert fetch_marker_expression("GSE1") is None


def test_fetch_returns_none_on_ftp_403():
    """NCBI's FTP mirror answers some missing matrices with 403."""
    ftp = "https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/GSE263nnn/x.tsv.gz"
    err = HTTPError(ftp, 403, "Forbidden", {}, None)
    with patch("sage.ncbi_counts._download", side_effect=err):
        assert fetch_marker_expression("GSE263483") is None


def test_fetch_raises_on_other_403():
    err = HTTPError(counts_url("GSE1"), 403, "Forbidden", {}, None)
    with patch("sage.ncbi_counts._download", side_effect=err):
        with pytest.raises(HTTPError):
            fetch_marker_expression("GSE1")


def test_fetch_marker_expression_success():
    gz = io.BytesIO(gzip.compress(COUNTS_TSV.encode()))
    with patch("sage.ncbi_counts._download", return_value=gz) as mock_dl:
        expr = fetch_marker_expression("GSE164073", genes=["XIST"])
    mock_dl.assert_called_once_with(counts_url("GSE164073"))
    assert isinstance(expr, pd.DataFrame)
    assert expr.loc["GSM1", "XIST"] == pytest.approx(500.0)
