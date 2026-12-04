"""Load NCBI-generated RNA-seq count matrices for GEO series.

For most human RNA-seq series, NCBI reprocesses the raw reads and publishes a
gene-level count matrix (rows: Entrez Gene IDs, columns: GSM accessions).
Unlike the per-sample GEOparse tables, which are usually empty for RNA-seq,
these matrices give consistent counts for the sex marker genes.
"""

import io
import logging
import re
from typing import IO, List, Optional, Union
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

logger = logging.getLogger(__name__)

COUNTS_URL = (
    "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts"
    "&acc={gse}&format=file&file={gse}_raw_counts_GRCh38.p13_NCBI.tsv.gz"
)

# Entrez Gene IDs for sex marker genes (human)
MARKER_GENE_IDS = {
    "XIST": 7503,
    "RPS4Y1": 6192,
    "DDX3Y": 8653,
    "EIF1AY": 9086,
    "KDM5D": 8284,
    "UTY": 7404,
    "USP9Y": 8287,
    "ZFY": 7544,
}


def counts_url(gse: str) -> str:
    """Return the download URL of the NCBI raw count matrix for a GSE."""
    if not re.fullmatch(r"GSE\d+", gse):
        raise ValueError(f"Not a GSE accession: {gse}")
    return COUNTS_URL.format(gse=gse)


def read_counts(source: Union[str, IO], compression: Optional[str] = "infer") -> pd.DataFrame:
    """Read a count matrix (path or file object) indexed by Gene ID."""
    return pd.read_csv(source, sep="\t", index_col="GeneID", compression=compression)


def _download(url: str, timeout: float = 120) -> IO[bytes]:
    # NCBI rejects urllib's default User-Agent with 403
    request = Request(url, headers={"User-Agent": "sage-dashboard"})
    with urlopen(request, timeout=timeout) as response:
        return io.BytesIO(response.read())


def marker_expression(
    counts: pd.DataFrame,
    genes: Optional[List[str]] = None,
    normalize: Optional[str] = "cpm",
) -> pd.DataFrame:
    """Extract marker genes as a samples x genes table.

    Args:
        counts: Count matrix from read_counts (Gene IDs x samples)
        genes: Gene symbols from MARKER_GENE_IDS (default: all markers)
        normalize: "cpm" for counts per million over the full library, or None

    Returns:
        DataFrame indexed by GSM; genes missing from the matrix are NaN.
    """
    genes = genes or list(MARKER_GENE_IDS)
    unknown = [g for g in genes if g not in MARKER_GENE_IDS]
    if unknown:
        raise KeyError(f"No Gene ID known for: {unknown}")

    values = counts.astype(float)
    if normalize == "cpm":
        values = values / values.sum(axis=0) * 1e6
    elif normalize is not None:
        raise ValueError(f"Unknown normalization: {normalize}")

    ids = [MARKER_GENE_IDS[g] for g in genes]
    subset = values.reindex(ids)
    subset.index = genes
    return subset.T


def fetch_marker_expression(
    gse: str, genes: Optional[List[str]] = None, normalize: Optional[str] = "cpm"
) -> Optional[pd.DataFrame]:
    """Download a GSE's NCBI count matrix and return marker expression.

    Returns None when NCBI has no count matrix for the series.
    """
    try:
        counts = read_counts(_download(counts_url(gse)), compression="gzip")
    except HTTPError as e:
        # Requests redirect to NCBI's FTP mirror, which answers a missing
        # matrix with 404 or 403
        missing_on_ftp = e.code == 403 and "ftp.ncbi.nlm.nih.gov" in (e.url or "")
        if e.code == 404 or missing_on_ftp:
            logger.info(f"No NCBI count matrix for {gse}")
            return None
        raise
    return marker_expression(counts, genes=genes, normalize=normalize)
