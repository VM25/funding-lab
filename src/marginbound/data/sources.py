"""Immutable definitions of the external market data sources and sample windows."""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Final


class SourceId(StrEnum):
    """Identifier of an external data source."""

    FED_GSW = "fed_gsw"
    FED_H15_BILLS = "fed_h15_bills"
    NYFED_SOFR = "nyfed_sofr"
    FRENCH_DAILY_FACTORS = "french_daily_factors"


@dataclass(frozen=True, slots=True)
class DateWindow:
    """Closed calendar-date interval ``[start, end]``."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"window end {self.end} precedes start {self.start}")

    def contains(self, day: date) -> bool:
        """Return whether ``day`` lies in the closed interval."""
        return self.start <= day <= self.end


PROCESSED_WINDOW: Final = DateWindow(date(2018, 4, 2), date(2025, 12, 31))
"""Window of the processed rate extracts."""

MODEL_WINDOW: Final = DateWindow(date(2018, 4, 3), date(2025, 12, 31))
"""Window of the model calendar used for factor estimation."""


@dataclass(frozen=True, slots=True)
class Source:
    """Definition of one external data source.

    Attributes:
        id: Source identifier, also the name of its raw-data directory.
        provider: Publishing institution.
        description: Series retrieved from the source.
        url: Exact retrieval URL.
        raw_filename: File name under ``data/raw/<id>/``.
        licence: Short licence tag.
        notice: Notice text that must accompany published values or derivatives.
        citation: Source citation.
        committed: Whether a processed extract of this source is redistributed.
        raw_redistributable: Whether the provider's terms allow redistribution of the
            raw data.
        derived_publishable: Whether parameters and results derived from the data may
            be published.
        terms_basis: One-sentence statement of the provider terms behind both flags.
    """

    id: SourceId
    provider: str
    description: str
    url: str
    raw_filename: str
    licence: str
    notice: str
    citation: str
    committed: bool
    raw_redistributable: bool
    derived_publishable: bool
    terms_basis: str


_H15_PACKAGE: Final = "bf17364827e38702b42a58cf8eaa3f78"

_SOFR_NOTICE: Final = (
    "The Secured Overnight Financing Rate (SOFR) data is subject to the Terms of Use posted "
    "at newyorkfed.org. The New York Fed is not responsible for publication of the SOFR data "
    "by MarginBound, does not sanction or endorse any particular republication, and has no "
    "liability for your use. "
    "The Secured Overnight Financing Rate (SOFR) Data and Broad General Collateral Rate (BGCR) "
    "Data are calculated using data provided under a license granted to the New York Fed by "
    "DTCC Solutions LLC (“Solutions”), an affiliate of The Depository Trust & "
    "Clearing Corporation. Solutions, its affiliates, and third parties from which they "
    "obtained data have no liability for the content of this material. "
    "MarginBound is not affiliated with the New York Fed. The New York Fed does not sanction, "
    "endorse, or recommend any products or services offered by MarginBound. "
    "Modified content: the published rate is converted from percent to decimal and only the "
    "effective date and rate are retained; the modification is not attributable to the "
    "New York Fed."
)

SOURCES: Final[tuple[Source, ...]] = (
    Source(
        id=SourceId.FED_GSW,
        provider="Board of Governors of the Federal Reserve System",
        description=(
            "Nominal off-the-run Treasury zero-coupon yields (SVENY, continuously compounded) "
            "and par yields (SVENPY, coupon-equivalent), Svensson fit"
        ),
        url="https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
        raw_filename="feds200628.csv",
        licence="public-domain",
        notice=(
            "Not an official Federal Reserve statistical release; staff research data "
            "subject to delay, revision or methodological change without notice."
        ),
        citation=(
            "Gurkaynak, R. S., Sack, B. and Wright, J. H. (2007), The U.S. Treasury yield "
            "curve: 1961 to the present, Journal of Monetary Economics 54(8), 2291-2304. "
            "Data: Board of Governors of the Federal Reserve System, feds200628."
        ),
        committed=True,
        raw_redistributable=True,
        derived_publishable=True,
        terms_basis=(
            "Federal Reserve Board data are in the public domain, so the data and results "
            "derived from them may be redistributed with a source citation."
        ),
    ),
    Source(
        id=SourceId.FED_H15_BILLS,
        provider="Board of Governors of the Federal Reserve System",
        description=(
            "H.15 Treasury constant-maturity yields, business-day frequency "
            "(3-month and 6-month bills; 5-year note used for cross-source checks)"
        ),
        url=(
            "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15"
            f"&series={_H15_PACKAGE}&lastobs=&from=04/02/2018&to=12/31/2025"
            "&filetype=csv&label=include&layout=seriescolumn&type=package"
        ),
        raw_filename="h15_treasury_constant_maturity.csv",
        licence="public-domain",
        notice="Source: U.S. Department of the Treasury, via the Federal Reserve H.15 release.",
        citation=(
            "Board of Governors of the Federal Reserve System, H.15 Selected Interest Rates, "
            "Data Download Program. Treasury constant-maturity yields: "
            "U.S. Department of the Treasury."
        ),
        committed=True,
        raw_redistributable=True,
        derived_publishable=True,
        terms_basis=(
            "Federal Reserve Board H.15 data are in the public domain, so the data and "
            "results derived from them may be redistributed with a source citation."
        ),
    ),
    Source(
        id=SourceId.NYFED_SOFR,
        provider="Federal Reserve Bank of New York",
        description="Secured Overnight Financing Rate, Markets Data API",
        url=(
            "https://markets.newyorkfed.org/api/rates/secured/sofr/search.csv"
            "?startDate=2018-04-02&endDate=2025-12-31"
        ),
        raw_filename="sofr.csv",
        licence="nyfed-terms-of-use",
        notice=_SOFR_NOTICE,
        citation=(
            "© 2026 Federal Reserve Bank of New York. Content from the New York Fed "
            "subject to the Terms of Use at newyorkfed.org."
        ),
        committed=True,
        raw_redistributable=True,
        derived_publishable=True,
        terms_basis=(
            "The New York Fed Terms of Use permit use, copying and distribution of the "
            "rate data provided the required notices accompany the data and anything "
            "derived from them."
        ),
    ),
    Source(
        id=SourceId.FRENCH_DAILY_FACTORS,
        provider="Kenneth R. French Data Library",
        description="Fama/French 3 factors, daily (Mkt-RF and RF used, percent)",
        url=(
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
            "F-F_Research_Data_Factors_daily_CSV.zip"
        ),
        raw_filename="F-F_Research_Data_Factors_daily_CSV.zip",
        licence="copyright-no-redistribution",
        notice=(
            "Copyright Eugene F. Fama and Kenneth R. French. Raw values are not "
            "redistributed; obtain the file from the provider."
        ),
        citation=(
            "Kenneth R. French Data Library, Fama/French 3 Factors [Daily], "
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html; "
            "Fama, E. F. and French, K. R. (1993), Common risk factors in the returns on "
            "stocks and bonds, Journal of Financial Economics 33(1), 3-56."
        ),
        committed=False,
        raw_redistributable=False,
        derived_publishable=True,
        terms_basis=(
            "The file is freely available with a copyright line and no terms of use; "
            "nothing affirmatively allows redistribution, so the raw values stay local, "
            "and nothing restricts analysis or publication of results, so derived "
            "parameters are published with citation."
        ),
    ),
)


def get_source(source_id: SourceId | str) -> Source:
    """Return the definition of ``source_id``.

    Raises:
        KeyError: If the identifier is unknown.
    """
    try:
        key = SourceId(source_id)
    except ValueError as exc:
        raise KeyError(source_id) from exc
    for source in SOURCES:
        if source.id == key:
            return source
    raise KeyError(source_id)
