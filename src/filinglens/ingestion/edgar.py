"""Minimal SEC EDGAR client: ticker -> CIK -> recent filings -> download.

FinanceBench PDFs cover the eval corpus; this module is for extending the
corpus to arbitrary tickers ("index MSFT's latest 10-K"). EDGAR primary
documents are usually HTML — rendering HTML to page images is a roadmap
item (playwright print-to-pdf), so for now we download the raw document.

SEC fair-access rules: descriptive User-Agent required, max ~10 req/s.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{doc}"


@dataclass
class Filing:
    ticker: str
    cik: int
    form: str
    filing_date: str
    accession: str
    primary_doc: str

    @property
    def url(self) -> str:
        return ARCHIVES_URL.format(
            cik=self.cik, accession_nodash=self.accession.replace("-", ""), doc=self.primary_doc
        )


class EdgarClient:
    def __init__(self, user_agent: str):
        self._client = httpx.Client(
            headers={"User-Agent": user_agent}, follow_redirects=True, timeout=60
        )
        self._ticker_map: dict[str, int] | None = None

    def cik_for_ticker(self, ticker: str) -> int:
        if self._ticker_map is None:
            resp = self._client.get(TICKERS_URL)
            resp.raise_for_status()
            self._ticker_map = {
                row["ticker"].upper(): row["cik_str"] for row in resp.json().values()
            }
        try:
            return self._ticker_map[ticker.upper()]
        except KeyError:
            raise ValueError(f"Unknown ticker: {ticker}") from None

    def recent_filings(self, ticker: str, form: str = "10-K", limit: int = 5) -> list[Filing]:
        cik = self.cik_for_ticker(ticker)
        resp = self._client.get(SUBMISSIONS_URL.format(cik=cik))
        resp.raise_for_status()
        recent = resp.json()["filings"]["recent"]
        filings = []
        for i, f in enumerate(recent["form"]):
            if f != form:
                continue
            filings.append(
                Filing(
                    ticker=ticker.upper(),
                    cik=cik,
                    form=f,
                    filing_date=recent["filingDate"][i],
                    accession=recent["accessionNumber"][i],
                    primary_doc=recent["primaryDocument"][i],
                )
            )
            if len(filings) >= limit:
                break
        return filings

    def download(self, filing: Filing, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{filing.ticker}_{filing.filing_date}_{filing.primary_doc.replace('/', '_')}"
        resp = self._client.get(filing.url)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        return dest
