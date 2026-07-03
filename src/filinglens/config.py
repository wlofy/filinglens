"""Central paths and environment config."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    root: Path = field(default_factory=lambda: Path.cwd())

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def financebench_dir(self) -> Path:
        return self.data_dir / "financebench"

    @property
    def pdf_dir(self) -> Path:
        return self.financebench_dir / "pdfs"

    @property
    def pages_dir(self) -> Path:
        """Rendered page images + extracted per-page text, one subdir per doc."""
        return self.data_dir / "pages"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def edgar_user_agent(self) -> str:
        ua = os.environ.get("EDGAR_USER_AGENT", "").strip()
        if not ua:
            raise RuntimeError(
                "EDGAR_USER_AGENT is not set. SEC EDGAR blocks anonymous clients; "
                "set it to something like 'FilingLens research you@example.com' "
                "(see .env.example)."
            )
        return ua


CONFIG = Config()
