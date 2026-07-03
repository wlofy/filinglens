"""FilingLens CLI.

  filinglens fetch-data --limit-docs 5      # FinanceBench questions + PDFs
  filinglens eval --backend mock --limit 25 # ablation #1: visual vs text-RAG
  filinglens ask "What was 3M's 2018 capex?"
  filinglens fetch-edgar MSFT --form 10-K   # extend corpus from EDGAR
"""
from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

from .config import CONFIG

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


@app.command("fetch-data")
def fetch_data(
    limit_docs: int = typer.Option(10, help="How many filing PDFs to download (most-questioned first)."),
    force: bool = typer.Option(False, help="Re-download the question set."),
):
    """Download the FinanceBench question set and its filing PDFs."""
    from .ingestion.financebench import fetch_pdfs, fetch_questions

    records = fetch_questions(CONFIG.financebench_dir, force=force)
    console.print(f"questions: {len(records)}")
    available = fetch_pdfs(records, CONFIG.pdf_dir, limit_docs=limit_docs)
    evaluable = [
        r for r in records
        if r.doc_name in set(available) and all(e.doc_name in set(available) for e in r.evidence)
    ]
    console.print(f"filings available locally: {len(available)}")
    console.print(f"questions evaluable with this corpus: [bold]{len(evaluable)}[/bold]")


@app.command("eval")
def eval_cmd(
    backend: str = typer.Option("mock", help="'mock' (offline, mechanics only) or 'colpali' (real, GPU)."),
    limit: int = typer.Option(None, help="Cap the number of questions."),
    ks: str = typer.Option("1,5,10", help="Comma-separated recall@k cutoffs."),
):
    """Run ablation #1 (visual late-interaction vs text-RAG) and write results/."""
    from .evals.run_eval import run_ablation1

    k_tuple = tuple(int(k) for k in ks.split(","))
    report = run_ablation1(CONFIG, backend=backend, limit_questions=limit, ks=k_tuple)

    table = Table(title=report["ablation"])
    table.add_column("pipeline")
    table.add_column("n", justify="right")
    for k in k_tuple:
        table.add_column(f"recall@{k}", justify="right")
    table.add_column("MRR", justify="right")
    for p in report["pipelines"]:
        table.add_row(
            p["pipeline"], str(p["n"]),
            *(f"{p[f'recall@{k}']:.3f}" for k in k_tuple),
            f"{p['mrr']:.3f}",
        )
    console.print(table)
    console.print(f"gold-page resolution: {report['gold_resolution']}")
    if report.get("caveat"):
        # plain ASCII: legacy Windows consoles (cp1252) choke on unicode symbols
        console.print(f"[yellow]WARNING: {report['caveat']}[/yellow]")
    console.print(f"written: results/ablation1_{backend}.md + .json")


@app.command()
def ask(
    question: str,
    backend: str = typer.Option("mock", help="'mock' or 'colpali'."),
    top_k: int = typer.Option(5),
):
    """Retrieve the most relevant filing pages for a question (retrieval only, for now)."""
    from .evals.run_eval import make_visual_embedder
    from .ingestion.render import load_pages
    from .retrieval.store import MultiVectorStore

    doc_ids = sorted(d.name for d in CONFIG.pages_dir.iterdir() if d.is_dir()) if CONFIG.pages_dir.exists() else []
    if not doc_ids:
        console.print("[red]No ingested docs. Run: filinglens fetch-data, then filinglens eval once (it ingests).[/red]")
        raise typer.Exit(1)

    pages = [p for doc_id in doc_ids for p in (load_pages(CONFIG.pages_dir, doc_id) or [])]
    embedder = make_visual_embedder(backend)
    store = MultiVectorStore()
    store.add_batch(pages, embedder.embed_pages(pages))

    console.print(f"corpus: {len(doc_ids)} docs, {len(pages)} pages  |  backend: {embedder.name}\n")
    for page, score in store.search(embedder.embed_query(question), top_k):
        preview = " ".join(page.text.split())[:140]
        console.print(f"[bold]{score:8.3f}[/bold]  {page.doc_id} p.{page.page_num + 1}  {preview}")


@app.command("fetch-edgar")
def fetch_edgar(
    ticker: str,
    form: str = typer.Option("10-K"),
    limit: int = typer.Option(1),
):
    """Download recent filings for a ticker from SEC EDGAR (raw primary docs)."""
    from .ingestion.edgar import EdgarClient

    client = EdgarClient(CONFIG.edgar_user_agent)
    filings = client.recent_filings(ticker, form=form, limit=limit)
    if not filings:
        console.print(f"[yellow]No {form} filings found for {ticker}.[/yellow]")
        raise typer.Exit(1)
    dest_dir = CONFIG.data_dir / "edgar"
    for filing in filings:
        path = client.download(filing, dest_dir)
        console.print(f"{filing.form} {filing.filing_date} -> {path}")
    console.print(
        "[dim]Note: EDGAR primary docs are usually HTML; PDF/image rendering for "
        "the visual pipeline is a roadmap item. FinanceBench PDFs cover the eval corpus.[/dim]"
    )


@app.command()
def info():
    """Show config, corpus, and results status."""
    payload = {
        "root": str(CONFIG.root),
        "pdfs": len(list(CONFIG.pdf_dir.glob("*.pdf"))) if CONFIG.pdf_dir.exists() else 0,
        "ingested_docs": len(list(CONFIG.pages_dir.iterdir())) if CONFIG.pages_dir.exists() else 0,
        "results": sorted(p.name for p in CONFIG.results_dir.glob("*.md")) if CONFIG.results_dir.exists() else [],
    }
    console.print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    app()
