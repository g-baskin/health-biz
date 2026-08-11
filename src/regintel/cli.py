"""Command line interface.

The rendering here is part of the architecture, not decoration. Evidence and inference are
printed in visually distinct panels with different colours and different framing, because the
whole failure this system guards against is a reader absorbing speculation and citation as
one undifferentiated block of authority.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from regintel.models import AnalysisResult, TemporalStatus

app = typer.Typer(
    add_completion=False,
    help="Regulatory intelligence with verifiable, span-level grounding.",
    no_args_is_help=True,
)
console = Console()

_TEMPORAL_STYLE = {
    TemporalStatus.IN_FORCE: "green",
    TemporalStatus.PENDING_EFFECTIVE: "yellow",
    TemporalStatus.PROPOSED: "cyan",
    TemporalStatus.SUPERSEDED: "red",
}


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command("init-db")
def init_db() -> None:
    """Create the schema (idempotent)."""
    from regintel.db import apply_migrations

    applied = apply_migrations()
    console.print(f"[green]applied[/green] {', '.join(applied)}")


@app.command()
def ingest(
    limit: Annotated[int, typer.Option(help="Maximum documents to fetch.")] = 200,
    since: Annotated[
        str | None, typer.Option(help="Only publications on/after YYYY-MM-DD.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Fetch Federal Register healthcare documents into the store."""
    _configure_logging(verbose)
    from regintel.db import count_documents, upsert_document
    from regintel.ingest.federal_register import ingest as fr_ingest
    from regintel.ingest.federal_register import link_supersession

    published_after = date.fromisoformat(since) if since else None
    with console.status(f"fetching up to {limit} documents..."):
        documents = link_supersession(fr_ingest(limit=limit, published_after=published_after))

    changed = sum(upsert_document(d) for d in documents)
    console.print(
        f"[green]ingested[/green] {len(documents)} fetched, {changed} new/changed, "
        f"{count_documents()} total in store"
    )


@app.command()
def index(
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Chunk, embed, and index documents that need it."""
    _configure_logging(verbose)
    from regintel.db import count_chunks
    from regintel.index import index_pending

    with console.status("chunking and embedding..."):
        report = index_pending()

    console.print(
        f"[green]indexed[/green] {report.documents_indexed} documents -> "
        f"{report.chunks_written} chunks ({count_chunks()} total), "
        f"{report.documents_skipped} skipped"
    )
    if report.invariant_violations:
        console.print("[red]offset invariant violations (documents NOT indexed):[/red]")
        for violation in report.invariant_violations[:10]:
            console.print(f"  {violation}")
        raise typer.Exit(code=1)


def render_result(result: AnalysisResult, *, show_rejected: bool = True) -> None:
    """Print evidence and inference as deliberately separate things."""
    console.print()
    console.print(
        Panel(
            Text(result.query, style="bold"),
            title=f"query \u00b7 as of {result.as_of}",
            border_style="blue",
        )
    )

    if result.evidence:
        table = Table(
            title="EVIDENCE \u2014 verified, span-matched, citable",
            title_style="bold green",
            show_lines=True,
            expand=True,
        )
        table.add_column("#", width=3)
        table.add_column("citation", width=14)
        table.add_column("temporal status", width=22)
        table.add_column("verbatim quote", overflow="fold")

        for i, claim in enumerate(result.evidence, start=1):
            style = _TEMPORAL_STYLE[claim.temporal_status]
            table.add_row(
                str(i),
                claim.citation,
                Text(claim.temporal_label, style=style),
                Text(" ".join(claim.quote.split())),
            )
        console.print(table)
    else:
        console.print("[yellow]no verified evidence[/yellow]")

    if result.abstained is not None:
        console.print(
            Panel(
                Text(result.abstained.reason, style="bold yellow"),
                title="ABSTAINED \u2014 insufficient grounding",
                border_style="yellow",
            )
        )

    if result.thesis is not None:
        thesis = result.thesis
        body = Text()
        body.append(
            "UNVERIFIED MODEL INFERENCE \u2014 not supported by citation\n\n", style="bold red"
        )
        body.append(thesis.claim + "\n\n", style="bold")
        body.append(thesis.reasoning + "\n\n")
        body.append(f"confidence: {thesis.confidence.value}\n", style="dim")
        if thesis.affected_categories:
            body.append(f"categories: {', '.join(thesis.affected_categories)}\n", style="dim")
        body.append("\nassumptions this rests on:\n", style="italic")
        for assumption in thesis.assumptions:
            body.append(f"  \u2022 {assumption}\n", style="dim")
        body.append("\nreasons this could be wrong:\n", style="italic")
        for counter in thesis.disconfirming_evidence:
            body.append(f"  \u2022 {counter}\n", style="dim")

        console.print(
            Panel(
                body,
                title="INFERENCE \u2014 speculative, uncited",
                border_style="red",
                subtitle=f"built on {len(thesis.supported_by)} verified premise(s)",
            )
        )

    if show_rejected and result.rejected_claims:
        table = Table(title="REJECTED BY GATE", title_style="bold red", expand=True)
        table.add_column("reason", width=18)
        table.add_column("citation", width=14)
        table.add_column("detail", overflow="fold")
        for claim in result.rejected_claims:
            detail = claim.failure_detail or ""
            if claim.successor_citations:
                detail += f"  \u2192 superseded by {', '.join(claim.successor_citations)}"
            table.add_row(
                claim.failure.value if claim.failure else "unknown", claim.citation, detail
            )
        console.print(table)


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="Natural language question.")],
    limit: Annotated[int, typer.Option(help="Chunks to retrieve.")] = 12,
    as_of: Annotated[
        str | None, typer.Option(help="Evaluate temporal validity at YYYY-MM-DD.")
    ] = None,
    historical: Annotated[
        bool, typer.Option("--historical", help="Include superseded text.")
    ] = False,
    proposed: Annotated[bool, typer.Option("--proposed", help="Include proposed rules.")] = False,
    effective_only: Annotated[
        bool, typer.Option("--effective-only", help="Only rules in force today.")
    ] = False,
    no_thesis: Annotated[bool, typer.Option("--no-thesis", help="Evidence only.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Answer a question with verified evidence and clearly separated inference."""
    _configure_logging(verbose)
    from regintel.pipeline import analyze

    result, report, hits = analyze(
        question,
        as_of=date.fromisoformat(as_of) if as_of else None,
        limit=limit,
        historical=historical,
        include_proposed=proposed,
        effective_only=effective_only,
        with_thesis=not no_thesis,
    )
    render_result(result)
    console.print(
        f"[dim]retrieved {len(hits)} chunks \u00b7 gate passed {len(report.verified)}/"
        f"{report.total} ({report.pass_rate:.0%})[/dim]"
    )


@app.command()
def stats() -> None:
    """Corpus and gate statistics."""
    from regintel.db import count_chunks, count_documents, verification_stats

    table = Table(title="regintel", expand=False)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("documents", str(count_documents()))
    table.add_row("chunks", str(count_chunks()))

    gate = verification_stats()
    table.add_row("claims through gate", str(gate["total_claims"]))
    table.add_row("verified", str(gate["verified_claims"]))
    table.add_row("verification rate", f"{gate['verification_rate']:.1%}")
    console.print(table)
    if gate["failures_by_reason"]:
        console.print("failures by reason:", gate["failures_by_reason"])


@app.command("eval")
def run_eval(
    write_baseline: Annotated[
        bool, typer.Option("--write-baseline", help="Write evals/BASELINE.md.")
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run the grounding eval set and report citation precision / abstention."""
    _configure_logging(verbose)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evals.harness import format_report, run_eval_set, write_baseline_file

    with console.status("running eval set..."):
        summary = run_eval_set()

    console.print(format_report(summary))
    if write_baseline:
        path = write_baseline_file(summary)
        console.print(f"[green]wrote[/green] {path}")
    if summary.failed_hard:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
