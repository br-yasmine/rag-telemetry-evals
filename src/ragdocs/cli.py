"""Command-line interface: ``ragdocs <command> [--config configs/baseline.yaml]``.

Commands
    download   fetch the pinned HTML docs into data/raw/
    build      download (if needed), parse, chunk, embed and index
    ask        answer one question with citations (builds the index on first use)
    chat       ask questions interactively
    search     show the retrieved chunks only (no LLM), to inspect retrieval
    info       show what the current index contains
    eval       score retrieval on the evaluation set (Recall@k, MRR, nDCG)
    errors     explain every retrieval failure and confirm its cause
    compare    compare logged experiments question by question
    label      write and label evaluation questions interactively
    pages      find a documentation page's label by its title
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__
from .config import ConfigError, load_config
from .download import corpus_is_ready, download_all
from .generate import Answer, OllamaError, answer, ollama_available
from .compare import CompareError
from .labels import LabelError
from .index import IndexNotFoundError, StaleIndexError, build_index, index_status, read_index_manifest
from .retrieve import Hit, Retriever

console = Console()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _snippet(text: str, width: int = 220) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def render_hits(hits: list[Hit], cited: list[int] | None = None, show_text: bool = False) -> Table:
    table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, expand=True)
    table.add_column("#", justify="right", style="bold", width=3)
    if cited is not None:
        table.add_column("cited", justify="center", width=5)
    table.add_column("score", justify="right", width=6)
    table.add_column("source", ratio=3)
    table.add_column("link", ratio=4, overflow="fold", style="dim")
    for hit in hits:
        source = Text(hit.citation)
        if show_text:
            source.append("\n" + _snippet(hit.text), style="italic dim")
        row = [str(hit.rank)]
        if cited is not None:
            row.append("[green]●[/]" if hit.rank in cited else "[dim]·[/]")
        row += [f"{hit.score:.3f}", source, hit.url]
        table.add_row(*row)
    return table


def render_answer(result: Answer, experiment: str, show_context: bool = False) -> None:
    console.print()
    console.print(
        Panel(
            Markdown(result.text),
            title=f"[bold]{result.question}[/]",
            title_align="left",
            border_style="red" if result.refused else "cyan",
            padding=(1, 2),
        )
    )
    console.print(render_hits(result.sources, cited=result.cited, show_text=show_context))
    notes = []
    if result.refused:
        notes.append("[yellow]the model said the excerpts do not contain the answer[/]")
    elif not result.cited:
        notes.append("[yellow]no \\[n] citation found in the answer[/]")
    if result.invalid_citations:
        notes.append(f"[red]cited sources that do not exist: {result.invalid_citations}[/]")
    footer = (
        f"retrieval {result.retrieval_s * 1000:.0f} ms · generation {result.generation_s:.1f} s · "
        f"{result.model} · experiment '{experiment}'"
    )
    console.print(f"[dim]{footer}[/]")
    for note in notes:
        console.print(f"  ! {note}")
    console.print()


def answer_to_json(result: Answer) -> dict:
    return {
        "question": result.question,
        "answer": result.text,
        "cited": result.cited,
        "invalid_citations": result.invalid_citations,
        "refused": result.refused,
        "timings_s": {"retrieval": round(result.retrieval_s, 4), "generation": round(result.generation_s, 3)},
        "model": result.model,
        "sources": [asdict(hit) for hit in result.sources],
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _ensure_index(config, auto_build: bool = True) -> None:
    status = index_status(config)
    if status == "ready":
        return
    if not auto_build:
        raise IndexNotFoundError(f"Index for '{config.experiment}' is {status}. Run `ragdocs build`.")
    reason = "no index yet" if status == "missing" else "the config changed since the last build"
    console.print(f"[yellow]Building the '{config.experiment}' index first ({reason}). This runs once.[/]")
    if not corpus_is_ready(config):
        download_all(config)
    build_index(config, force=True)


def _ensure_ollama(config) -> None:
    ok, message = ollama_available(config)
    if not ok:
        raise OllamaError(message)


def cmd_download(config, args) -> None:
    download_all(config, force=args.force)


def cmd_build(config, args) -> None:
    console.rule(f"[bold]ragdocs build · {config.experiment}")
    if config.description:
        console.print(f"[dim]{config.description}[/]\n")
    download_all(config, force=args.force_download)
    console.print("[bold]Index[/] → " + str(config.index_dir))
    build_index(config, force=args.force)


def cmd_ask(config, args) -> None:
    _ensure_index(config)
    _ensure_ollama(config)
    retriever = Retriever(config)
    result = answer(config, retriever, args.question, k=args.k)
    if args.json:
        print(json.dumps(answer_to_json(result), indent=2, ensure_ascii=False))
    else:
        render_answer(result, config.experiment, show_context=args.show_context)


def cmd_chat(config, args) -> None:
    _ensure_index(config)
    _ensure_ollama(config)
    retriever = Retriever(config)
    console.print(
        Panel.fit(
            f"Ask about [bold]pandas[/] or [bold]scikit-learn[/]. "
            f"Experiment: [cyan]{config.experiment}[/]. Type [bold]quit[/] to leave.",
            border_style="cyan",
        )
    )
    while True:
        try:
            question = console.input("[bold cyan]?[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if question.lower() in {"quit", "exit", ":q"}:
            break
        if question:
            render_answer(answer(config, retriever, question, k=args.k), config.experiment, args.show_context)


def cmd_search(config, args) -> None:
    _ensure_index(config)
    hits, seconds = Retriever(config).timed_search(args.question, k=args.k)
    if args.json:
        print(json.dumps([asdict(h) for h in hits], indent=2, ensure_ascii=False))
        return
    console.print(f"\n[bold]{args.question}[/]")
    console.print(render_hits(hits, show_text=True))
    console.print(f"[dim]retrieval {seconds * 1000:.0f} ms · experiment '{config.experiment}'[/]\n")


def cmd_info(config, args) -> None:
    manifest = read_index_manifest(config)
    status = index_status(config)
    colour = {"ready": "green", "stale": "yellow", "missing": "red"}[status]
    console.print(f"Experiment [bold]{config.experiment}[/] · index [{colour}]{status}[/] · {config.index_dir}")
    if not manifest:
        return
    counts, settings = manifest["counts"], manifest["settings"]
    table = Table(box=box.SIMPLE_HEAD, show_edge=False)
    table.add_column("library")
    table.add_column("version")
    table.add_column("pages", justify="right")
    table.add_column("chunks", justify="right")
    for name, lib in manifest["libraries"].items():
        table.add_row(name, lib["version"], f"{lib['pages']:,}", f"{lib['chunks']:,}")
    table.add_row("[bold]total", "", f"[bold]{counts['documents']:,}", f"[bold]{counts['chunks']:,}")
    console.print(table)
    console.print(
        f"parsing [bold]{settings['parsing_mode']}[/] · chunks {settings['chunking']['chunk_size']} tokens "
        f"(overlap {settings['chunking']['chunk_overlap']}, mean {counts['tokens_per_chunk_mean']}) · "
        f"{settings['embedding_model']} ({settings['embedding_dim']}-d) on {settings['device']}"
    )
    t = manifest["timings_s"]
    console.print(
        f"built {manifest['built_at']} · parse {t['parse_s']}s · chunk {t['chunk_s']}s · "
        f"embed {t['embed_s']}s · store {t['store_s']}s"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragdocs",
        description="Local, cited question answering over the pandas and scikit-learn docs.",
    )
    parser.add_argument("--version", action="version", version=f"ragdocs {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-c", "--config", default=None, help="experiment config (default: configs/baseline.yaml)"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p = sub.add_parser("download", parents=[common], help="download the pinned HTML documentation")
    p.add_argument("--force", action="store_true", help="download again even if present")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("build", parents=[common], help="download, parse, chunk, embed and index")
    p.add_argument("--force", action="store_true", help="rebuild the index even if it is up to date")
    p.add_argument("--force-download", action="store_true", help="download the docs again")
    p.set_defaults(func=cmd_build)

    for name, func, help_text in (
        ("ask", cmd_ask, "answer one question with citations"),
        ("search", cmd_search, "show retrieved chunks only (no LLM)"),
    ):
        p = sub.add_parser(name, parents=[common], help=help_text)
        p.add_argument("question", help="your question, in quotes")
        p.add_argument("-k", type=int, default=None, help="number of chunks to retrieve (default: config)")
        p.add_argument("--json", action="store_true", help="print machine-readable JSON")
        if name == "ask":
            p.add_argument("--show-context", action="store_true", help="show a snippet of each source")
        p.set_defaults(func=func)

    p = sub.add_parser("chat", parents=[common], help="ask questions interactively")
    p.add_argument("-k", type=int, default=None, help="number of chunks to retrieve (default: config)")
    p.add_argument("--show-context", action="store_true", help="show a snippet of each source")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("info", parents=[common], help="show what the index contains")
    p.set_defaults(func=cmd_info)

    from .eval_cli import register as register_eval_commands

    register_eval_commands(sub, common)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        args.func(config, args)
    except (
        ConfigError, IndexNotFoundError, StaleIndexError, OllamaError, FileNotFoundError, LabelError, CompareError,
    ) as error:
        console.print(f"[bold red]error:[/] {error}")
        return 1
    except KeyboardInterrupt:
        console.print("\n[dim]interrupted[/]")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
