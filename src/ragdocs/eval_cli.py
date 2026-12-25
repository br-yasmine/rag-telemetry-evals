"""CLI commands for evaluation: ``eval``, ``errors``, ``compare``, ``label`` and ``pages``."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeElapsedColumn
from rich.table import Table

from .compare import compare_pair, latest_run, markdown_table, pick_best
from .config import PROJECT_ROOT
from .errors import CAUSES, analyse, cause_counts, errors_path, keep_confirmations, save_report
from .evaluate import EXPERIMENTS_CSV, run_evaluation, save_run
from .labels import (
    CATEGORIES,
    DEFAULT_EVAL_SET,
    LabelError,
    Page,
    load_eval_set,
    page_index,
    parse_reference,
)

console = Console()
EXAMPLE_NAME = "eval_questions.example.json"
PLAN_MIN_QUESTIONS, PLAN_MAX_QUESTIONS = 40, 60


def _eval_path(args) -> Path:
    if not getattr(args, "questions", None):
        return DEFAULT_EVAL_SET
    path = Path(args.questions)
    return path if path.is_absolute() or path.exists() else PROJECT_ROOT / path


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


# ---------------------------------------------------------------------------
# ragdocs eval
# ---------------------------------------------------------------------------

def _summary_table(eval_set) -> Table:
    table = Table(box=box.SIMPLE_HEAD, show_edge=False, title="Evaluation set", title_justify="left")
    table.add_column("library")
    table.add_column("answerable", justify="right")
    table.add_column("unanswerable", justify="right")
    counts = Counter((q.library or "unspecified", q.answerable) for q in eval_set.questions)
    for library in sorted({lib for lib, _ in counts}):
        table.add_row(library, str(counts[(library, True)]), str(counts[(library, False)]))
    table.add_row("[bold]total", f"[bold]{len(eval_set.answerable)}", f"[bold]{len(eval_set.unanswerable)}")
    return table


def _set_warnings(eval_set) -> list[str]:
    warnings = []
    n = len(eval_set.questions)
    if n < PLAN_MIN_QUESTIONS:
        warnings.append(
            f"{n} questions: the plan asks for {PLAN_MIN_QUESTIONS}-{PLAN_MAX_QUESTIONS}, "
            "so metrics on this set are only a smoke test"
        )
    if len(eval_set.unanswerable) < 3:
        warnings.append("fewer than 3 unanswerable questions: the refusal check will not say much")
    return warnings


def cmd_eval(config, args) -> None:
    from .cli import _ensure_index  # avoid a circular import at module load

    eval_set = load_eval_set(_eval_path(args), config)
    if args.check:
        console.print(f"[green]✓[/] {eval_set.path}: {len(eval_set.questions)} questions, all labels resolve")
        console.print(_summary_table(eval_set))
        for warning in _set_warnings(eval_set):
            console.print(f"[yellow]![/] {warning}")
        return

    _ensure_index(config)
    if args.answers:
        from .cli import _ensure_ollama

        _ensure_ollama(config)
    from .retrieve import Retriever

    retriever = Retriever(config)
    ks = sorted(set(args.k or (5, 10, 20)))
    # With --json, stdout carries only the JSON; status messages go to stderr.
    out = Console(stderr=True) if args.json else console
    with Progress(
        "  [bold]{task.description}", BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
        console=out, transient=True,
    ) as progress:
        task = progress.add_task("retrieving + generating" if args.answers else "retrieving", total=len(eval_set.questions))
        run = run_evaluation(
            config, eval_set, retriever, ks=ks, with_answers=args.answers, note=args.note or "",
            progress=lambda i, n: progress.update(task, completed=i),
        )

    if args.json:
        print(json.dumps(asdict(run), indent=2, ensure_ascii=False))
    else:
        render_run(run, eval_set)

    if eval_set.path.name == EXAMPLE_NAME and not args.no_log:
        out.print("[yellow]![/] the example set is never logged: its numbers are not results")
        return
    if args.no_log:
        out.print("[dim]--no-log: nothing written to results/[/]")
        return
    if run.git_dirty:
        out.print("[yellow]![/] uncommitted changes: this run's git commit does not fully describe the code")
    run_path = save_run(run)
    out.print(
        f"[dim]logged → {EXPERIMENTS_CSV.relative_to(PROJECT_ROOT)} · "
        f"details → {run_path.relative_to(PROJECT_ROOT)}[/]\n"
    )


def render_run(run, eval_set) -> None:
    console.print()
    console.rule(f"[bold]Retrieval evaluation · {run.experiment}")
    console.print(
        f"[dim]{run.eval_set} (sha {run.eval_set_sha256}) · {run.n_answerable} answerable + "
        f"{run.n_unanswerable} unanswerable · top {run.retrieve_k} retrieved · "
        f"commit {run.git_commit}{'*' if run.git_dirty else ''}[/]\n"
    )
    for warning in _set_warnings(eval_set):
        console.print(f"[yellow]![/] {warning}")

    table = Table(box=box.ROUNDED, title="Answerable questions, page-level relevance", title_justify="left")
    table.add_column("metric", style="bold")
    for k in run.ks:
        table.add_column(f"k = {k}", justify="right")
    for name, label in (("recall", "Recall@k"), ("mrr", "MRR@k"), ("ndcg", "nDCG@k"), ("precision", "Precision@k")):
        table.add_row(label, *[_fmt(run.overall.get(f"{name}@{k}")) for k in run.ks])
    console.print(table)
    console.print(
        "[dim]Precision@k counts chunks: with one relevant page and k = 5 it can stay low "
        "even when retrieval is fine.[/]"
    )

    mid = 10 if 10 in run.ks else run.ks[len(run.ks) // 2]
    for title, groups in (("by library", run.by_library), ("by category", run.by_category)):
        if len(groups) < 2 and "unspecified" in groups:
            continue
        breakdown = Table(box=box.SIMPLE_HEAD, show_edge=False, title=title, title_justify="left")
        breakdown.add_column("")
        breakdown.add_column("n", justify="right")
        for k in run.ks:
            breakdown.add_column(f"R@{k}", justify="right")
        breakdown.add_column(f"MRR@{mid}", justify="right")
        breakdown.add_column(f"nDCG@{mid}", justify="right")
        for name, values in groups.items():
            breakdown.add_row(
                name, str(values["n"]), *[_fmt(values.get(f"recall@{k}")) for k in run.ks],
                _fmt(values.get(f"mrr@{mid}")), _fmt(values.get(f"ndcg@{mid}")),
            )
        console.print(breakdown)

    first_k = run.ks[0]
    misses = [q for q in run.questions if q.answerable and (q.first_relevant_rank or 10**9) > first_k]
    misses.sort(key=lambda q: q.first_relevant_rank or 10**9, reverse=True)
    if misses:
        miss_table = Table(
            box=box.SIMPLE_HEAD, show_edge=False, title_justify="left",
            title=f"{len(misses)} question(s) with no relevant page in the top {first_k} (input for Week 3 error analysis)",
        )
        miss_table.add_column("id")
        miss_table.add_column("first hit", justify="right")
        miss_table.add_column("question", overflow="ellipsis", no_wrap=True, ratio=1)
        for q in misses[:15]:
            rank = q.first_relevant_rank
            miss_table.add_row(q.id, f"#{rank}" if rank else f">{run.retrieve_k}", q.question)
        console.print(miss_table)
        if len(misses) > 15:
            console.print(f"[dim]… {len(misses) - 15} more in the run file[/]")

    if run.answers:
        a = run.answers
        console.print(Panel.fit(
            f"refused unanswerable questions  [bold]{_pct(a['refusal_rate_unanswerable'])}[/]  (higher is better)\n"
            f"refused answerable questions    [bold]{_pct(a['false_refusal_rate'])}[/]  (lower is better)\n"
            f"answers with a citation         [bold]{_pct(a['cited_rate_answerable'])}[/]\n"
            f"…citing a labelled page         [bold]{_pct(a['cited_relevant_page_rate'])}[/]\n"
            f"generation time                 mean {a['generation_s_mean']} s · p95 {a['generation_s_p95']} s",
            title="Answers (--answers)", border_style="cyan",
        ))
    console.print(f"[dim]retrieval latency: mean {run.latency_ms['mean']} ms · p95 {run.latency_ms['p95']} ms[/]")


def _pct(value) -> str:
    return "—" if value is None else f"{value:.0%}"


# ---------------------------------------------------------------------------
# ragdocs errors
# ---------------------------------------------------------------------------

def _render_failure(failure: dict, position: str) -> None:
    evidence = failure["evidence"]
    rank = failure["first_relevant_rank"]
    missing = ", ".join(evidence["words_missing_from_page"]) or "none"
    console.print(f"\n[bold]{position} {failure['id']}[/] {escape(failure['question'])}")
    console.print(f"  labelled page: {', '.join(failure['relevant'])}")
    console.print(f"  first found at: {f'#{rank}' if rank else 'not in the top 200'}")
    for hit in failure["top_hits"]:
        console.print(
            f"  {hit['rank']}. {hit['doc_id']} [dim]({hit['boilerplate']:.0%} boilerplate)[/]\n"
            f"     [dim]{escape(hit['snippet'])}[/]"
        )
    console.print(
        f"  boilerplate hits in top 5: {evidence['boilerplate_hits_in_top_5']} · "
        f"question words on the page: {evidence['page_word_coverage']:.0%} (missing: {escape(missing)}) · "
        f"in its best chunk: {evidence['best_chunk_word_coverage']:.0%}"
    )
    console.print(f"  suggested: [cyan]{CAUSES[failure['suggested_cause']]}[/]")


def cmd_errors(config, args) -> None:
    from .cli import _ensure_index
    from .retrieve import Retriever

    eval_set = load_eval_set(_eval_path(args), config)
    _ensure_index(config)
    path = errors_path(config)
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    with console.status("Analysing failures…"):
        report = keep_confirmations(analyse(config, eval_set, Retriever(config)), previous)
    failures = report["failures"]
    save = eval_set.path.name != EXAMPLE_NAME and not args.no_log
    if save:
        save_report(report, path)

    keys = {"m": "messy_parsing", "v": "vocabulary_mismatch", "s": "answer_split", "w": "wrong_section"}
    for number, failure in enumerate(failures, start=1):
        if args.confirm and failure["confirmed_cause"]:
            continue
        _render_failure(failure, f"{number}/{len(failures)}")
        if args.confirm:
            try:
                # No default on purpose: pressing Enter must not rubber-stamp the suggestion.
                failure["confirmed_cause"] = _ask(
                    "  your verdict: \\[m]essy parsing, \\[v]ocabulary, \\[s]plit answer, \\[w]rong section> ", keys
                )
                failure["comment"] = console.input("  comment (optional)> ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]stopped; confirmed causes so far are kept[/]")
                break
            if save:
                save_report(report, path)

    suggested, confirmed = cause_counts(report, "suggested_cause"), cause_counts(report, "confirmed_cause")
    table = Table(
        box=box.ROUNDED, title_justify="left",
        title=f"{len(failures)} of {report['n_answerable']} answerable questions failed "
              f"(no labelled page in the top {report['fail_k']})",
    )
    table.add_column("cause")
    table.add_column("suggested", justify="right")
    table.add_column("confirmed", justify="right")
    for cause, label in CAUSES.items():
        table.add_row(label, str(suggested[cause]), str(confirmed[cause]))
    console.print()
    console.print(table)
    pending = len(failures) - sum(confirmed.values())
    if pending and not args.confirm:
        console.print(f"{pending} cause(s) are only suggestions. Judge them with `ragdocs errors --confirm`.")
    console.print(f"[dim]saved → {path.relative_to(PROJECT_ROOT)}[/]" if save else "[dim]not saved (example set or --no-log)[/]")


# ---------------------------------------------------------------------------
# ragdocs compare
# ---------------------------------------------------------------------------

def cmd_compare(config, args) -> None:
    runs = [latest_run(name) for name in args.experiments]
    pairs = [None] + [compare_pair(runs[0], run) for run in runs[1:]]
    if args.markdown:
        print(markdown_table(runs, pairs))
        return
    table = Table(
        box=box.ROUNDED, title_justify="left",
        title=f"Compared with {runs[0]['experiment']} · {runs[0]['n_answerable']} answerable questions",
    )
    table.add_column("experiment", style="bold")
    for heading in ("R@5", "R@10", "MRR@10", "nDCG@10", "tokens@5", "ΔR@5", "won/lost", "p"):
        table.add_column(heading, justify="right")
    table.add_column("verdict")
    for run, pair in zip(runs, pairs):
        numbers = [_fmt(run["overall"][m]) for m in ("recall@5", "recall@10", "mrr@10", "ndcg@10")]
        change = (
            [f"{pair['delta']:+.2f}", f"{len(pair['won'])}/{len(pair['lost'])}", f"{pair['p_value']:.2f}", pair["verdict"]]
            if pair else ["", "", "", "reference"]
        )
        table.add_row(run["experiment"], *numbers, f"{run['context_tokens_at_5']:.0f}", *change)
    console.print(table)
    for run, pair in zip(runs[1:], pairs[1:]):
        console.print(f"[dim]{run['experiment']}: won {', '.join(pair['won']) or '—'} · lost {', '.join(pair['lost']) or '—'}[/]")
    console.print(
        f"Best by the fixed rule (Recall@5, then MRR@10): [bold]{pick_best(runs)['experiment']}[/]\n"
        "[dim]won/lost counts questions whose Recall@5 changed; p is an exact sign test, "
        "and 0.05 or more is called inconclusive.[/]"
    )


# ---------------------------------------------------------------------------
# ragdocs pages
# ---------------------------------------------------------------------------

def _page_table(pages: list[Page], base_urls: dict[str, str]) -> Table:
    table = Table(box=box.SIMPLE_HEAD, show_edge=False)
    table.add_column("#", justify="right", style="bold")
    table.add_column("library")
    table.add_column("title")
    table.add_column("label (doc_id)", style="cyan", overflow="fold")
    for number, page in enumerate(pages, start=1):
        table.add_row(str(number), page.library, page.title, page.doc_id)
    return table


def cmd_pages(config, args) -> None:
    index = page_index(config)
    pages = index.search(args.query, limit=args.limit, library=args.library)
    if not pages:
        console.print(f"No page title or path matches {args.query!r}.")
        return
    console.print(_page_table(pages, {}))


# ---------------------------------------------------------------------------
# ragdocs label (interactive)
# ---------------------------------------------------------------------------

def _read_items(path: Path) -> tuple[dict, list]:
    """Return the document and the *same* list object that lives inside it."""
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"about": ABOUT_TEXT}
    if isinstance(raw, list):
        raw = {"about": ABOUT_TEXT, "questions": raw}
    return raw, raw.setdefault("questions", [])


ABOUT_TEXT = (
    "Hand-written evaluation questions for ragdocs. Each answerable question is labelled with the "
    "documentation page(s) that answer it (page-level, not chunk IDs). Written before looking at "
    "system output and never tuned against it. See docs/eval-guide.md."
)


def _next_id(items: list) -> str:
    numbers = [int(m.group(1)) for item in items if (m := re.fullmatch(r"q(\d+)", str(item.get("id", ""))))]
    return f"q{(max(numbers) + 1) if numbers else 1:03d}"


def _ask(prompt: str, choices: dict[str, str] | None = None, default: str | None = None) -> str:
    while True:
        value = console.input(prompt).strip()
        if not value and default is not None:
            return default
        if choices is None:
            return value
        key = value.lower()[:1]
        if key in choices:
            return choices[key]
        console.print(f"  [red]choose one of: {', '.join(choices)}[/]")


def _pick_pages(index, library: str | None) -> list[dict]:
    relevant: list[dict] = []
    console.print(
        "  Relevant page(s): paste the doc URL you would send a friend, or type words to search page titles.\n"
        "  [dim]The search looks at titles only, not at what the assistant retrieves. Press Enter when done.[/]"
    )
    while True:
        entry = console.input(f"  page {len(relevant) + 1}> ").strip()
        if not entry:
            if relevant:
                return relevant
            console.print("  [red]an answerable question needs at least one page[/]")
            continue
        if entry.startswith(("http://", "https://")) or "/" in entry:
            try:
                doc_id, heading = parse_reference(entry, index.libraries)
            except LabelError as error:
                console.print(f"  [red]{error}[/]")
                continue
            resolved = index.resolve(doc_id)
            if not resolved:
                console.print(f"  [red]{doc_id} is not in the corpus scope; try a search instead[/]")
                continue
            ref = {"url": entry} if entry.startswith("http") else {"library": resolved.split("/", 1)[0],
                                                                    "page": resolved.split("/", 1)[1]}
            relevant.append(ref)
            console.print(f"  [green]✓[/] {index.pages[resolved].title}  [dim]{resolved}{' #' + heading if heading else ''}[/]")
            continue
        pages = index.search(entry, limit=10, library=library)
        if not pages:
            console.print("  no title matches; try other words or paste the URL")
            continue
        console.print(_page_table(pages, {}))
        choice = console.input("  pick number(s), e.g. 1 or 1,3 (Enter to search again): ").strip()
        for part in filter(None, re.split(r"[,\s]+", choice)):
            if part.isdigit() and 1 <= int(part) <= len(pages):
                page = pages[int(part) - 1]
                relevant.append({"library": page.library, "page": page.path})
                console.print(f"  [green]✓[/] {page.title}  [dim]{page.doc_id}[/]")


def cmd_label(config, args) -> None:
    path = _eval_path(args)
    index = page_index(config)
    document, items = _read_items(path)
    console.print(Panel.fit(
        f"Writing questions to [bold]{path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path}[/] "
        f"({len(items)} so far, aim for {PLAN_MIN_QUESTIONS}-{PLAN_MAX_QUESTIONS}).\n"
        "Write what you really looked up, in your own words. Label the page [bold]before[/] asking the assistant.\n"
        "Leave the question empty to stop. Every question is saved as soon as it is complete.",
        title="ragdocs label", border_style="cyan",
    ))
    libraries = {"p": "pandas", "s": "scikit-learn", "b": None}
    categories = {c[0]: c for c in CATEGORIES if c != "unanswerable"}
    while True:
        qid = _next_id(items)
        try:
            text = console.input(f"\n[bold cyan]{qid}[/] question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        library = _ask("  library: \\[p]andas, \\[s]cikit-learn, \\[b]oth/neither> ", libraries)
        answerable = _ask("  answerable from the docs? \\[Y/n]> ", {"y": "yes", "n": "no"}, default="yes") == "yes"
        item = {"id": qid, "question": text, "answerable": answerable}
        if library:
            item["library"] = library
        if answerable:
            item["relevant"] = _pick_pages(index, library)
            item["category"] = _ask(
                "  category: \\[h]ow-to, \\[a]pi, \\[c]oncept, \\[t]roubleshooting (Enter to skip)> ", categories, default=""
            ) or None
        else:
            item["category"] = "unanswerable"
        notes = console.input("  notes (optional)> ").strip()
        if notes:
            item["notes"] = notes
        items.append({k: v for k, v in item.items() if v is not None})
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        console.print(f"  [green]saved {qid}[/] · {len(items)} questions")
    console.print(f"\n{len(items)} questions in {path}. Check them with `ragdocs eval --check`.")


# ---------------------------------------------------------------------------
# Parser registration
# ---------------------------------------------------------------------------

def register(sub, common) -> None:
    p = sub.add_parser("eval", parents=[common], help="score retrieval on the evaluation set (Recall/MRR/nDCG)")
    p.add_argument("--questions", default=None, help="evaluation set (default: data/eval_questions.json)")
    p.add_argument("-k", type=int, action="append", help="cut-off(s) to report; repeatable (default: 5 10 20)")
    p.add_argument("--answers", action="store_true", help="also generate answers: refusal and citation rates")
    p.add_argument("--note", default="", help="free-text note stored with the run, e.g. what changed")
    p.add_argument("--no-log", action="store_true", help="do not write to results/ (for smoke tests)")
    p.add_argument("--check", action="store_true", help="only validate the evaluation set")
    p.add_argument("--json", action="store_true", help="print the full run as JSON")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("errors", parents=[common], help="explain every retrieval failure and confirm its cause")
    p.add_argument("--questions", default=None, help="evaluation set (default: data/eval_questions.json)")
    p.add_argument("--confirm", action="store_true", help="judge each failure's cause yourself, one by one")
    p.add_argument("--no-log", action="store_true", help="do not write to results/errors/")
    p.set_defaults(func=cmd_errors)

    p = sub.add_parser("compare", parents=[common], help="compare logged experiments question by question")
    p.add_argument("experiments", nargs="+", help="experiment names; the first one is the reference")
    p.add_argument("--markdown", action="store_true", help="print a Markdown table for the README")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("label", parents=[common], help="write and label evaluation questions interactively")
    p.add_argument("--questions", default=None, help="evaluation set (default: data/eval_questions.json)")
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("pages", parents=[common], help="find a page's label by title (independent of retrieval)")
    p.add_argument("query", help="words from the page title or path, e.g. 'fillna' or 'cross validation'")
    p.add_argument("--library", choices=["pandas", "scikit-learn"], default=None)
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_pages)
