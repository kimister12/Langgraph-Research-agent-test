"""
Rich Interactive CLI for the SuDu AI LangGraph Research Assistant Agent.

Usage Examples:
    # Interactive multi-turn REPL with SQLite state persistence
    python cli.py --thread-id demo-thread

    # Single-shot query execution
    python cli.py --thread-id demo-thread --query "Explain LangGraph conditional edges"

    # Single-shot query with simulated primary tool outage (error handling test)
    python cli.py --simulate-error --query "What are enterprise AI trends in Malaysia?"
"""

from __future__ import annotations

import argparse
import sys

from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.config import load_config
from src.graph import build_research_graph, list_saved_threads
from src.nodes import extract_text_content
from src.tools import get_simulate_web_error, set_simulate_web_error

console = Console()


def execute_and_render_turn(graph, user_query: str, thread_id: str, max_iterations: int) -> None:
    """Stream a single research turn in the terminal with Rich formatting."""
    thread_cfg = {"configurable": {"thread_id": thread_id}}
    console.print(f"\n[bold cyan]Thread:[/bold cyan] `{thread_id}`")

    handled_errors: list[str] = []
    with console.status("[bold green]Running LangGraph workflow...", spinner="dots"):
        for event in graph.stream(
            {
                "messages": [HumanMessage(content=user_query)],
                "max_iterations": max_iterations,
            },
            config=thread_cfg,
            stream_mode="updates",
        ):
            for node_name, update in event.items():
                traces = update.get("execution_trace", [])
                if traces:
                    latest = traces[-1]
                    status = latest.get("status", "ok")
                    badge = "[green]✔[/green]" if status == "ok" else "[yellow]⚠[/yellow]"
                    console.print(f"  {badge} [bold]{node_name}[/bold]: {latest.get('summary', '')}")
                if update.get("errors"):
                    handled_errors = list(update["errors"])

    if handled_errors:
        for err in handled_errors:
            console.print(Panel(err, title="[yellow]Graceful Error Recovery[/yellow]", border_style="yellow"))

    snapshot = graph.get_state(thread_cfg)
    values = snapshot.values if snapshot and snapshot.values else {}
    messages = values.get("messages", [])
    if messages:
        answer_md = extract_text_content(messages[-1].content)
        console.print(
            Panel(
                Markdown(answer_md),
                title="[bold green]Research Assistant Response[/bold green]",
                border_style="green",
                padding=(1, 2),
            )
        )


def print_sources_table(sources: list[dict]) -> None:
    """Display all deduplicated sources stored in the active thread state."""
    if not sources:
        console.print("[dim]No sources recorded in this thread yet.[/dim]")
        return

    table = Table(title="Verified Sources in Thread State", show_lines=True)
    table.add_column("ID", style="bold cyan", width=5)
    table.add_column("Type", style="magenta", width=22)
    table.add_column("Title", style="white")
    table.add_column("URI / URL", style="blue")

    for src in sources:
        table.add_row(
            f"[{src.get('citation_id')}]",
            str(src.get("source_type", "")),
            str(src.get("title", "")),
            str(src.get("url", "")),
        )
    console.print(table)


def main() -> int:
    parser = argparse.ArgumentParser(description="SuDu AI LangGraph Research Assistant CLI")
    parser.add_argument("--thread-id", default="cli-default", help="Conversation thread ID for SQLite persistence")
    parser.add_argument("--query", default=None, help="Run a single query and exit")
    parser.add_argument("--provider", default=None, choices=["gemini", "groq", "openrouter"], help="Free-tier LLM provider")
    parser.add_argument("--model", default=None, help="Override free-tier model ID")
    parser.add_argument("--simulate-error", action="store_true", help="Simulate `web_search` outage to test error recovery")
    args = parser.parse_args()

    if args.simulate_error:
        set_simulate_web_error(True)

    cfg = load_config(provider_override=args.provider, model_override=args.model)
    try:
        graph = build_research_graph(config=cfg)
    except ValueError as exc:
        console.print(Panel(str(exc), title="[bold red]Configuration Error[/bold red]", border_style="red"))
        return 1

    if args.query:
        execute_and_render_turn(graph, args.query, args.thread_id, cfg.max_iterations)
        return 0

    active_thread = args.thread_id
    console.print(
        Panel(
            "[bold]SuDu AI — LangGraph Research Assistant CLI[/bold]\n"
            f"Model: `{cfg.model_name}` | SQLite DB: `{cfg.checkpoint_db_path.name}` | Active Thread: `{active_thread}`\n\n"
            "Commands:\n"
            "  `/sources`             Show persisted sources in current thread\n"
            "  `/state`               Inspect persisted thread state summary\n"
            "  `/thread <id>`         Switch or resume another persistent thread\n"
            "  `/threads`             List all threads saved in SQLite\n"
            "  `/simulate-error`      Toggle simulated web search failure on/off\n"
            "  `/exit`                Quit CLI",
            border_style="cyan",
        )
    )

    while True:
        try:
            user_in = console.input(f"\n[bold blue]({active_thread}) You > [/bold blue]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session saved to SQLite. Goodbye![/dim]")
            break

        if not user_in:
            continue

        cmd = user_in.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Session state persisted in SQLite. Goodbye![/dim]")
            break

        if cmd == "/sources":
            snap = graph.get_state({"configurable": {"thread_id": active_thread}})
            vals = snap.values if snap and snap.values else {}
            print_sources_table(vals.get("sources", []))
            continue

        if cmd == "/state":
            snap = graph.get_state({"configurable": {"thread_id": active_thread}})
            vals = snap.values if snap and snap.values else {}
            console.print(
                Panel(
                    f"Thread ID: `{active_thread}`\n"
                    f"Persisted Messages: {len(vals.get('messages', []))}\n"
                    f"Verified Sources: {len(vals.get('sources', []))}\n"
                    f"Simulated Web Outage: {get_simulate_web_error()}\n"
                    f"Last Research Plan: {vals.get('research_plan', {})}",
                    title="LangGraph State Snapshot",
                    border_style="magenta",
                )
            )
            continue

        if cmd == "/threads":
            threads = list_saved_threads(cfg.checkpoint_db_path)
            console.print(f"[bold]Saved SQLite Threads:[/bold] {', '.join(threads) if threads else 'None yet'}")
            continue

        if cmd.startswith("/thread "):
            new_tid = user_in.split(maxsplit=1)[1].strip()
            if new_tid:
                active_thread = new_tid
                console.print(f"[green]Switched to persistent thread:[/green] `{active_thread}`")
            continue

        if cmd == "/simulate-error":
            new_flag = not get_simulate_web_error()
            set_simulate_web_error(new_flag)
            state_str = "ENABLED (web_search will raise HTTP 504)" if new_flag else "DISABLED (normal operation)"
            console.print(f"[yellow]Fault injection {state_str}[/yellow]")
            continue

        execute_and_render_turn(graph, user_in, active_thread, cfg.max_iterations)

    return 0


if __name__ == "__main__":
    sys.exit(main())
