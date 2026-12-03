"""
Terminal CLI for running the LangGraph Research Assistant without a browser.

Examples:
    python cli.py --thread-id my-chat
    python cli.py --query "Explain LangGraph conditional edges"
    python cli.py --simulate-error --query "Malaysia enterprise AI trends"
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


def run_turn(graph, query: str, thread_id: str, max_iterations: int) -> None:
    """Run one question and print node progress + final answer in the terminal."""
    thread_cfg = {"configurable": {"thread_id": thread_id}}
    console.print(f"\n[bold cyan]Thread:[/bold cyan] `{thread_id}`")

    errors: list[str] = []
    with console.status("[bold green]Working on it...", spinner="dots"):
        for event in graph.stream(
            {"messages": [HumanMessage(content=query)], "max_iterations": max_iterations},
            config=thread_cfg,
            stream_mode="updates",
        ):
            for node_name, update in event.items():
                traces = update.get("execution_trace", [])
                if traces:
                    latest = traces[-1]
                    badge = "[green]✔[/green]" if latest.get("status", "ok") == "ok" else "[yellow]⚠[/yellow]"
                    console.print(f"  {badge} [bold]{node_name}[/bold]: {latest.get('summary', '')}")
                if update.get("errors"):
                    errors = list(update["errors"])

    for err in errors:
        console.print(Panel(err, title="[yellow]Handled Error[/yellow]", border_style="yellow"))

    snap = graph.get_state(thread_cfg)
    msgs = snap.values.get("messages", []) if snap and snap.values else []
    if msgs:
        answer = extract_text_content(msgs[-1].content)
        console.print(Panel(Markdown(answer), title="[bold green]Answer[/bold green]", border_style="green", padding=(1, 2)))


def show_sources(sources: list[dict]) -> None:
    """Print all sources saved in the active thread as a table."""
    if not sources:
        console.print("[dim]No sources saved in this chat yet.[/dim]")
        return

    table = Table(title="Saved Sources", show_lines=True)
    table.add_column("ID", style="bold cyan", width=5)
    table.add_column("Type", style="magenta", width=22)
    table.add_column("Title", style="white")
    table.add_column("Link / Path", style="blue")

    for src in sources:
        table.add_row(
            f"[{src.get('citation_id')}]",
            str(src.get("source_type", "")),
            str(src.get("title", "")),
            str(src.get("url", "")),
        )
    console.print(table)


def main() -> int:
    parser = argparse.ArgumentParser(description="LangGraph Research Assistant CLI")
    parser.add_argument("--thread-id", default="cli-default", help="Chat thread ID saved in SQLite")
    parser.add_argument("--query", default=None, help="Run a single question and exit")
    parser.add_argument("--provider", default=None, choices=["gemini", "groq", "openrouter"], help="Free AI provider")
    parser.add_argument("--model", default=None, help="Model ID to use")
    parser.add_argument("--simulate-error", action="store_true", help="Simulate a web_search timeout")
    args = parser.parse_args()

    if args.simulate_error:
        set_simulate_web_error(True)

    cfg = load_config(provider_override=args.provider, model_override=args.model)
    try:
        graph = build_research_graph(config=cfg)
    except ValueError as exc:
        console.print(Panel(str(exc), title="[bold red]Setup Needed[/bold red]", border_style="red"))
        return 1

    if args.query:
        run_turn(graph, args.query, args.thread_id, cfg.max_iterations)
        return 0

    thread_id = args.thread_id
    console.print(
        Panel(
            "[bold]LangGraph Research Assistant CLI[/bold]\n"
            f"Model: `{cfg.model_name}` | DB: `{cfg.checkpoint_db_path.name}` | Thread: `{thread_id}`\n\n"
            "Commands:\n"
            "  `/sources`         Show sources saved in this thread\n"
            "  `/state`           Show current thread state summary\n"
            "  `/thread <id>`     Switch to another thread\n"
            "  `/threads`         List saved threads in SQLite\n"
            "  `/simulate-error`  Toggle web search timeout test\n"
            "  `/exit`            Quit",
            border_style="cyan",
        )
    )

    while True:
        try:
            text = console.input(f"\n[bold blue]({thread_id}) You > [/bold blue]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Chat saved. Bye![/dim]")
            break

        if not text:
            continue

        cmd = text.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Chat saved. Bye![/dim]")
            break

        if cmd == "/sources":
            snap = graph.get_state({"configurable": {"thread_id": thread_id}})
            show_sources(snap.values.get("sources", []) if snap and snap.values else [])
            continue

        if cmd == "/state":
            snap = graph.get_state({"configurable": {"thread_id": thread_id}})
            vals = snap.values if snap and snap.values else {}
            console.print(
                Panel(
                    f"Thread ID: `{thread_id}`\n"
                    f"Messages: {len(vals.get('messages', []))}\n"
                    f"Sources: {len(vals.get('sources', []))}\n"
                    f"Error Simulation: {get_simulate_web_error()}\n"
                    f"Last Plan: {vals.get('research_plan', {})}",
                    title="Thread State",
                    border_style="magenta",
                )
            )
            continue

        if cmd == "/threads":
            threads = list_saved_threads(cfg.checkpoint_db_path)
            console.print(f"[bold]Saved Threads:[/bold] {', '.join(threads) if threads else 'None yet'}")
            continue

        if cmd.startswith("/thread "):
            new_id = text.split(maxsplit=1)[1].strip()
            if new_id:
                thread_id = new_id
                console.print(f"[green]Switched to thread:[/green] `{thread_id}`")
            continue

        if cmd == "/simulate-error":
            flag = not get_simulate_web_error()
            set_simulate_web_error(flag)
            console.print(f"[yellow]Simulated web timeout: {'ON' if flag else 'OFF'}[/yellow]")
            continue

        run_turn(graph, text, thread_id, cfg.max_iterations)

    return 0


if __name__ == "__main__":
    sys.exit(main())
