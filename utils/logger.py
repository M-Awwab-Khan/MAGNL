"""
utils/logger.py

Rich-based console logging for the pipeline.
Shows agent transitions, timing, and results clearly.
"""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.syntax import Syntax
from rich.table import Table
from rich import print as rprint

console = Console()


def log_start(job_id: str, prompt: str) -> None:
    console.print(
        Panel(
            f"[bold cyan]Job:[/] {job_id}\n[bold]Prompt:[/] {prompt}",
            title="[bold green]Manim Agent Starting[/]",
            border_style="green",
        )
    )


def log_agent(name: str, message: str = "") -> None:
    icon = {
        "math_understanding": "🧮",
        "skill_loader": "📚",
        "code_writer": "✍️",
        "sandbox_executor": "⚙️",
        "tts_narration": "🎙️",
        "assembler": "🎬",
    }.get(name, "→")
    console.print(
        f"\n{icon}  [bold yellow]{name}[/]" + (f" — {message}" if message else "")
    )


def log_scene_plan(plan) -> None:
    console.print(
        Panel(
            "\n".join(
                f"  [cyan]Beat {b.index}[/] ({b.duration_hint_seconds:.0f}s): {b.concept}"
                for b in plan.beats
            ),
            title=f"[bold]Scene Plan: {plan.title}[/]",
            border_style="cyan",
        )
    )


def log_code(code: str, attempt: int) -> None:
    console.print(f"\n[dim]Generated code (attempt {attempt}):[/]")
    syntax = Syntax(
        code[:2000] + ("..." if len(code) > 2000 else ""),
        "python",
        theme="monokai",
        line_numbers=True,
    )
    console.print(syntax)


def log_retry(attempt: int, error: str) -> None:
    console.print(
        Panel(
            f"[red]{error[:500]}[/]",
            title=f"[bold red]Retry {attempt} — Execution Failed[/]",
            border_style="red",
        )
    )


def log_success(final_path: str, timings: dict) -> None:
    table = Table(title="Pipeline Timings", show_header=True)
    table.add_column("Stage", style="cyan")
    table.add_column("Duration", justify="right")
    total = 0.0
    for stage, duration in timings.items():
        table.add_row(stage, f"{duration:.2f}s")
        total += duration
    table.add_row("[bold]TOTAL[/]", f"[bold]{total:.2f}s[/]")
    console.print(table)

    console.print(
        Panel(
            f"[bold green]{final_path}[/]",
            title="✅ Animation Ready",
            border_style="green",
        )
    )


def log_error(error: str) -> None:
    console.print(
        Panel(
            f"[red]{error}[/]",
            title="[bold red]❌ Pipeline Failed[/]",
            border_style="red",
        )
    )


def make_spinner(description: str) -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )
