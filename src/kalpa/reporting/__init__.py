from __future__ import annotations

from kalpa.reporting.html_dashboard import generate_html_dashboard
from kalpa.reporting.pr_comment import generate_pr_markdown
from kalpa.reporting.terminal import (
    render_credits_report,
    render_diff_report,
    render_run_report,
)
from kalpa.reporting.tui import KalpaTuiApp, launch_tui

__all__ = [
    "KalpaTuiApp",
    "generate_html_dashboard",
    "generate_pr_markdown",
    "launch_tui",
    "render_credits_report",
    "render_diff_report",
    "render_run_report",
]
