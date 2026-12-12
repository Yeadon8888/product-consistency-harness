"""Stage 7 visual HTML audit & consistency diff reporting package."""

from consistency_harness.reporting.html_report import (
    ReportBundle,
    generate_html_report,
    load_run_bundle,
    render_html_report,
)

__all__ = [
    "ReportBundle",
    "load_run_bundle",
    "render_html_report",
    "generate_html_report",
]
