"""Automated LaTeX booktabs table exporter and Matplotlib styling."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt


def apply_publication_style(font_size: float = 9.5) -> None:
    """Configure clean Matplotlib defaults for vector PDF and 300-DPI PNG figures."""
    plt.rcParams.update(
        {
            "font.size": font_size,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.8,
        }
    )


def export_booktabs_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_spec: str,
    output_path: Path | str | None = None,
) -> str:
    """Format a LaTeX booktabs tabular block and optionally write it to disk."""
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(str(cell) for cell in row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    content = "\n".join(lines)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
    return content
