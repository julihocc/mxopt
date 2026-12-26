"""Reusable repository audit checks for student projects and research manuscripts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

DEFAULT_NONPORTABLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z])[A-Za-z]:\\\\"),
    re.compile(r"(?<![A-Za-z])[A-Za-z]:/(?!/)"),
    re.compile(r"/Users/"),
    re.compile(r"/home/"),
    re.compile(r"drive\.google\.com"),
)


def check_portable_paths(
    root: Path | str,
    patterns: Sequence[re.Pattern[str]] = DEFAULT_NONPORTABLE_PATTERNS,
    exclude_names: Sequence[str] = ("auditar_repositorio.py", "repo_audit.py"),
) -> list[str]:
    """Detect local absolute paths or private Drive URLs in Python scripts and notebooks."""
    base = Path(root)
    excluded = set(exclude_names)
    findings: list[str] = []
    for ext in ("*.py", "*.ipynb"):
        for file_path in base.rglob(ext):
            if file_path.name in excluded or ".venv" in file_path.parts or "__pycache__" in file_path.parts:
                continue
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            for pat in patterns:
                if pat.search(content):
                    findings.append(
                        f"Ruta no portable ({pat.pattern}) en {file_path.relative_to(base)}"
                    )
    return findings


def check_readme_transparency(
    readme_path: Path | str,
    keywords: Sequence[str] = ("inteligencia artificial", "artificial intelligence"),
) -> list[str]:
    """Verify README existence and generative-AI transparency declaration."""
    path = Path(readme_path)
    if not path.exists():
        return [f"Falta {path.name} en la raíz."]
    text = path.read_text(encoding="utf-8").lower()
    if not any(kw.lower() in text for kw in keywords):
        return [f"{path.name} no contiene declaración sobre inteligencia artificial."]
    return []


def check_bibtex_integrity(
    tex_files: Sequence[Path | str],
    bib_path: Path | str,
    check_orphans: bool = False,
) -> list[str]:
    """Verify all \\cite keys in LaTeX files exist in the BibTeX bibliography."""
    bib_p = Path(bib_path)
    if not bib_p.exists():
        return [f"Falta archivo BibTeX: {bib_p}"]
    bib_text = bib_p.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))

    cited_keys: set[str] = set()
    for tf in tex_files:
        p = Path(tf)
        if not p.exists():
            return [f"Falta archivo LaTeX: {p}"]
        txt = p.read_text(encoding="utf-8")
        for match in re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])?\{([^}]+)\}", txt):
            for k in match.split(","):
                k_clean = k.strip()
                if k_clean:
                    cited_keys.add(k_clean)

    errors: list[str] = []
    missing = sorted(cited_keys - bib_keys)
    if missing:
        errors.append(f"Citas sin entrada en {bib_p.name}: {', '.join(missing)}")
    if check_orphans:
        orphans = sorted(bib_keys - cited_keys)
        if orphans:
            errors.append(f"Entradas sin citar en {bib_p.name}: {', '.join(orphans)}")
    return errors


def check_notebooks_executed(notebook_paths: Sequence[Path | str]) -> list[str]:
    """Verify every code cell in each Jupyter notebook has a recorded execution_count."""
    errors: list[str] = []
    for nb_raw in notebook_paths:
        nb_path = Path(nb_raw)
        if not nb_path.exists():
            errors.append(f"Falta cuaderno: {nb_path}")
            continue
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        unexecuted = [i for i, c in enumerate(code_cells) if c.get("execution_count") is None]
        if unexecuted:
            errors.append(f"Celdas de código sin ejecutar en {nb_path.name}: {unexecuted}")
    return errors


def check_forbidden_terms(
    files: Sequence[Path | str],
    forbidden_terms: Sequence[str],
) -> list[str]:
    """Check text files for forbidden internal paths or anonymization leaks."""
    errors: list[str] = []
    for raw in files:
        p = Path(raw)
        if not p.exists():
            continue
        txt_lower = p.read_text(encoding="utf-8", errors="ignore").lower()
        for term in forbidden_terms:
            if term.lower() in txt_lower:
                errors.append(f"Término prohibido '{term}' encontrado en {p.name}")
    return errors


def audit_repository(
    root: Path | str,
    expected_files: Sequence[str] = (),
    tex_files: Sequence[Path | str] = (),
    bib_path: Path | str | None = None,
    notebooks: Sequence[Path | str] = (),
    check_transparency: bool = True,
) -> list[str]:
    """Run standard repository reproducibility audit and return list of error strings."""
    base = Path(root)
    errors: list[str] = []

    for rel in expected_files:
        if not (base / rel).exists():
            errors.append(f"Archivo faltante: {rel}")

    errors.extend(check_portable_paths(base))
    if check_transparency:
        errors.extend(check_readme_transparency(base / "README.md"))
    if tex_files and bib_path is not None:
        errors.extend(check_bibtex_integrity(tex_files, bib_path))
    if notebooks:
        errors.extend(check_notebooks_executed(notebooks))

    return errors
