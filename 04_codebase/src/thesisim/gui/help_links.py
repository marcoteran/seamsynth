"""Help tab links to the documentation site (REQ-GUI-023); the paths, no Qt.

The docs site is built with ``mkdocs build -f 04_codebase/docs/thesisim/mkdocs.yml`` into
the ``site_dir`` that ``mkdocs.yml`` names (resolved relative to that file). When a built
site exists the Help tab opens its ``index.html``; otherwise it opens the Markdown sources
of ``04_codebase/docs/thesisim``. Both are local files: nothing is fetched from the web.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

BUILD_COMMAND = "mkdocs build -f 04_codebase/docs/thesisim/mkdocs.yml"
"""Command that builds the local docs site (run from the repository root)."""
SCOPE_PAGE = "scientific_scope"
"""Docs page "About the scientific scope" (``scientific_scope.md``)."""


@dataclass(frozen=True)
class DocsLocation:
    """Where the documentation is on this machine."""

    sources: Path | None
    """``04_codebase/docs/thesisim`` (Markdown), or ``None`` outside a source checkout."""
    site: Path | None
    """The built site's ``index.html``, or ``None`` when the site has not been built."""
    scope: Path | None
    """The "About the scientific scope" page: built HTML if present, else its Markdown."""


def docs_sources() -> Path | None:
    """``04_codebase/docs/thesisim`` next to the package sources, if this is a checkout."""
    import thesisim

    folder = Path(thesisim.__file__).resolve().parents[2] / "docs" / "thesisim"
    return folder if (folder / "mkdocs.yml").is_file() else None


def site_dir(sources: Path) -> Path:
    """The ``site_dir`` of ``sources/mkdocs.yml`` (default ``site``), resolved."""
    text = (sources / "mkdocs.yml").read_text(encoding="utf-8")
    match = re.search(r"^site_dir:\s*['\"]?([^'\"#\n]+?)['\"]?\s*(?:#.*)?$", text, re.M)
    return (sources / (match.group(1).strip() if match else "site")).resolve()


def docs_location(sources: Path | None = None) -> DocsLocation:
    """Locate the docs sources, the built site and the scientific-scope page.

    Args:
        sources: Docs source folder; default :func:`docs_sources`.
    """
    sources = sources if sources is not None else docs_sources()
    if sources is None:
        return DocsLocation(None, None, None)
    built = site_dir(sources)
    index = built / "index.html"
    site = index if index.is_file() else None
    scope_html = built / SCOPE_PAGE / "index.html"
    scope_md = sources / f"{SCOPE_PAGE}.md"
    scope = (
        scope_html
        if site is not None and scope_html.is_file()
        else scope_md
        if scope_md.is_file()
        else None
    )
    return DocsLocation(sources, site, scope)
