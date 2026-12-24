"""One fixed taxonomy used across the core tests: eight categories and two facets."""

from constella.core.models import Category, CategoryTree, Facet, FacetValue
from constella.core.taxonomy import Taxonomy


def cat(sid, name, parent=None, **kw):
    return Category(sid, name, kw.pop("description", f"Posts about {name}, for example a {name} guide."), parent, **kw)


def value(sid, facet, slug):
    return FacetValue(sid, facet, slug, slug.title(), f"The item is a {slug}, for example a {slug} page.")


def taxonomy(max_categories=2):
    return Taxonomy(
        CategoryTree((
            cat("ai", "AI"), cat("agents", "Agents", "ai"), cat("mcp", "MCP", "agents"), cat("rag", "RAG", "ai"),
            cat("life", "Life"), cat("food", "Food", "life"), cat("travel", "Travel", "life"), cat("box", "Box", scorable=False),
        ), max_categories=max_categories),
        (
            Facet("format", "format", "Format", "What kind of thing it is.", "single", values=(value("repo", "format", "repo"), value("video", "format", "video"))),
            Facet("project", "project", "Project", "Which project it helps.", "multi", values=(value("kosha", "project", "kosha"), value("tots", "project", "tots"))),
        ),
    )
