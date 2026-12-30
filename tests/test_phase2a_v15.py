"""Phase 2A (Design Plan v15.2) unit & integration tests across discover, groups, lint, jev, scoring, assign, viz, trace."""

from __future__ import annotations

import json
import numpy as np
import pytest

from constella.core import (
    Category,
    CategoryTree,
    Group,
    Item,
    Taxonomy,
    assign,
    cards,
    cluster_outliers,
    group,
    lint,
    lint_overlap,
    nearest_groups,
    neighbors_summary,
    render_card_page,
    render_group_index,
    sample_line,
    shortlist_criteria,
)
from constella.providers import (
    Question,
    get_cutoffs,
    preview_prompts,
    render_wire_request,
    score_coarse_to_fine,
    score_hybrid,
)
from constella.trace import RunTrace, read_trace, write_retrospective_bundle
from constella.viz import DEFAULT_MAX_POINTS, MapData, draw_interactive_map, map_region

from .providers.fakes import fake


# --- 1. discover.py: independent body/media/link truncation, compact index, paging, 1024-d helpers ---


def test_sample_line_independent_body_media_link_truncation():
    long_body = "A" * 300
    item = Item(
        id="i1",
        text=long_body,
        meta={
            "author": "alice",
            "domain": "github.com",
            "evidence": {
                "media": ["◇Diagram showing multi-agent orchestration pipeline with memory layers " + "M" * 150],
                "link": ["→awesome-agents: Open source agent framework " + "L" * 100],
            },
        },
    )
    line = sample_line(item, fields=("author", "domain"))
    assert line.startswith("[alice|github.com] " + "A" * 150)
    assert "◇Diagram showing multi-agent" in line
    assert "→awesome-agents:" in line
    # Verify independent truncation limits
    media_part = line.split("◇", 1)[1].split(" →", 1)[0]
    link_part = line.split("→", 1)[1]
    assert len(media_part) <= 100
    assert len(link_part) <= 70


def test_sample_line_media_only_item_and_sensitive_item():
    media_only = Item(id="m1", text="", meta={"media": "Video transcript about Postgres indexing"})
    assert sample_line(media_only) == "◇Video transcript about Postgres indexing"

    secret = Item(id="s1", text="top secret", meta={"media": "secret media", "link": "secret link"}, sensitive=True)
    assert sample_line(secret) == "(sensitive item, text withheld)"


def test_render_group_index_and_card_page_at_k_200():
    rng = np.random.default_rng(7)
    n_groups = 200
    fake_cards = []
    items = []
    groups = []
    for gid in range(n_groups):
        item_id = f"item-{gid}"
        items.append(Item(item_id, f"topic{gid} content"))
        vec = rng.standard_normal(8).astype(np.float32)
        vec /= np.linalg.norm(vec)
        groups.append(Group(id=gid, ids=[item_id], size=1, centroid=vec, cohesion=0.95, central=[item_id], spread=[]))
    fake_cards = cards(items, groups)
    index_text = render_group_index(fake_cards, prefix="f")
    # Every single group including the smallest last cluster gf199 must appear
    assert "gf0 |" in index_text
    assert "gf199 |" in index_text
    assert len(index_text.splitlines()) == n_groups + 2

    page = render_card_page(fake_cards, start=191, end=200, prefix="f")
    assert "Showing groups 191..200 of 200" in page
    assert "gf190" in page and "gf199" in page
    assert "gf0 " not in page


def test_exact_neighbors_summary_and_cluster_outliers():
    ref_ids = ["r1", "r2", "r3", "r4"]
    ref_vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.95, 0.05, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    ref_labels = {"r1": ["AI/Agents"], "r2": ["AI/Agents"], "r3": ["Design"], "r4": ["Cooking"]}
    q_ids = ["q1", "r1"]
    q_vecs = np.array([[0.99, 0.01, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)

    summary = neighbors_summary(q_ids, q_vecs, ref_ids, ref_vecs, ref_labels, k=2)
    assert summary["items"] == 2
    assert summary["top_labels"][0][0] == "AI/Agents"
    # Self exclusion: r1 should not list r1 as its own neighbor
    assert all(nid != "r1" for nid, _, _ in summary["per_item"]["r1"])

    outliers = cluster_outliers(["a", "b", "c", "out"], np.array([[1, 0], [0.99, 0.01], [0.98, 0.02], [-1, 0]], dtype=np.float32), top=1)
    assert outliers[0][0] == "out"
    assert outliers[0][1] < 0


# --- 2. groups.py: nearest_groups bugfix & k=200 reachability ---


def test_nearest_groups_never_lists_self_with_two_groups():
    g0 = Group(0, ["a"], 1, np.array([1.0, 0.0], dtype=np.float32), 1.0, ["a"], [])
    g1 = Group(1, ["b"], 1, np.array([0.0, 1.0], dtype=np.float32), 1.0, ["b"], [])
    near = nearest_groups([g0, g1], n=2)
    assert [j for j, _ in near[0]] == [1]
    assert [j for j, _ in near[1]] == [0]


def test_leiden_reaches_high_k():
    rng = np.random.default_rng(42)
    # 400 items across 40 tight blobs -> asking for k=40 or k=80 should reach high cluster counts cleanly
    centers = rng.standard_normal((50, 16)).astype(np.float32)
    vecs = np.vstack([c + 0.05 * rng.standard_normal((10, 16)).astype(np.float32) for c in centers])
    ids = [f"i{n}" for n in range(len(vecs))]
    gs = group(vecs, ids, k=50)
    assert 40 <= len(gs) <= 60


# --- 3. lint.py: advisory >=0.85 description-overlap lint ---


def test_lint_overlap_flags_similar_categories():
    tax = Taxonomy(
        CategoryTree(
            (
                Category("c1", "AI Agents", "Posts about AI agents, for example tool-use loops."),
                Category("c2", "Agentic AI", "Posts about agentic AI systems, for example autonomous loops."),
                Category("c3", "Cooking", "Recipes and cooking techniques, for example sourdough bread."),
            )
        )
    )
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.95, 0.31, 0.0],  # cosine ~0.95 >= 0.85
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    overlaps = lint_overlap(tax, vecs, threshold=0.85)
    assert len(overlaps) == 1
    assert overlaps[0].rule == "high_overlap"
    assert overlaps[0].stable_id == "c1"
    assert "Agentic AI" in overlaps[0].message

    combined = lint(tax, category_vectors={"c1": vecs[0], "c2": vecs[1], "c3": vecs[2]})
    assert any(w.rule == "high_overlap" for w in combined)


# --- 4. jev.py & scoring.py: wire renderer, 128-char validation, cutoffs, preview, Arms B & D ---


def test_cutoff_registry_decouples_choice_secondary():
    noul = get_cutoffs("typesafe", "noul")
    choice_small = get_cutoffs("typesafe", "choice", n_options=15)
    choice_large = get_cutoffs("typesafe", "choice", n_options=200)
    assert noul.accept == 0.80 and noul.secondary_accept == 0.85
    assert choice_small.accept == 0.50 and choice_small.secondary_accept == 0.25
    assert choice_large.accept < choice_small.accept
    assert choice_large.secondary_accept < choice_small.secondary_accept


def test_validate_wire_names_flags_long_and_colliding():
    long_path = "Root/" + "x" * 140 + "/Leaf"
    q = Question(
        "choice",
        "Which?",
        options={"a": "desc a", "b": "desc b"},
        option_names={"a": long_path, "b": "Other/" + "x" * 140 + "/Leaf"},
    )
    warns = q.validate_wire_names()
    assert len(warns) == 2
    assert all("exceeds 128 chars" in w for w in warns)


def test_preview_prompts_matches_wire_renderer():
    tax = Taxonomy(
        CategoryTree(
            (
                Category("ai", "AI", "Posts about AI, for example LLMs."),
                Category("cook", "Cooking", "Posts about cooking, for example recipes."),
            )
        )
    )
    items = [Item("1", "Building an LLM agent"), Item("2", "Sourdough starter guide")]
    client = fake("typesafe", lambda *_: {"type": "choice", "choice": "AI", "probabilities": {"AI": 0.9, "Cooking": 0.05, "uncategorized": 0.03, "needs_new_category": 0.02}})
    prev = preview_prompts(client, items, tax, kind="choice", max_items=1)
    assert prev.provider == "typesafe"
    assert prev.kind == "choice"
    assert prev.option_count == 4  # ai, cook, __new_category__, __none__
    assert prev.total_bytes > 0 and prev.estimated_tokens > 0 and len(prev.manifest_hash) == 64
    parsed = json.loads(prev.manifest_json)
    assert len(parsed["requests"]) == 1
    req = parsed["requests"][0]
    assert req["state"] == "Building an LLM agent"
    assert "AI" in req["questions"]["q0"]["criteria"]
    # Verify render_wire_request directly matches
    assert render_wire_request("typesafe", client.model, req["state"], req["questions"]) == req


def test_arm_b_coarse_to_fine_routes_through_non_scorable_containers():
    tax = Taxonomy(
        CategoryTree(
            (
                Category("tech", "Tech", "Technology container, for example AI and coding.", scorable=False),
                Category("ai", "AI", "AI systems, for example LLMs.", parent_stable_id="tech", scorable=True),
                Category("web", "Web", "Web dev, for example React.", parent_stable_id="tech", scorable=True),
                Category("life", "Life", "Life topics, for example cooking.", scorable=False),
                Category("cook", "Cooking", "Recipes, for example bread.", parent_stable_id="life", scorable=True),
            ),
            max_categories=2,
        )
    )
    items = [Item("1", "LLM agents tutorial")]

    def answer(name, q, shared):
        if q["type"] == "noul":
            return {"type": "noul", "noul": 0.92 if '"Tech"' in q["instructions"] else 0.05}
        # Step 2 choice should only contain Tech's scorable children (Tech/AI, Tech/Web)
        assert "Tech/AI" in q["criteria"] and "Life/Cooking" not in q["criteria"]
        return {
            "type": "choice",
            "choice": "Tech/AI",
            "probabilities": {"Tech/AI": 0.85, "Tech/Web": 0.08, "uncategorized": 0.04, "needs_new_category": 0.03},
        }

    run = score_coarse_to_fine(fake("typesafe", answer), items, tax, step1_accept=0.50, step2_kind="choice")
    assert run.choice_selections["1"] == "ai"
    assert run.scores["1"]["ai"] == pytest.approx(0.85)


def test_arm_d_hybrid_choice_then_noul_verification():
    tax = Taxonomy(
        CategoryTree(
            (
                Category("ai", "AI", "AI systems, for example LLMs."),
                Category("code", "Coding", "Software dev, for example Python."),
                Category("cook", "Cooking", "Recipes, for example bread."),
            ),
            max_categories=2,
        )
    )
    items = [Item("1", "Python library for LLM agents")]
    seen_types = []

    def answer(name, q, shared):
        seen_types.append(q["type"])
        if q["type"] == "choice":
            return {
                "type": "choice",
                "choice": "AI",
                "probabilities": {"AI": 0.48, "Coding": 0.42, "Cooking": 0.05, "uncategorized": 0.03, "needs_new_category": 0.02},
            }
        # Step 2 noul verifies top-2 (AI and Coding) independently
        return {"type": "noul", "noul": 0.93 if ('"AI"' in q["instructions"] or '"Coding"' in q["instructions"]) else 0.05}

    run = score_hybrid(fake("typesafe", answer), items, tax, top_k=2)
    assert "choice" in seen_types and "noul" in seen_types
    assert run.scores["1"] == {"ai": 0.93, "code": 0.93}
    assert "cook" not in run.scores["1"]


# --- 5. assign.py: choice secondary decoupling, absent-prob fix, branch-mass rollup, max_per_root ---


def test_assign_choice_secondary_decoupled_and_branch_mass_rollup():
    tax = Taxonomy(
        CategoryTree(
            (
                Category("ai", "AI", "AI topics, for example models."),
                Category("agents", "Agents", "AI agents, for example tool loops.", parent_stable_id="ai"),
                Category("rag", "RAG", "Retrieval, for example vector search.", parent_stable_id="ai"),
                Category("career", "Career", "Jobs and hiring, for example interviews."),
            ),
            max_categories=2,
        )
    )
    # Choice secondary decoupled: primary 0.55 >= 0.50, secondary 0.30 >= 0.25
    res = assign(
        {"i1": {"agents": 0.55, "career": 0.30, "rag": 0.05}},
        tax,
        accept=0.50,
        secondary_accept=0.25,
        choice_selections={"i1": "agents"},
    )["i1"]
    assert [(m.category_stable_id, m.role) for m in res.categories] == [("agents", "primary"), ("career", "secondary")]

    # Branch-mass rollup: ai=0.35, agents=0.30, rag=0.30 -> total 0.95 >= 0.80 -> promotes instead of unplaced
    res_rollup = assign(
        {"i2": {"ai": 0.35, "agents": 0.30, "rag": 0.30}},
        tax,
        accept=0.80,
        choice_selections={"i2": "ai"},
        branch_mass_rollup=True,
    )["i2"]
    assert res_rollup.derived_disposition == "placed"
    assert len(res_rollup.categories) == 1
    assert res_rollup.categories[0].confidence == pytest.approx(0.95)

    # Absent-probability fix: when row is non-empty and choice is missing from row, do not force-accept choice
    res_absent = assign(
        {"i3": {"career": 0.10}},
        tax,
        accept=0.80,
        choice_selections={"i3": "agents"},
        branch_mass_rollup=False,
    )["i3"]
    assert res_absent.categories == []


def test_shortlist_criteria_max_per_root_diversifies():
    tax = Taxonomy(
        CategoryTree(
            (
                Category("ai", "AI", "AI, for example LLMs."),
                Category("a1", "Agents", "Agents, for example MCP.", parent_stable_id="ai"),
                Category("a2", "RAG", "RAG, for example vectors.", parent_stable_id="ai"),
                Category("a3", "Evals", "Evals, for example benchmarks.", parent_stable_id="ai"),
                Category("career", "Career", "Career, for example interviews."),
            )
        )
    )
    criteria = tax.to_criteria("categories")
    # Make all 4 AI nodes closer than Career, then cap max_per_root=2 for n_categories=3
    crit_vecs = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.05],
            [0.98, 0.10],
            [0.97, 0.15],
            [0.50, 0.86],
        ],
        dtype=np.float32,
    )
    item_vecs = np.array([[1.0, 0.0]], dtype=np.float32)
    picked = shortlist_criteria(["i1"], item_vecs, criteria, crit_vecs, n_categories=3, taxonomy=tax, max_per_root=2)["i1"]
    assert len(picked) == 3
    assert "career" in picked


# --- 6. viz.py: DEFAULT_MAX_POINTS, map_region (box/circle/polygon), interactive HTML ---


def test_viz_map_region_and_interactive_html(tmp_path):
    assert DEFAULT_MAX_POINTS == 15_000
    coords = MapData(
        ids=("p0", "p1", "p2", "p3"),
        xy=np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0], [2.0, 0.5]], dtype=np.float32),
        group_ids=(0, 0, 1, 0),
        group_sizes={0: 3, 1: 1},
        group_names={0: "AI (3)", 1: "Cooking (1)"},
    )
    assert map_region(coords, "box", (0.0, 0.0, 2.5, 1.5)) == ["p0", "p1", "p3"]
    assert map_region(coords, "circle", (0.0, 0.0, 1.5)) == ["p0", "p1"]
    assert map_region(coords, "polygon", [(-0.5, -0.5), (3.0, -0.5), (3.0, 2.0), (-0.5, 2.0)]) == ["p0", "p1", "p3"]

    html_path = draw_interactive_map(coords, tmp_path / "map.html", snippets={"p0": "Hello <script>x</script>"}, map_id="m42")
    html = html_path.read_text(encoding="utf-8")
    assert "Mouse Lasso" in html
    assert "AI (3)" in html and "Cooking (1)" in html
    assert "<script>x</script>" not in html  # escaped


# --- 7. trace/: milestones + two-tier narrative + retrospective_bundle.md ---


def test_trace_milestones_and_retrospective_bundle(tmp_path):
    with RunTrace(tmp_path, "run4") as t:
        t.milestone("Gate 1", "Confirmed owner intent for https://secret.example/x", metrics={"items": 7992})
        t.step("groups", "Macro Leiden pass", counts={"items_in": 7992, "groups": 35})
        t.milestone("Gate 2", "Frozen L1-L4 draft tree", metrics={"folders": 140})

    got = read_trace(tmp_path / "run4" / "trace.jsonl")
    assert len(got["milestones"]) == 2
    assert "https://secret.example/x" not in got["milestones"][0]["summary"]
    page_html = (tmp_path / "run4" / "trace.html").read_text(encoding="utf-8")
    assert "Executive Narrative" in page_html
    assert "Raw Tool-Call Log" in page_html

    bundle_path = tmp_path / "run4" / "retrospective_bundle.md"
    md = write_retrospective_bundle(
        tmp_path / "run4" / "trace.jsonl",
        bundle_path,
        extra_sections={"Benchmark Summary": "Arm A vs B vs C vs D"},
    )
    assert bundle_path.exists()
    assert "# Run Retrospective Bundle" in md
    assert "Gate 1" in md and "Gate 2" in md
    assert "Benchmark Summary" in md
