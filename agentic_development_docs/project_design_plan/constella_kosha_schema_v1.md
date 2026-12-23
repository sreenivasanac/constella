# Constella & Kosha Canonical Architecture & Schema (v5 — Final Pre-Build)

This specification defines the canonical domain model, **agentic primitive-toolbox architecture**, standalone 6-table local SQLite workspace schema for **Constella**, shared **`constella.trace`** local observability format, and review-hardened **Full Option 2B** in-process Postgres schema for **Kosha**.

It supersedes `v4` and aligns 1:1 with [design_plan_v14.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/project_design_plan/design_plan_v14.md) and the durable user requirements in [01_vision_and_requirements.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/requirements/01_vision_and_requirements.md), [02_locked_decisions.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/requirements/02_locked_decisions.md), and [03_empirical_findings_and_open_experiments.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/requirements/03_empirical_findings_and_open_experiments.md). Because neither **Constella**, **Kosha**, nor **FileVyasa** has external users, every interface and table is designed cleanly from first principles with zero backward-compatibility baggage.

---

## 1. Locked Architecture & Data-Modeling Decisions (**LD-01–LD-30**)

| Key | Decision | Locked Choice & Rationale |
|---|---|---|
| **A1 / C9 (LD-01)** | **Full Option 2B (Separate CategoryTree + Flat Facets)** | Separate `Category` (single-parent hierarchical tree) and `Facet` / `FacetValue` (flat 1-level orthogonal dimensions, `single` \| `multi` selection) across both `constella.core` and Kosha Postgres. Unified only internally at scoring time via flat `Criterion` objects (`Taxonomy.to_criteria()`). |
| **A1 (v13) / LD-26** | **Parent-Node Placement Default ON** | `Category.scorable = True` by default — broad items land on parent categories via deepest-node-wins on non-human candidates. Individual parents may opt out explicitly via `scorable = False` if a specific branch wants a pure container. |
| **A2 (LD-13)** | **In-Process Hosts + Standalone `constella-mcp`** | **Kosha** and **FileVyasa** import `constella.core`, `constella.providers`, and `constella.enrich` **in-process** (zero HTTP pull/PUT sync, single source of truth on Postgres / `aiosqlite`). Standalone **`constella-mcp`** (8 generic tools + 6-table local SQLite WAL) serves corpora without their own app DB (YouTube, 1Password, Dex PRM/Contacts/LinkedIn/X, Obsidian, Gmail, Workona, CSV/JSONL, PyPI users). |
| **A2 (v13) / LD-27** | **Kosha Q&A Inbox Kept; Remote Profile Sync Deferred** | **No `user_intent_profiles` table or remote profile editor in Phase 1B.** Local Claude Code / T3 Code reads `~/.local/share/smriti-memory/profile.md` directly and returns file paths for editor UX (`V13-C10`, `V13-C13`). **`intent_questions` IS kept** in Kosha Postgres to power `/organize` Q&A inbox. |
| **A3 (v13) / LD-28** | **System-1 `Choice` + `gemini-decision-2`** | `constella.providers` supports `noul`, **`choice` (2–255 options with synthetic `"__none__"` Uncategorized abstention)**, and `score` across **`gemini-decision-2`** (Index 79, 262k multimodal, $0.10/1M input / $0 output), **Fastino GLiDE**, **TypeSafe Jev**, **OpenAI Decisions**, and local MLX fallback. Phase 2 starts with a `<$0.50` 250-item Kosha head-to-head benchmark before locking the default. |
| **A4 (v13) / LD-29** | **`Miscellaneous` = Folder; `Uncategorized` = Derived State** | **`Miscellaneous`** is an optional normal `Category` leaf in `CategoryTree` (not a core state). **`Uncategorized`** is a derived state (`unplaced` = evaluated with zero categories and not skipped; `unscored` = never evaluated or stale hash), rendered as a virtual sidebar bucket and as synthetic `"__none__"` in System-1 `Choice` prompts. |
| **A5 (v13) / LD-30** | **Local Visual `trace.html` Before Phase 2** | Shared **`constella.trace`** module writes structured `runs/{run_id}/trace.jsonl` (IDs + redacted metadata only) and regenerates self-contained `runs/{run_id}/trace.html` (plus optional `127.0.0.1` loopback server), used by **both** Kosha MCP runs (Phase 2) and standalone `constella-mcp` runs (Phase 3). No laptop file paths stored in Kosha Postgres. |
| **LD-03–LD-11** | **No DAG, No Hard Depth Cap, Required Descriptions, No Presets** | Strict single-parent tree (no multi-parent DAG `parents`); zero hard depth cap (2–4 levels as playbook guidance); required non-empty 1-line `description` on every `Category`, `Facet`, and `FacetValue`; symmetric batch CRUD; zero `AssignmentPolicy` presets or mandatory pipelines in Constella core; exact rejection (`rejected`) vs. explicit branch block (`rejected_subtree`). |
| **LD-16 / V13-C8** | **8-Tool `constella-mcp` + RO SQL Escape Hatch** | 100% source-agnostic 8-tool MCP (`workspace`, `explore`, `groups`, `taxonomy`, `embed`, `enrich`, `score`, `assign`), upgraded with `explore(get, full=True)`, native `Choice` in `score`, `enrich(annotate)`, optional `groups(..., viz=True)` PNG return, atomic folder/`entity_key` helpers, `item_private_meta` (`local_only`), and `explore(sql=...)` (`mode=ro` + `PRAGMA query_only=ON`, isolated from `item_private_meta`, logging patterns to gradually phase out raw SQL). |

---

## 2. Three-Layer Architecture (In-Process Hosts + Standalone MCP + Shared Trace)

```mermaid
flowchart TB
    subgraph L1["1. Pure & Modular Constella Library (PyPI: constella)"]
        CORE["constella.core (Pure Python, Zero DB / Zero Network): Option 2B Models (scorable=True default), Taxonomy CRUD & Lint, MiniBatchKMeans/Leiden group(), terms/grep/semantic/stats/near_dupes, shortlist(), parameterized assign(), diagnose()"]
        PROV["constella.providers (jev.py): Async/Sync Multi-Provider Client (gemini-decision-2 / Fastino GLiDE / TypeSafe / OpenAI / local MLX), Noul + Choice (__none__) + Score, Typed Answer, Async ScoreCache Protocol, estimate_uncached()"]
        ENRICH["constella.enrich (Isolated Sibling, Never Imported by core): Tier-1 $0 IP-pinned SSRF httpx DOM extractor + oEmbed/arXiv/GitHub + Tier-2 Selective Batched LLM 1-line describe (appends before 2000-char cut)"]
        TRACE["constella.trace (Shared Local Observability): runs/{run_id}/trace.jsonl (IDs only) + self-contained trace.html + optional 127.0.0.1 loopback server"]
    end

    subgraph HOSTS["2A. In-Process Application Hosts (Zero Sync Layer)"]
        KOSHA["Kosha (Postgres + pgvector + Kosha MCP /mcp + Query Pipeline + Web UI /organize Q&A & /proposed + Day-2 enrich.py)"]
        FV["FileVyasa (Desktop Tauri + aiosqlite + Local Ollama + max_categories=1)"]
    end

    subgraph STANDALONE["2B. Standalone constella-mcp & CLI (Local 6-Table SQLite WAL)"]
        WS["constella.workspace (~/.local/share/constella/workspaces/{name}/): 6-table constella.db (incl. item_private_meta), vectors.npy, @sets"]
        MCP["constella-mcp (8 Generic Tools: workspace, explore(+RO-SQL, full=True), groups(+viz PNG), taxonomy, embed, enrich(+annotate), score(Noul/Choice/Score), assign)"]
        PLAY["Markdown Playbooks / MCP Prompts (bookmarks.md, workona.md, youtube.md, onepassword.md, contacts_prm.md, obsidian.md, gmail.md) + Tiny Security-Only Helpers"]
    end

    subgraph AGENTS["3. Agentic Drivers & Local Memory"]
        SMRITI["smriti-memory (~/.local/share/smriti-memory/profile.md + 3-tool smriti-mcp returning local paths; remote Kosha sync deferred)"]
        DRV["External Agents via MCP (Claude Code / T3 Code using Opus 5.6 / Neon) & Future Mode B/C Runners"]
    end

    CORE --> KOSHA
    PROV --> KOSHA
    ENRICH --> KOSHA
    TRACE --> KOSHA
    CORE --> FV
    PROV --> FV
    ENRICH --> FV
    CORE --> WS
    PROV --> MCP
    ENRICH --> MCP
    TRACE --> MCP
    WS --> MCP
    PLAY --> MCP
    SMRITI --> DRV
    DRV --> KOSHA
    DRV --> MCP
```

### Clean Separation of Responsibilities
1. **`constella.core` (Zero I/O, Zero Network, Zero Presets):** Pure data models, taxonomy mutations & lint, mathematical clustering (`MiniBatchKMeans` `group()` + `nearest_groups()`, plus optional Leiden after Phase 1A bake-off, c-TF-IDF `terms()`, `near_dupes()`), vector `shortlist()`, parameterized `assign()` (handling `Choice`, `Noul`, `Score`, and durable `HumanDecision` reconciliation), and diagnostic math (`tree_hints()`, `audit_sample()`, `near_misses`). Optional `[viz]` PNG rendering lives outside core requirements and returns a PNG path/image block for multimodal agents (`V13-C2`).
2. **`constella.providers`, `constella.enrich` & `constella.trace`:** Isolated adapters imported explicitly by hosts and `constella-mcp`, never imported by `constella.core`.
3. **Hosts & External Agents:** Own corpus storage, unit-of-organization decisions (`1Password` service vs. login, `Gmail` sender/thread vs. message, `Dex` person record vs. contact card, atomic code repos on disk), organizing strategy/policy (which `scope`, `shortlist`, `Choice` vs. `Noul`, cutoffs, `max_categories`, and direct `agent` labels to use), continuous Q&A UI/chat, and source write-back approvals.

---

## 3. Domain Mapping Across All 8 Target Sources

| Domain | Integration Mode | Unit of Organization | `CategoryTree` (Typical `max_categories`) | Orthogonal `Facet`s (`selection`) | Local-Only Private Metadata (`item_private_meta`) |
|---|---|---|---|---|---|
| **Kosha Bookmarks** | **In-process** (`constella.core` + Kosha Postgres + Kosha MCP) | Bookmark / saved post | Enduring topic domains (`2`: `primary` + optional `secondary` at stricter cutoff; optional `Miscellaneous` leaf) | `project` (`multi`, sparse), `format` (`single`: repo/paper/thread/video/tool) | — |
| **Workona Browser Bookmarks** | Future Kosha source OR `constella-mcp` + `workona.md` playbook (~7,140 tabs / 6,291 unique URLs, `Current 1–27`) | Tab / canonical URL (many bare links needing Tier-1 DOM fetch) | Enduring topic domains (`2` if tagging, `1` if moving Workona spaces) | `project` (`multi`, sparse), `format` (`single`: app/doc/article/repo/video) | — |
| **1Password + Google Sign-ins** | `constella-mcp` + tiny security-only `op` ingest/write-back helper | `service_key` (registrable domain) for scoring; `item_id` for records (`C14`) | Service hierarchy (`Finance/Banking`, `Dev/Cloud`; `1`) | `action` (`single`: keep/delete_account/update_address/unsubscribe), `login_method` (`single`), `activity` (`single`) | `username` (`additional_information`), salted `(domain, username)` dedup hash, vault provenance |
| **YouTube Saved Videos (~500)** | Claude Code + `constella-mcp` + `youtube.md` playbook | Canonical video ID (`playlist_memberships[]` kept in `meta`) | Topic hierarchy (`1` or `2`; flattened `"A - B"` if mirrored to YT playlists) | `intent` / `watch_status`, `format` (`single`: lecture/demo/talk/review) | — |
| **Dex PRM + Contacts + LinkedIn + X** | Claude Code + `constella-mcp` + `contacts_prm.md` playbook | Original source record (`candidate_person_group` reversible projection) | Relationship circle (`1` or `None`) | `domain` (`multi`), `location_hub` (`single`), `cadence` (`single`), `relationship_role` (`multi`) | Email, phone, private relationship notes (cloud sends only sanitized name/role/company unless permitted) |
| **Gmail (20k–40k)** | Claude Code + `constella-mcp` + `gmail.md` playbook (`gmail.readonly`) | Sender/domain cohort or thread | Topic/sender folder (`1`, optional `2`) | `action` (`multi`: move_newsletter/unsubscribe/delete_account/archive), `kind` (`single`: otp/receipt/newsletter/human/alert) | Full email body if restricted by agent policy |
| **Obsidian Vault (~1.2k notes)** | Claude Code + `constella-mcp` + `obsidian.md` playbook | Markdown note (`folder` kept in `meta`) | Life-area / topic tree (`1` if moving files, `2` if tagging frontmatter) | `status` (`single`: ongoing/reference/archive), `project` (`multi`) | Journal / private folders marked `sensitive=True` |
| **FileVyasa (local files/photos)** | **In-process** (`constella.core` + `aiosqlite` + Ollama) | Disk file (cohesive code repos treated as atomic folder units) | Strict physical folder (`1`) | `people` (`multi`: Aishwarya/Mom/…), `doc_type` (`single`: invoice/id/photo/screenshot) | Local file paths & reference face encodings (`chmod 700` outside git) |

---

## 4. `constella.core` & `constella.providers` Python Domain Model

```python
from __future__ import annotations
from collections.abc import AbstractSet, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

SelectionMode = Literal["single", "multi"]
CategoryRole = Literal["primary", "secondary", "other"]
AssignSource = Literal["human", "agent", "classifier", "import"]
NodeStatus = Literal["proposed", "approved", "rejected"]
RunStatus = Literal["draft", "running", "review", "promoted", "archived", "discarded"]
HumanDecisionKind = Literal["pinned", "rejected", "rejected_subtree"]
# 'unplaced' and 'unscored' together render as the virtual "Uncategorized" bucket in UIs.
# "Miscellaneous" is an optional normal Category leaf in CategoryTree (NOT a core state).
DerivedDisposition = Literal["placed", "facet_only", "unplaced", "unscored", "skipped"]

NONE_CHOICE_KEY = "__none__"  # Synthetic abstention option appended to System-1 Choice prompts
NONE_CHOICE_DESC = "Does not fit any of the categories above (leave Uncategorized for review)."


# --- 1. Corpus ---

@dataclass(frozen=True)
class Item:
    """Source-agnostic unit being organized (no private credentials or cloud-excluded fields)."""
    id: str
    text: str                                # Unified composed text (Tier 0 + appended Tier 1/2 evidence)
    title: str | None = None
    entity_key: str | None = None            # Optional grouping key (e.g. registrable_domain, canonical_video_id, folder_root)
    embedding_hash: str | None = None        # Tracks vector freshness independently
    classification_hash: str | None = None   # Detects text/evidence changes for incremental re-scoring
    meta: dict[str, Any] = field(default_factory=dict)  # Typed structured fields (source, folder, channel, company, agent_note, ...)
    sensitive: bool = False                  # Excluded from cloud embedders, scorers, LLMs, & shared traces


# --- 2. Classification Scheme (Stable Logical IDs Survive Runs & Renames) ---

@dataclass(frozen=True)
class Category:
    """One node in the strict single-parent CategoryTree (parent_stable_id + name define logical path)."""
    stable_id: str                           # Persistent logical UUID across runs, renames, & moves
    name: str                                # Display name, e.g. "MCP" (or optional normal leaf "Miscellaneous")
    description: str                         # Required 1-line factual scope (C4); never overloaded for scoring control
    parent_stable_id: str | None = None
    scorable: bool = True                    # Default ON (LD-26 / A1): broad items may land on parent; set False for pure container
    status: NodeStatus = "approved"
    origin: AssignSource = "agent"
    sort: int = 0
    color: str | None = None


@dataclass(frozen=True)
class CategoryTree:
    categories: tuple[Category, ...] = ()
    max_categories: int | None = 1           # Structural display/UI/assign default (1 FileVyasa/1Password; 2 Kosha; None unlimited)

    def path_of(self, stable_id: str) -> str:
        """Compute canonical slash path ('AI/Agents/MCP') from parent_stable_id links."""
        ...


@dataclass(frozen=True)
class FacetValue:
    stable_id: str
    facet_stable_id: str
    slug: str                                # e.g. "constella", "delete_account", "open_source_repo"
    name: str
    description: str                         # Required 1-line factual scope (C4)
    scorable: bool = True
    status: NodeStatus = "approved"
    origin: AssignSource = "agent"
    sort: int = 0


@dataclass(frozen=True)
class Facet:
    stable_id: str
    slug: str                                # e.g. "project", "format", "action", "cadence"
    name: str
    description: str                         # Required 1-line description of the dimension itself (C4)
    selection: SelectionMode = "multi"       # "single" -> max 1 value/item; "multi" -> 0..N
    status: NodeStatus = "approved"
    sort: int = 0
    color: str | None = None
    values: tuple[FacetValue, ...] = ()


@dataclass(frozen=True)
class Criterion:
    """Internal flat projection sent to decision APIs (Category & FacetValue unify only here)."""
    kind: Literal["category", "facet_value"]
    target_stable_id: str
    facet_stable_id: str | None
    key: str                                 # e.g. "cat:AI/Agents/MCP" or "facet:action/unsubscribe"
    path_or_slug: str
    description: str


@dataclass(frozen=True)
class Taxonomy:
    tree: CategoryTree
    facets: tuple[Facet, ...] = ()

    def to_criteria(self, scope: str = "scorable", targets: Sequence[str] | None = None) -> list[Criterion]:
        """Project selected scorable categories and facet values into flat Criteria."""
        ...

    def to_choice_options(
        self,
        scope: str = "scorable",
        targets: Sequence[str] | None = None,
        *,
        include_none: bool = True,
    ) -> dict[str, str]:
        """Build a 2-255 option map for System-1 Choice (e.g. gemini-decision-2), optionally appending __none__."""
        ...


# --- 3. Durable Human Decisions (Independent of Disposable Runs) ---

@dataclass(frozen=True)
class HumanDecision:
    """Survives run replacement, splits, & renames because it targets stable_id."""
    item_id: str
    target_kind: Literal["category", "facet_value", "state"]
    target_stable_id: str | None             # None when target_kind == "state"
    facet_stable_id: str | None = None       # Populated when target_kind == "facet_value"
    decision: HumanDecisionKind = "pinned"   # pinned | rejected | rejected_subtree
    role: CategoryRole | None = None         # Only when target_kind == "category" and decision == "pinned"
    pinned_state: Literal["unplaced", "skipped"] | None = None  # pin 'unplaced' = stay Uncategorized
    updated_at: str | None = None


# --- 4. Run Assignments & Parameterized assign() (Zero Presets) ---

@dataclass(frozen=True)
class CategoryMatch:
    category_stable_id: str
    role: CategoryRole                       # primary | secondary | other
    confidence: float | None = None
    source: AssignSource = "classifier"      # human | agent | classifier | import


@dataclass(frozen=True)
class FacetMatch:
    facet_stable_id: str
    facet_value_stable_id: str
    confidence: float | None = None
    source: AssignSource = "classifier"


@dataclass
class Assignment:
    item_id: str
    categories: list[CategoryMatch] = field(default_factory=list)
    facets: dict[str, list[FacetMatch]] = field(default_factory=dict)  # keyed by facet.slug
    evaluated_hash: str | None = None        # Matches Item.classification_hash when scored; detects stale items
    skipped: bool = False
    doubtful_criterion_keys: list[str] = field(default_factory=list)
    near_misses: list[tuple[str, float]] = field(default_factory=list) # top N below cutoff [(stable_id, score)]

    @property
    def derived_disposition(self) -> DerivedDisposition:
        """Never persisted redundantly; derived cleanly from facts."""
        if self.skipped:
            return "skipped"
        if self.categories:
            return "placed"
        if any(self.facets.values()):
            return "facet_only"
        return "unplaced" if self.evaluated_hash else "unscored"


def assign(
    scores: Mapping[str, Mapping[str, float]],         # {item_id: {target_stable_id: p}} (from Noul OR Choice option_probabilities)
    taxonomy: Taxonomy,
    *,
    accept: float = 0.80,                              # Primary category cutoff
    secondary_accept: float | None = None,             # Stricter cutoff for 2nd+ category (defaults to accept)
    max_categories: int | None = None,                 # Defaults to taxonomy.tree.max_categories
    facet_accept: float | Mapping[str, float] = 0.80,  # Global or per-facet-slug cutoff
    doubtful_below: float = 0.90,
    suppress_ancestors: bool = True,                   # Deepest-node-wins on agent/classifier candidates ONLY
    human_decisions: Sequence[HumanDecision] = (),
    agent_proposals: Sequence[Assignment] = (),        # Direct agent labels (`source="agent"`, never treated as human pins)
    choice_selections: Mapping[str, str] = (),         # Optional winning Choice key per item (`__none__` -> evaluated, unplaced)
    skipped_ids: AbstractSet[str] = frozenset(),
    top_near_misses: int = 3,
) -> dict[str, Assignment]:
    """Pure $0 score-to-assignment reconciliation. Re-running with different parameters costs $0."""
    ...


# --- 5. Provider Scoring (`constella.providers`) & Async/Sync ScoreCache ---

@dataclass(frozen=True)
class Question:
    """Supports Noul (yes/no), Choice (single-select 2-255 options), and Score (ordered rubric levels)."""
    kind: Literal["noul", "choice", "score"]
    instructions: str
    true: str | None = None                            # Noul only
    false: str | None = None                           # Noul only
    options: Mapping[str, str] | None = None           # Choice only: {key: 1-line description} (include __none__ for Uncategorized)
    levels: tuple[str, ...] = ()                       # Score only: ordered low -> high


@dataclass(frozen=True)
class Answer:
    """Preserves full decision output across Noul, Choice, and Score."""
    value: float | None = None                         # Noul: P(yes); Score: normalized 0..1; Choice: winning option probability
    selected: str | None = None                        # Choice only: winning key (e.g. cat stable_id or "__none__")
    confidence: float | None = None                    # Choice / Score / gemini-decision-2 Noul
    option_probabilities: dict[str, float] | None = None  # Choice only: {key: p}
    level_probabilities: tuple[float, ...] | None = None  # Score only: per-level probabilities


# Providers configured in constella.providers (jev.py):
# - "gemini"   -> "gemini-decision-2" (https://generativelanguage.googleapis.com/v1beta/decisions,
#                 $0.10/1M input, $0 output, 262k multimodal input, up to 1,000 Qs/req, Noul/Choice/Score)
# - "fastino"  -> "fastino/GLiDE"     (System One format, $0.04/1M input)
# - "typesafe" -> "jev-1.14.0"        (System One format, $0.042/1M input)
# - "openai"   -> "gpt-6-luna"        (OpenAI Decisions format, $0.10/1M input, 400 Qs/req)
# - "local"    -> optional Apple Silicon MLX (hs-decide-1-flash) for secret/sensitive items


class ScoreCache(Protocol):
    """Tiny 2-method cache protocol (async default; sync wrapper for FileVyasa/scripts).

    cache_key = sha256(provider, model, layout, exact_rendered_question_or_choice_options, item_text)
    """
    async def get_many(self, keys: Sequence[str]) -> dict[str, Answer]: ...
    async def put_many(self, entries: Mapping[str, tuple[str, str, str, Answer]]) -> None: ...
    # entry value: (provider, model, layout, Answer)
```

### Six Core Invariants Enforced by `assign()` & `taxonomy`
1. **Deepest-node-wins applies *only* to non-human candidates (with parent placement ON by default):** Because `Category.scorable = True` by default (`LD-26`), broad items land cleanly on parents when no child matches; if both parent `AI` and child `AI/Agents/MCP` pass from classifier/agent candidates, `AI/Agents/MCP` wins and ancestor `AI` is suppressed. A `human` pin on `AI` is **never** suppressed by a deeper candidate.
2. **Missing scores ≠ negative scores:** If a criterion was not scored for an item, `assign()` preserves existing `human` pins without falsely marking an unscored item as rejected. Choosing `__none__` in `Choice` explicitly sets `evaluated_hash` with zero categories (`derived_disposition = "unplaced"`, shown in the **Uncategorized** virtual sidebar bucket).
3. **Derived state, never redundant status:** `placed`, `facet_only`, `unplaced`, `unscored`, and `skipped` derive from `(categories, facets, evaluated_hash, skipped)`. `Miscellaneous` is an optional normal `Category` leaf in `CategoryTree`, not a state.
4. **Atomic cardinality & human-wins enforcement:** Human pins atomically replace conflicting `primary` pins or prior pins in the same `single`-select facet (`facet_stable_id`). Direct `agent` labels (`source="agent"`) are preserved unless rejected by a human or overridden by a higher-priority rule, and never masquerade as `human` pins.
5. **`stable_id` lifecycle rules (rename / split / merge / delete):**
   - **Rename / move:** preserves `stable_id` (existing `human_decisions` stay intact; logical path derives from `parent_stable_id`).
   - **Split:** mints fresh `stable_id` UUIDs for new children while keeping existing pins on parent until reviewed.
   - **Merge:** keeps survivor's `stable_id`, remaps `human_decisions` in one transaction, and surfaces conflicting pins/rejections for human decision rather than silently dropping them.
   - **Delete:** refuses to delete a node with active `human` pins unless given a `redirect_stable_id` (retired IDs stay recorded so rejected concepts cannot quietly resurrect).
6. **Total 2,000-character scoring text, append-never-replace enrichment & layout-aware cache keys:** The 2,000-char (~500 token) scoring limit applies to the **total composed item text** (`title + body + media extracts + appended metadata`), **not** just metadata. `constella.enrich` **appends** fetched DOM attributes or 1-line LLM descriptions to raw text (placed *before* the 2,000-char cut), preserving lead-text accuracy ([summaries.py:9-14](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/summaries.py#L9-L14)). Cache keys hash `(provider, model, layout, exact_rendered_question_or_choice_options, item_text)` so switching `by="question"`/`by="item"` or editing Choice options never serves stale answers ([jev.py:15-16](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/jev.py#L15-L16)).

---

## 5. Standalone `constella.workspace` 6-Table SQLite Schema (`constella-mcp` & CLI)

Used **only** for standalone `constella-mcp` / CLI workflows (YouTube, 1Password, Dex PRM/Contacts, Obsidian, Gmail, Workona, CSV/JSONL, external PyPI users) — **never** used by Kosha or FileVyasa. Stored outside git repos at `~/.local/share/constella/workspaces/{workspace}/`:
- `constella.db` — SQLite WAL + `PRAGMA busy_timeout = 5000`; short batched commits only (never holding write locks across API calls).
- `vectors.npy` + `vectors_meta.json` (`item_ids`, `model`, `embedding_hashes`).
- `runs/{run_id}/trace.jsonl` + regenerated self-contained `runs/{run_id}/trace.html` (via shared `constella.trace`; IDs + redacted metadata only, snippets joined locally).
- Named `@sets` persisted inside `workspace_meta` so selections (`union`/`intersect`/`except`, `@needs_you`, `@g3`) survive sessions cleanly.

```sql
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE workspace_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL                -- e.g. embedding_model, active_run_id, @sets, profile_hash, sql_audit_log
);

CREATE TABLE items (
    id TEXT PRIMARY KEY,
    entity_key TEXT,                   -- e.g. registrable_domain, canonical_video_id, folder_root
    title TEXT,
    text TEXT NOT NULL,                -- Tier 0 + appended Tier 1/2 evidence (cloud-safe when sensitive=0)
    embedding_hash TEXT,
    classification_hash TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}',  -- includes optional agent_note written via enrich(annotate)
    sensitive INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

-- Strictly local-only fields (C14 usernames, salted account hashes, contact phones/emails, private paths).
-- NEVER sent to cloud embedders, scorers, or LLMs; NEVER readable by explore(sql=...).
CREATE TABLE item_private_meta (
    item_id TEXT PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    private_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE human_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    target_kind TEXT NOT NULL CHECK (target_kind IN ('category','facet_value','state')),
    target_stable_id TEXT,
    facet_stable_id TEXT,
    decision TEXT NOT NULL CHECK (decision IN ('pinned','rejected','rejected_subtree')),
    role TEXT CHECK (role IN ('primary','secondary','other')),
    pinned_state TEXT CHECK (pinned_state IN ('unplaced','skipped')),
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX uq_sq_hd_target
    ON human_decisions(item_id, target_kind, target_stable_id)
    WHERE target_stable_id IS NOT NULL;
CREATE UNIQUE INDEX uq_sq_hd_state
    ON human_decisions(item_id)
    WHERE target_kind = 'state';
CREATE UNIQUE INDEX uq_sq_hd_primary
    ON human_decisions(item_id)
    WHERE target_kind = 'category' AND decision = 'pinned' AND role = 'primary';

CREATE TABLE runs (
    id TEXT PRIMARY KEY,               -- e.g. 'run-20261222T203000'
    status TEXT NOT NULL CHECK (status IN ('draft','running','review','promoted','archived','discarded')),
    provider TEXT,
    model TEXT,
    max_categories INTEGER,
    spend_usd REAL NOT NULL DEFAULT 0.0,
    taxonomy_json TEXT NOT NULL,
    assignments_json TEXT,
    params_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE score_cache (
    cache_key TEXT PRIMARY KEY,        -- sha256(provider, model, layout, exact_rendered_question_or_options, item_text)
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    layout TEXT NOT NULL,
    value REAL,                        -- Noul P(yes), Score normalized 0..1, or Choice top probability
    selected TEXT,                     -- Choice winning key (e.g. category stable_id or '__none__')
    confidence REAL,
    probabilities_json TEXT,           -- Choice option_probabilities dict or Score level_probabilities list
    created_at TEXT NOT NULL
);
```

### Read-Only SQL Escape Hatch Contract (`explore(sql=...)`)
- **Purpose:** Lets Claude Code / host LLM query novel structured `meta_json` shapes (e.g., YouTube duration bands + playlists, Dex company × city × last_contacted) without pre-designing a custom filter keyword for every domain.
- **Safety & Privacy Guards:** Uses a dedicated SQLite connection opened with `file:...?mode=ro` URI + `PRAGMA query_only = ON`, omits `item_private_meta` completely, enforces a strict row/token cap, and optionally saves returned `id`s directly into a `@set`.
- **Graduation & Phasing Out:** Every `explore(sql=...)` pattern is logged locally; queries that repeat across runs are promoted into typed `explore` primitives (`filter`, `stats`, `groups`) so direct SQL can be progressively deprecated and removed.

---

## 6. Hardened Greenfield Option 2B Kosha Postgres Schema (In-Process)

Kosha replaces legacy `tags` / `item_tags` / `label_runs` cleanly with Option 2B tables and **immutable `run_id`s + `user_active_runs` O(1) pointer** (fixing the fake O(1) `namespace` rename flaw). Composite FKs enforce both `user_id` ownership consistency and `run_id` isolation across every table.

> **Scope simplification (`LD-27` / `V13-C10` & `V13-C13`):** `user_intent_profiles` remote sync table is **intentionally omitted** from Phase 1B — local Claude Code / T3 Code reads `~/.local/share/smriti-memory/profile.md` directly and returns its path for editor UX. `intent_questions` **IS included** to power Kosha's Web UI `/organize` Q&A inbox.

```sql
CREATE EXTENSION IF NOT EXISTS ltree;

-- Ensure items supports composite ownership FKs:
-- ALTER TABLE items ADD CONSTRAINT uq_items_id_user UNIQUE (id, user_id);

-- 1. Immutable Organization Runs + O(1) Active Pointer
CREATE TABLE organization_runs (
    id               BIGSERIAL PRIMARY KEY,
    user_id          BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name             TEXT NOT NULL,          -- e.g. 'main-initial', 'trial-gd2-choice'
    status           TEXT NOT NULL CHECK (status IN ('draft','running','review','promoted','archived','discarded')),
    strategy         TEXT NOT NULL,          -- agentic strategy / model label
    provider         TEXT,
    model            TEXT,
    max_categories   SMALLINT DEFAULT 2,
    profile_hash     TEXT,                   -- local smriti-memory profile.md hash (metadata only; no laptop file paths stored)
    corpus_rev       TEXT,                   -- tracks item count / hash snapshot
    spend_usd        NUMERIC(12,6) NOT NULL DEFAULT 0,
    params           JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    promoted_at      TIMESTAMPTZ,
    UNIQUE (id, user_id)
);

CREATE TABLE user_active_runs (
    user_id          BIGINT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    active_run_id    BIGINT NOT NULL,
    previous_run_id  BIGINT,                 -- O(1) instant rollback target!
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (active_run_id, user_id) REFERENCES organization_runs(id, user_id),
    FOREIGN KEY (previous_run_id, user_id) REFERENCES organization_runs(id, user_id)
);

-- 2. Hierarchical Category Tree (numeric-ID LTREE + persistent stable_id + parent placement ON by default)
CREATE SEQUENCE categories_id_seq;

CREATE TABLE categories (
    id              BIGINT PRIMARY KEY DEFAULT nextval('categories_id_seq'),
    user_id         BIGINT NOT NULL,
    run_id          BIGINT NOT NULL,
    stable_id       UUID NOT NULL,           -- survives renames, moves, & run promotions
    parent_id       BIGINT,
    path            LTREE NOT NULL,          -- dotted numeric IDs e.g. '12.88.340' (no hyphen/+/dot errors)
    slug            TEXT NOT NULL,
    name            TEXT NOT NULL,           -- optional normal leaf 'Miscellaneous' lives here, NOT in state
    description     TEXT NOT NULL CHECK (btrim(description) <> ''),
    scorable        BOOLEAN NOT NULL DEFAULT true,  -- LD-26: parents scorable by default; opt out with false
    depth           SMALLINT NOT NULL CHECK (depth >= 1),
    status          TEXT NOT NULL DEFAULT 'approved' CHECK (status IN ('proposed','approved','rejected')),
    origin          TEXT NOT NULL DEFAULT 'agent' CHECK (origin IN ('human','agent','classifier','import')),
    color           TEXT,
    sort            INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (run_id, user_id) REFERENCES organization_runs(id, user_id) ON DELETE CASCADE,
    UNIQUE (id, user_id, run_id),
    FOREIGN KEY (parent_id, user_id, run_id) REFERENCES categories(id, user_id, run_id) ON DELETE CASCADE,
    UNIQUE NULLS NOT DISTINCT (user_id, run_id, parent_id, slug),
    UNIQUE (user_id, run_id, stable_id)
);
CREATE INDEX idx_categories_path_gist ON categories USING GIST (path);

-- 3. Orthogonal Flat Facets & Values (1-level; required descriptions)
CREATE TABLE facets (
    id              BIGSERIAL PRIMARY KEY,
    user_id         BIGINT NOT NULL,
    run_id          BIGINT NOT NULL,
    stable_id       UUID NOT NULL,
    slug            TEXT NOT NULL,           -- e.g. 'project', 'format'
    name            TEXT NOT NULL,
    description     TEXT NOT NULL CHECK (btrim(description) <> ''),
    selection       TEXT NOT NULL DEFAULT 'multi' CHECK (selection IN ('single','multi')),
    status          TEXT NOT NULL DEFAULT 'approved' CHECK (status IN ('proposed','approved','rejected')),
    color           TEXT,
    sort            INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (run_id, user_id) REFERENCES organization_runs(id, user_id) ON DELETE CASCADE,
    UNIQUE (id, user_id, run_id),
    UNIQUE (user_id, run_id, slug),
    UNIQUE (user_id, run_id, stable_id)
);

CREATE TABLE facet_values (
    id              BIGSERIAL PRIMARY KEY,
    user_id         BIGINT NOT NULL,
    run_id          BIGINT NOT NULL,
    facet_id        BIGINT NOT NULL,
    stable_id       UUID NOT NULL,
    slug            TEXT NOT NULL,
    name            TEXT NOT NULL,
    description     TEXT NOT NULL CHECK (btrim(description) <> ''),
    scorable        BOOLEAN NOT NULL DEFAULT true,
    status          TEXT NOT NULL DEFAULT 'approved' CHECK (status IN ('proposed','approved','rejected')),
    origin          TEXT NOT NULL DEFAULT 'agent' CHECK (origin IN ('human','agent','classifier','import')),
    sort            INT NOT NULL DEFAULT 0,
    FOREIGN KEY (facet_id, user_id, run_id) REFERENCES facets(id, user_id, run_id) ON DELETE CASCADE,
    UNIQUE (id, facet_id, user_id, run_id),
    UNIQUE (facet_id, slug),
    UNIQUE (facet_id, stable_id)
);

-- 4. Durable Human Decisions (independent of disposable runs; checked on assign, promote, & Day-2 ingest)
CREATE TABLE human_decisions (
    id               BIGSERIAL PRIMARY KEY,
    user_id          BIGINT NOT NULL,
    item_id          BIGINT NOT NULL,
    target_kind      TEXT NOT NULL CHECK (target_kind IN ('category','facet_value','state')),
    target_stable_id UUID,
    facet_stable_id  UUID,
    decision         TEXT NOT NULL CHECK (decision IN ('pinned','rejected','rejected_subtree')),
    role             TEXT CHECK (role IN ('primary','secondary','other')),
    pinned_state     TEXT CHECK (pinned_state IN ('unplaced','skipped')),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (item_id, user_id) REFERENCES items(id, user_id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX uq_hd_target
    ON human_decisions (user_id, item_id, target_kind, target_stable_id)
    WHERE target_stable_id IS NOT NULL;
CREATE UNIQUE INDEX uq_hd_state
    ON human_decisions (user_id, item_id)
    WHERE target_kind = 'state';
CREATE UNIQUE INDEX uq_hd_primary
    ON human_decisions (user_id, item_id)
    WHERE target_kind = 'category' AND decision = 'pinned' AND role = 'primary';
CREATE INDEX idx_human_decisions_item ON human_decisions (user_id, item_id);

-- 5. Per-Item Evaluation Facts (derives placed/facet_only/unplaced/unscored; unplaced+unscored = virtual Uncategorized)
CREATE TABLE item_eval_state (
    item_id           BIGINT NOT NULL,
    user_id           BIGINT NOT NULL,
    run_id            BIGINT NOT NULL,
    evaluated_hash    TEXT,                  -- matches current classification_hash; mismatch/NULL => unscored
    skipped           BOOLEAN NOT NULL DEFAULT false,
    doubtful_json     JSONB NOT NULL DEFAULT '[]'::jsonb,
    near_misses_json  JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (item_id, run_id),
    FOREIGN KEY (item_id, user_id) REFERENCES items(id, user_id) ON DELETE CASCADE,
    FOREIGN KEY (run_id, user_id) REFERENCES organization_runs(id, user_id) ON DELETE CASCADE
);

-- 6. Item <-> Category Assignments (composite FKs + max_categories enforced in single write service)
CREATE TABLE item_categories (
    item_id           BIGINT NOT NULL,
    user_id           BIGINT NOT NULL,
    run_id            BIGINT NOT NULL,
    category_id       BIGINT NOT NULL,
    role              TEXT NOT NULL CHECK (role IN ('primary','secondary','other')),
    confidence        DOUBLE PRECISION,
    source            TEXT NOT NULL DEFAULT 'classifier' CHECK (source IN ('human','agent','classifier','import')),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (item_id, category_id, run_id),
    FOREIGN KEY (item_id, user_id) REFERENCES items(id, user_id) ON DELETE CASCADE,
    FOREIGN KEY (category_id, user_id, run_id) REFERENCES categories(id, user_id, run_id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX uq_kosha_ic_primary
    ON item_categories (item_id, run_id) WHERE role = 'primary';
CREATE UNIQUE INDEX uq_kosha_ic_secondary
    ON item_categories (item_id, run_id) WHERE role = 'secondary';
CREATE INDEX idx_kosha_ic_cat ON item_categories (run_id, category_id);

-- 7. Item <-> FacetValue Assignments (composite FKs + single-select guarded atomically by write service)
CREATE TABLE item_facets (
    item_id           BIGINT NOT NULL,
    user_id           BIGINT NOT NULL,
    run_id            BIGINT NOT NULL,
    facet_id          BIGINT NOT NULL,
    facet_value_id    BIGINT NOT NULL,
    confidence        DOUBLE PRECISION,
    source            TEXT NOT NULL DEFAULT 'classifier' CHECK (source IN ('human','agent','classifier','import')),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (item_id, facet_value_id, run_id),
    FOREIGN KEY (item_id, user_id) REFERENCES items(id, user_id) ON DELETE CASCADE,
    FOREIGN KEY (facet_value_id, facet_id, user_id, run_id) REFERENCES facet_values(id, facet_id, user_id, run_id) ON DELETE CASCADE
);
CREATE INDEX idx_kosha_if_val ON item_facets (run_id, facet_value_id);

-- 8. Continuous Clarifying Q&A Inbox (LD-27 / A2: kept in Phase 1B; remote user_intent_profiles sync deferred TBD)
CREATE TABLE intent_questions (
    id                BIGSERIAL PRIMARY KEY,
    user_id           BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    run_id            BIGINT REFERENCES organization_runs(id) ON DELETE SET NULL,
    question          TEXT NOT NULL,
    context_summary   TEXT NOT NULL DEFAULT '',
    options_json      JSONB NOT NULL DEFAULT '[]'::jsonb,
    sample_item_ids   BIGINT[] NOT NULL DEFAULT '{}',
    parked_set_name   TEXT,                  -- e.g. '@needs_you' handle while unrelated areas proceed
    status            TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','answered','skipped')),
    answer_text       TEXT,
    applied_rule      TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    answered_at       TIMESTAMPTZ
);
```

### Preserved & Extended Kosha Infrastructure (No Needless Rewrites)
- **`item_embeddings`**, **`result_sets` (`@set` handles)**, **`spend_ledger`**, and **`undo_batches`** ([models.py:338-507](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/models.py#L338-L507)): preserved in place. `undo_batches` handles small UI edits inside the active run; full run promotion/rollback uses `user_active_runs` O(1) pointer swaps.
- **Unified `TEXT_SQL` Composer Mandate:** [jev.py:56-68](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/jev.py#L56-L68) and [text_sql.py:14-23](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/search/text_sql.py#L14-L23) **must always join `item_media.extract_text`** (and `extract_summary` / `alt_text`) plus appended link/DOM metadata **before** the 2,000-character scoring cut (raising thin-item recall from 25.7% → 82.9%). Note: `GET /api/items` omits `extract_text`, so in-process scoring reads directly via `TEXT_SQL`.
- **`jev_questions` & `jev_answers`**: extend `jev_questions.question_hash` to include `(provider, model, layout, exact_question_or_choice_options)` and persist `selected` / `option_probabilities` in `jev_answers.answer` JSONB so cached `Noul`, `Choice`, and `Score` answers are shared cleanly without cross-layout contamination.
- **Promotion & Confirmation Binding (`POST /api/runs/{id}/promote`):** Extends [runs.py:92-117](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/runs.py#L92-L117) so the confirm token digest binds `(active_run_id, target_run_id, taxonomy_digest, assignment_digest, human_decisions_version)`. Inside one transaction under the per-user lock: re-apply any `human_decisions` created or updated since the run snapshot, verify `target_run_id` invariants (`max_categories`, `single`-select facets), mark `target_run_id.status = 'promoted'`, and flip `user_active_runs` (`previous_run_id = old_active_run_id`, `active_run_id = target_run_id`). Rollback flips the pointer back in O(1).
- **Run-Scoped Serialization & Day-2 Async Ingest:** Thread `run_id` (defaulting to `user_active_runs.active_run_id`) through [serialize.py:36-65](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/serialize.py#L36-L65), tree rollup counts, virtual **Uncategorized** bucket (`unplaced` + `unscored`), and search qualifiers (`category:`, `facet:`, `state:placed|facet_only|unplaced|unscored|skipped`). Hook Day-2 async auto-classification into [enrich.py](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/enrich.py) **after** `link_previews` and `translate` complete, targeting `user_active_runs.active_run_id` with saved calibrated cutoffs and `human_decisions`.
