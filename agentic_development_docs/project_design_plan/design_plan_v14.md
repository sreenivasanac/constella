# Constella v1, `smriti-memory`, & Greenfield Kosha — Canonical Agentic Design Plan (v14)

**Design Plan v14** is the final pre-build, implementation-ready specification (zero open decisions remaining). It supersedes [design_plan_v13.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/project_design_plan/design_plan_v13.md), [design_plan_v12.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/project_design_plan/design_plan_v12.md), and [intent_aware_constella_kosha_design_plan_v5.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/project_design_plan/intent_aware_constella_kosha_design_plan_v5.md).

- **Durable User Requirements (implementation-agnostic):** [01_vision_and_requirements.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/requirements/01_vision_and_requirements.md), [02_locked_decisions.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/requirements/02_locked_decisions.md), [03_empirical_findings_and_open_experiments.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/requirements/03_empirical_findings_and_open_experiments.md).
- **Normative Domain Model, SQLite & Postgres Schema (v5):** [constella_kosha_schema_v1.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/project_design_plan/constella_kosha_schema_v1.md).

None of **Constella**, **Kosha**, or **FileVyasa** have external users, so all three evolve cleanly from first principles with zero backward-compatibility constraints.

**Models & Credits:**
- **Thinking, architecture, design reviews & blind quality evaluation (`eval.md`):** **Gemini Neon** (`Medium` / `High`).
- **Exploration, implementation, testing & organizing execution:** **Claude Opus 5.6** (updated from Opus 5.5; ample usage quota in both Gemini Neon and Claude Opus 5.6).
- **Code review credits:** **100 free CodeRabbit credits** expiring **January 11, 2027** — explicitly authorized for Phase 1A, 1B, 2, 2.5, and 3 reviews.

**Guiding engineering principle:** Constella is an **agentic primitive toolbox — moderately simple yet robust** — exposing orthogonal, token-efficient, price-efficient, reversible primitives so an agentic LLM (Claude Code, T3 Code, Codex, Antigravity, or a host app's LLM layer) decides the organizing workflow dynamically, pairing **System-2 reasoning** with **System-1 parallel classification** (`noul`, `choice`, `score`). Zero hardcoded domain presets or single mandatory pipelines live inside Constella.

---

## Locked Decisions (**A1–A5** from `v13` + Prior **LD-01–LD-30**) & **V13-C1–C15** Traceability

### Final `v13` → `v14` Decisions (**A1–A5**)

| Key | Decision | Locked Choice |
|---|---|---|
| **A1 / LD-26** | **Parent-Node Placement (`V13-C1`)** | **Allow parent-node placement by default** (`Category.scorable = True`): broad items land on parents via deepest-node-wins on non-human candidates. Individual parents may still opt out explicitly via `scorable = False`. |
| **A2 / LD-27** | **Kosha Phase 1B Scope (`V13-C10`, `V13-C13`)** | **Defer `user_intent_profiles` remote sync only** (Claude Code / T3 Code accesses `~/.local/share/smriti-memory/profile.md` locally and returns file paths for editor UX). **Build `intent_questions` + `/organize` Q&A inbox** in Kosha Web UI in Phase 1B. |
| **A3 / LD-28** | **System-1 `gemini-decision-2` & `Choice` (`V13-C4`, `V13-C12`)** | Add native **`Choice`** (2–255 options + synthetic `"__none__"` Uncategorized abstention) and **`gemini-decision-2`** alongside **Fastino GLiDE** in Phase 1A, then run a **`<$0.50` 250-item Kosha head-to-head benchmark** before locking Phase 2's default. |
| **A4 / LD-29** | **`Miscellaneous` vs. `Uncategorized` (`V13-C11`, `V13-C12`)** | **`Miscellaneous`** is an optional **normal leaf folder** in `CategoryTree` (not a core state). **`Uncategorized`** is a **derived state** (`unplaced` = evaluated with zero categories; `unscored` = not yet evaluated), shown as a virtual sidebar bucket with live count & near-misses, and represented as synthetic `"__none__"` in `Choice` prompts. *(Why not a fake folder row? Avoids eager insert/delete boilerplate, protects `primary`/`max_categories` invariants, keeps embeddings/shortlist clean, and separates never-evaluated from evaluated-no-match.)* |
| **A5 / LD-30** | **Local `trace.html` Viewer Before Phase 2 (`v9-C6`)** | Build shared **`constella.trace`** (`trace.jsonl` + self-contained regenerated `trace.html` + optional `127.0.0.1` loopback server) in **Phase 1A**, ready for live/post-run inspection and **Gemini Neon** `eval.md` audits across **both** Phase 2 Kosha runs and Phase 3 standalone MCP runs. |

### `V13-C1`–`V13-C15` Comment Traceability & Plain-English Notes

| # | Comment | Resolution in `v14` |
|---|---|---|
| **V13-C1** | Can an item sit on a parent node? | Locked ON by default (`scorable = True`, deepest-node-wins); Phase 2's 250-item test checks if any top-level parents warrant opt-out. |
| **V13-C2** | Return optional cluster PNG to Claude as well? | **Yes.** `groups(..., viz=True)` (behind optional `constella[viz]`) returns a PNG path/image block for multimodal agents (**Claude Opus 5.6** / **Gemini Neon**) to test empirically in Phase 2. |
| **V13-C3** | Compare Leiden vs. `MiniBatchKMeans`; don't avoid Leiden over license. | **Restored.** Phase 1A runs a `$0` offline bake-off on 7,992 Kosha vectors comparing `MiniBatchKMeans` vs. `k-NN + Leiden` (`leidenalg` and BSD `scikit-network`). |
| **V13-C4** | Gemini introduced `gemini-decision-2`. | Updated `constella.providers` to `gemini-decision-2` (Decision Index 79, 120–170ms, `$0.10/1M` input / `$0` output, 262k multimodal, up to 1,000 Qs/req, native `noul` / `choice` / `score`). |
| **V13-C5** | Test which DOM HTML attributes matter most on real sites. | Phase 1A runs an empirical `$0` DOM attribute experiment across real Kosha, Workona, and 1Password URLs (`<title>`, `meta[name=description]`, `og:*`, `twitter:*`, JSON-LD, `<h1>`, first `<p>`) before locking extractor priority. |
| **V13-C6** | Find optimum LLM enrichment batch size empirically. | `batch_size` is configurable; Phase 2 runs an empirical sweep (`5 / 10 / 20 / 40` items/call) measuring JSON reliability, latency, cost, and accuracy. |
| **V13-C7** | Is "2,000-character scoring" the metadata limit? | **No — clarified:** 2,000 chars (~500 tokens, `measurements_2026-11-21_jev.md`) is the **total composed item text cap** sent to the scorer (`title + opening body + media extracts + appended metadata`). Enriched metadata is inserted *before* the cut so it is never truncated off. |
| **V13-C8** | Check 8 MCP tools against human-assistant elemental ops. | Added 3 missing primitives: `explore(get, full=True)` (read full item text/meta), native `Choice` in `score`, and `enrich(annotate)` (agent-written 1-line notes) + atomic folder/`entity_key` helpers + cohort-verification playbook. |
| **V13-C9** | How does grouping / clustering happen? | **Plain English:** (1) Embed each item's text into a numeric meaning vector. (2) Cluster vectors via `MiniBatchKMeans` (or Leiden if Phase 1A bake-off wins) into `k` groups. (3) Return LLM-ready summaries per group (size, tightness, distinctive terms, top authors/domains/folders, closest label, typical + edge 1-line cards). (4) Recursively split any group again. Exact grouping (`by=<meta_field>`) groups by channel/domain/folder; `near_dupes` flags identical keys or near-identical vectors. |
| **V13-C10** | Organizing runs locally from Claude Code / T3 Code; defer remote profile sync. | Removed `user_intent_profiles` remote sync from Phase 1B (`LD-27`). `smriti-memory` stays 100% local. |
| **V13-C11** | Check dropping `Label.kind`, `facet_group`, `can_be_primary`, `parents`, `AssignmentPolicy` vs. keeping facets/doubtful/near_misses/derived states. | **Plain English:** `Label.kind`, `facet_group`, and `can_be_primary` were `v5` workarounds from merging categories and facets into one class — **Option 2B** separated them, making those flags redundant. `parents` (multi-parent DAG) was cut per your `v5` C5 feedback (items can still be in 2 folders; folders have 1 parent). `AssignmentPolicy` presets were cut per your `v5` C10 feedback in favor of parameterized `assign(...)` + Playbooks. Keeping `facets`, `doubtful_criterion_keys`, `near_misses`, and derived states matches your requirements cleanly. |
| **V13-C12** | System-1 models check items in parallel or pick which folder / `Uncategorized`. | Added native `Choice` with synthetic `"__none__"` (`Uncategorized`) option alongside `Noul` across `jev.py`, `score`, `assign()`, and Playbooks. |
| **V13-C13** | Return Markdown file paths for editor UX. | `smriti-mcp` and Constella return local file paths (e.g., `~/.local/share/smriti-memory/profile.md`) alongside concise summaries; no Web UI Markdown profile editor in Phase 1B. |
| **V13-C14** | Old Kosha tags are unimportant; easy backup only. | Simple 1-command JSON/`pg_dump` backup of old `tags`/`item_tags` only — dropped restore verification and legacy tag migration ceremony. |
| **V13-C15** | Use 100 free CodeRabbit credits (expiring Jan 11, 2027). | Authorized across all Phase 1A, 1B, 2, 2.5, and 3 reviews. |

---

## 1. `smriti-memory`: Standalone Local Personal Memory (`~/SoftwareProjects/smriti-memory`)

- **Phase 1A MVP (Built Alongside `constella` v1):**
  - **Public code repo** (`~/SoftwareProjects/smriti-memory`); personal memory data stays strictly local at `~/.local/share/smriti-memory/` (`fcntl.flock` + atomic temp-file writes, locally git-tracked, Obsidian-compatible, never hosted).
  - **`profile.md` (`≤1,500` tokens):** Canonical sections (*Identity, Goals, Active AI Projects, High-Level Interests, Organizing Rules*) seeded from **Workona & Obsidian folder hierarchies**, [Organizing Information.md](/Users/sreenivasanac/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/SreePersonalNotes/Organize%20Information/Organizing%20Information.md), and [AI Project Ideas.md](/Users/sreenivasanac/Library/Mobile%20Documents/iCloud~md~obsidian/Documents/SreePersonalNotes/AI%20&%20Software%20Projects/AI%20Project%20Ideas.md). Content-hashed as `profile_hash` on runs.
  - **3 MCP tools (`smriti-mcp`):** `memory_read`, `memory_write` (returns active lines in target canonical section so changed facts require explicit `supersedes=[id]` or `keep_both=True` — **never unioning contradictions**, never overwriting human `## Notes`), and `memory_list`. **Returns local file paths** so the user can open/edit Markdown directly in a text editor or Obsidian (`V13-C13`).
  - **Privacy tiers:** `secret` (regexes + Luhn) blocked on write; `sensitive` excluded from cloud embedders/scorers/LLMs and lint-blocked from category definitions.
  - **Remote Kosha sync deferred (`LD-27`):** Claude Code / T3 Code reads `smriti-memory` locally during Phase 2 organizing runs.
- **Later Digital Brain Expansion (Dedicated Future Plan):** High-level non-obvious Google Calendar themes, Dex CRM entity sync, Contacts, Apple Photos (`osxphotos`), and local Apple Silicon `InsightFace` (reference photos outside git at `~/.local/share/smriti-memory-private/faces/`, `chmod 700`).

---

## 2. `constella` v1: Agentic Primitive Toolbox (`/Users/sreenivasanac/SoftwareProjects/constella`)

Normative dataclasses, signatures, invariants, and 6-table local SQLite schema live in [constella_kosha_schema_v1.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/project_design_plan/constella_kosha_schema_v1.md).

### Five Clean Modules
1. **`constella.core` (Pure Python, Zero DB, Zero Network, Zero Presets):**
   - **Option 2B Models:** `Item` (`entity_key`, `meta`, separate `embedding_hash` / `classification_hash`, `sensitive`), `CategoryTree` / `Category` (`stable_id`, required 1-line `description`, **`scorable: bool = True` default**), `Facet` / `FacetValue` (`selection: single|multi`, required 1-line `description`), `Taxonomy` (`to_criteria(scope, targets)`, **`to_choice_options(..., include_none=True)`**, immutable CRUD + Style-2 lint + lifecycle rules), `HumanDecision` (`pinned` / `rejected` / `rejected_subtree` / `state`), `Assignment` (`source: human|agent|classifier|import`, `evaluated_hash`, `near_misses`, derived disposition).
   - **Clustering & Discovery Math:** Deterministic recursive `MiniBatchKMeans` `group()` + `nearest_groups()` (Phase 1A runs `$0` offline **Leiden vs. `MiniBatchKMeans` bake-off** on 7,992 Kosha vectors without license avoidance, testing `leidenalg` & BSD `scikit-network`). Upgraded LLM-ready cluster cards: `size`, `cohesion`, `terms()` (c-TF-IDF/lift), top `meta` stats, closest existing label, compact `central` + `spread` 1-line samples. Optional `[viz]` PNG export returnable to multimodal agents (`V13-C2`). Also `grep()`, `semantic()` / `similar()`, `stats(by=...)`, and `near_dupes()`.
   - **Assignment & Diagnostics:** `shortlist()` (categories & facets independent), pure parameterized **`assign(...)`** ($0 re-runnable across `Noul`, `Choice` incl. `__none__`, `Score`, and direct `agent` proposals with deepest-node-wins on non-human candidates only), `tree_hints()`, and `diagnose()`.
2. **`constella.providers` (`jev.py`):**
   - Async/sync multi-provider client: **`gemini-decision-2`** (`https://generativelanguage.googleapis.com/v1beta/decisions`, Index 79, 120–170ms, `$0.10/1M` input / `$0` output, 262k multimodal, up to 1,000 Qs/req, paid tier zero training), **Fastino GLiDE**, **TypeSafe Jev**, **OpenAI Decisions**, and optional local MLX (`hs-decide-1-flash`).
   - Supports **`noul`**, **`choice` (2–255 options + synthetic `__none__` Uncategorized)**, and **`score` (2–255 levels)**.
   - Fixes verified [jev.py](/Users/sreenivasanac/SoftwareProjects/constella/constella/jev.py) bugs: typed **`Answer(value, selected, confidence, option_probabilities, level_probabilities)`**, layout-aware cache key, batched `DiskCache.get_many()`, `estimate_uncached()`, async/sync `ScoreCache` protocol, and no `asyncio.run()` crash inside async MCP servers.
3. **`constella.enrich` (Isolated Sibling Module, Never Imported by `core`):**
   - **3-Tier Lazy Waterfall:**
     - **Tier 0 ($0):** Existing text, media transcripts/OCR/alt-text, and link previews.
     - **Tier 1 (`enrich.fetch`, $0):** Extracted & hardened from [add_item.py:36-129](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/add_item.py#L36-L129) and [link_previews.py:24-95](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/link_previews.py#L24-L95) — async `httpx` with per-hop public-IP pinning (closing DNS-rebinding TOCTOU), concurrent across domains (1s polite per-domain gap), YouTube oEmbed, arXiv `/abs/`, GitHub REST (`GITHUB_TOKEN` strictly scoped to `api.github.com`, never sent on redirects). **Phase 1A runs empirical real-URL DOM attribute tests** (`<title>`, `meta[name=description]`, `og:*`, `twitter:*`, JSON-LD, `<h1>`, first `<p>`) on Kosha, Workona & 1Password samples before locking extractor priority (`V13-C5`).
     - **Tier 2 (`enrich.describe`, Selective LLM):** Targets residual thin/unclear `@sets` (`dry_run=True`, `max_usd` cap, configurable `batch_size` tuned via empirical `5/10/20/40` sweep per `V13-C6`), OpenAI-compatible or `$0` local Ollama, hash-cached. **Always appends** enriched lines **before** the 2,000-character total scoring cut — never replaces raw lead text ([summaries.py:9-14](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/summaries.py#L9-L14)).
4. **`constella.trace` (Built in Phase 1A, Shared by Kosha & Standalone MCP):**
   - Writes structured `runs/{run_id}/trace.jsonl` (step, tool, `reason`, input counts, spend; IDs + redacted metadata only, snippets joined locally).
   - Regenerates self-contained local **`runs/{run_id}/trace.html`** visual viewer (plus optional `constella trace` `127.0.0.1` loopback server avoiding `file://` CORS) — ready **before Phase 2** so you can inspect runs visually and feed clean summaries to **Gemini Neon** (`eval.md`).
5. **`constella.workspace` + `constella-mcp` (Built in Phase 3 for Standalone Sources):**
   - **6-Table SQLite WAL (`~/.local/share/constella/workspaces/{name}/constella.db`):** `workspace_meta`, `items`, `item_private_meta` (`local_only`), `human_decisions`, `runs`, `score_cache` (with `selected TEXT`) + `vectors.npy`.
   - **8 Generic Composable MCP Tools** (every mutating/paid call requires `reason: str` and logs to `constella.trace`; paid tools support `dry_run=True` uncached estimates + `max_usd` caps):
     1. `workspace` (`init | status | ingest | export | pin | reject | snapshot | restore | budget`)
     2. `explore` (`filter` on `meta.*` & `grep`, **`get(ids, full=True)`**, `semantic`/`similar`, `stats(by=...)`, `terms`, `set_op`, `sample`, `diagnose`, `sql` **read-only escape hatch**, saving `@sets`)
     3. `groups` (`MiniBatchKMeans`/Leiden recursive `@set` drill-down, `by=<meta_field>`, `by="near_dupes"`, atomic folder/`entity_key` helpers, **optional `viz=True` PNG return**)
     4. `taxonomy` (symmetric CRUD for `CategoryTree` & `Facet`/`FacetValue`, `set_scorable`, Style-2 lint, nearest-label size estimates)
     5. `embed` (incremental `voyage`/`openai`/`ollama`/precomputed `.npy`, optional `by_entity_key`)
     6. `enrich` (`select_thin`, Tier-1 `fetch`, Tier-2 `describe`, **`annotate`** for agent-written 1-line notes into `meta`)
     7. `score` (`taxonomy` scoring with `scope`/`targets`/`shortlist=N|all` supporting **`Noul`, `Choice` (`__none__` Uncategorized), and `Score`**, OR ad-hoc `ask` saved onto `@sets`)
     8. `assign` (pure `$0` parameterized `assign()` materialization OR direct `agent` bulk `label`/`unlabel` writes on `@sets` + metrics/diff preview)
   - **Read-Only SQL Escape Hatch (`explore(sql=...)`):** SQLite `mode=ro` + `PRAGMA query_only=ON`, isolated from `item_private_meta`, row/token capped, logging query patterns so recurring needs graduate into typed primitives and raw SQL is gradually phased out.
   - **Playbooks (`playbooks/*.md` & MCP Prompts):** `bookmarks.md`, `workona.md`, `youtube.md`, `onepassword.md`, `contacts_prm.md`, `obsidian.md`, `gmail.md` + tiny security-only 1Password helper (`op item list` secret-strip + tag-union write-back + rollback manifest).

---

## 3. Kosha Greenfield Agent-Native Upgrade (`/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library`)

Built in **Phase 1B** using **in-process** `constella.core`, `constella.providers`, `constella.enrich`, and local `constella.trace`:

- **Lightweight Legacy Backup Only (`V13-C14`):** Run one simple JSON/`pg_dump` export of old AI-generated `tags`/`item_tags` for peace of mind — zero restore verification or legacy tag migration ceremony.
- **Hardened Option 2B Postgres Schema ([constella_kosha_schema_v1.md](/Users/sreenivasanac/SoftwareProjects/constella/agentic_development_docs/project_design_plan/constella_kosha_schema_v1.md) §6):**
  - Clean greenfield Alembic migration: `organization_runs`, `user_active_runs` (immutable `run_id` + **O(1) rollback pointer**), `categories` (numeric-ID `LTREE`, `stable_id`, **`scorable = true` default**, non-empty `description`; optional `Miscellaneous` leaf lives here), `facets` + `facet_values`, `human_decisions`, `item_eval_state` (derived `placed`/`facet_only`/`unplaced`/`unscored`/`skipped`; virtual **Uncategorized** = `unplaced` + `unscored`), `item_categories` (`source IN ('human','agent','classifier','import')`), `item_facets`, and **`intent_questions`**.
  - **Omitted from Phase 1B (`LD-27`):** `user_intent_profiles` remote sync table (deferred TBD).
  - Composite `(..., user_id, run_id)` FKs enforce strict owner/run isolation; single transactional write service enforces `max_categories` (`2` default for Kosha) and `single`-select facet limits; promotion confirm token binds `(active_run_id, target_run_id, taxonomy_digest, assignment_digest, human_decisions_version)`.
  - **Mandatory `item_media.extract_text` Join:** Unified `TEXT_SQL` composer joins `item_media.extract_text` / `extract_summary` / `alt_text` + appended link/DOM metadata before the 2,000-char scoring cut.
- **Upgraded Kosha `query` Pipeline & Kosha MCP (`/mcp`):**
  - Qualifiers: `category:`, `=category:`, `facet:<slug>/<val>`, `state:placed|facet_only|unplaced|unscored|skipped`, `source:human|agent|classifier|import`.
  - Stages: `groups` (rich LLM cards + optional `viz=True` PNG), `explore(get, full=True)`, `enrich` (`fetch`, `describe`, `annotate`), `score_labels` (`scope`, `shortlist=N|all`, **`Noul` / `Choice` (`__none__`) / `Score`**, `$0` re-`assign`), and direct `agent` bulk `label`/`facet` writes with preview + confirm token.
  - Symmetric **`taxonomy`** MCP tool + **`intent`** MCP tool (`ask_user(question, options, sample_ids, parked_set)`, `answer`, `list_questions` — returning local `smriti-memory` file paths for profile edits).
- **Kosha Web UI:**
  - **Sidebar & Cards:** Hierarchical `CategoryTree` (`primary` + subtle `secondary` badge) + virtual **Uncategorized** bucket (`unplaced` + `unscored`, top-3 near-miss 1-click filing) + orthogonal `Facet` filter chips (OR within facet, AND across facets) + human-decision clear/un-reject controls.
  - **`/organize` Q&A Inbox (Phase 1B):** Interactive cards for open `intent_questions` (clickable single/multi/free-text options + sample bookmark cards + `@needs_you` badge). *(No remote Markdown profile editor in Phase 1B.)*
  - **`/proposed` Trial Preview:** Browse unpromoted `run_id`s via `run_id`-threaded [serialize.py](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/serialize.py#L36-L65), "What moved?" diff badges, `doubtful` (<0.90) review queue, subtree approve/reject, confirm-token **Promote**, and **O(1) Rollback**.
- **Driver Seam:** External Claude Code / T3 Code drives Kosha MCP on Day 1. DB-backed `runs` + `intent_questions` leave a clean seam for future Mode B (`ask.py` trial write loop) or Mode C (Harness / Mac bridge).

---

## 4. Agentic Playbooks, System-1 Patterns & Empirical Experiments

Composable recipes (documented in `playbooks/*.md`, never hardcoded inside Constella core):
1. **Direct Inspection & Labeling (~50–1,000 items, e.g., YouTube ~500):** Group by folder/channel/company or `MiniBatchKMeans`, read compact cards (or `full=True`), directly apply `agent` labels to clean clusters (`$0` classifier spend), score only leftovers.
2. **Author / Channel / Domain Cohort Verification:** List top cohorts (`stats by=author|channel|domain`), sample representative items, run a parallel System-1 `Noul` check (e.g., *"check if ≥80% of author X's posts belong to category Y"*), assign passing cohorts directly, inspect exceptions individually.
3. **System-1 `Choice` (`__none__` Uncategorized) + `Noul` Multi-Label / Facets:** Use **`gemini-decision-2` `Choice`** (2–255 options including synthetic `__none__`) for direct single-pass category selection (*"which folder does this belong to, or Uncategorized?"*), paired with parallel **`Noul`** checks for secondary categories, facets (`project`, `format`), and cohort sweeps.
4. **Shortlist-First & Retrieval-First Sweeps (5k–40k items):** Shortlist top-`N` (`12–16`) candidates per item in `by="item"` (~`$0.40–$0.96` on 8k Fastino; check `estimate_uncached` for `gemini-decision-2`) or label-by-label `hybrid`+`grep` for sparse facets/Gmail.
5. **Continuous `@needs_you` Q&A & Residual Drill-Down:** Park ambiguous clusters in `@needs_you`, post `intent_questions` (Kosha Web UI or T3 chat/Inbox), continue unrelated branches, re-group `unplaced` leftovers, and optionally inspect a `[viz]` cluster PNG.

### Scheduled Empirical Experiments
| Experiment | Phase | Cost | Goal |
|---|---|---|---|
| **Leiden vs. `MiniBatchKMeans`** (`V13-C3`) | Phase 1A | `$0` | Offline bake-off on 7,992 Kosha vectors (`leidenalg` & BSD `scikit-network` vs. `MiniBatchKMeans`) — check niche topic discovery. |
| **DOM HTML Attribute Extraction** (`V13-C5`) | Phase 1A | `$0` | Real-URL sample across Kosha, Workona & 1Password testing `<title>`, `meta[name=description]`, `og:*`, `twitter:*`, JSON-LD, `<h1>`, first `<p>`. |
| **System-1 Head-to-Head (`Choice` vs. `Noul`)** (`V13-C4`, `C12`, `LD-28`) | Start of Phase 2 | `<$0.50` | 250 real Kosha items: **`gemini-decision-2` `choice` (`__none__`)** vs. **`gemini-decision-2` `noul`** vs. **`Fastino GLiDE` `noul`** (precision, coverage, multi-label recall, latency, cost, plus checking if any top-level parent wants `scorable=False`). |
| **LLM Enrichment Batch Size** (`V13-C6`) | Start of Phase 2 | `<$0.05` | Sweep `batch_size = 5 / 10 / 20 / 40` on real thin items (JSON compliance, latency, cost, downstream accuracy). |
| **Optional Cluster PNG for Multimodal Agents** (`V13-C2`) | Phase 2 | Included | Compare Claude Opus 5.6 macro-taxonomy proposals with vs. without `[viz]` cluster PNG. |

**Security & Privacy Guardrails:** Delimit untrusted bookmark/HTML/email text; keep 1Password usernames and contact PII strictly in `item_private_meta` (never sent to cloud APIs or RO-SQL); read-and-union existing `op` tags with rollback manifest before writing; paid/zero-training API tiers required for private corpora; live Kosha budget ceiling `$5` avg / `$10` max.

---

## 5. Phased Execution Roadmap (Implementation Runs After Approval)

| Phase | Owner Model & Scope | Verification & Exit Criteria |
|---|---|---|
| **Phase 1A** | **Claude Opus 5.6** — Tag Constella `v0.2.0`; 1-command backup of old Kosha tags (no restore/migration ceremony). Build **`smriti-memory` MVP** (`~/SoftwareProjects/smriti-memory` public repo, `~/.local/share/smriti-memory/profile.md` seeded from Workona/Obsidian, 3 MCP tools returning local file paths). Build **`constella.core`** (Option 2B, `scorable=True` default, rich `groups` + optional `[viz]` PNG return, `near_dupes`, parameterized `assign()` for `Choice`/`Noul`/`Score`/`agent`), **`constella.providers`** (**`gemini-decision-2`** + `Choice` + Fastino/TypeSafe/OpenAI/MLX, typed `Answer`, layout-aware cache key, batched `DiskCache`, async fix), **`constella.enrich`** (IP-pinned SSRF, append-before-2000-cut, configurable batch size), and **`constella.trace`** (`trace.jsonl` + self-contained **`trace.html`**). Run `$0` **Leiden vs. `MiniBatchKMeans`** and **DOM attribute** experiments. | `uv run pytest`, experiment summary notes, **CodeRabbit review** (using expiring 100 credits before Jan 11, 2027). |
| **Phase 1B** | **Claude Opus 5.6** — Lean Kosha Option 2B greenfield in-process upgrade: Alembic migration (`organization_runs`, `user_active_runs` O(1) rollback, `categories` with `scorable=True` default & numeric `ltree`, `facets`, `facet_values`, `human_decisions`, `item_eval_state`, `intent_questions`; **no `user_intent_profiles` remote sync, no legacy tag migration**), mandatory `item_media.extract_text` join in `TEXT_SQL`, upgraded Kosha `query` + `taxonomy` + `intent` MCP tools, Web UI (`CategoryTree` + virtual **Uncategorized** bucket + `Facet` chips + `/organize` Q&A inbox + `/proposed` diff, confirm-token promote & O(1) rollback). | Backend `pytest`, `pnpm build`, real desktop/mobile browser check, **CodeRabbit review**. |
| **Phase 2** | **Claude Opus 5.6** (driver) + **Gemini Neon** (blind eval & `eval.md`) — Run **`<$0.50` 250-item System-1 benchmark** (`gemini-decision-2` `Choice`/`Noul` vs. `Fastino GLiDE` + parent-node check) & **LLM batch-size sweep**. Drive live ~8k Kosha bookmark pass via Kosha MCP + local `smriti-mcp` (continuous `@needs_you` Q&A in `/organize`, live **`trace.html`**, optional `[viz]` PNG test, cohort verification playbook, `$5` target / `$10` max ceiling), blind Gemini Neon holdout audit + `eval.md`, preview in `/proposed`, confirm-token **Promote**. | Exact spend, coverage, precision, `trace.html` + `eval.md` reviewed by user. |
| **Phase 2.5** | **Claude Opus 5.6** — Kosha Day-2 async auto-classification in [enrich.py](/Users/sreenivasanac/SoftwareProjects/kosha-knowledge-library/backend/kosha/enrich.py) targeting `active_run_id` (appending Tier-1/2 evidence before 2,000-char cut) + `/proposed` & 390px mobile polish. | Browser check + **CodeRabbit review**. |
| **Phase 3** | **Claude Opus 5.6** — Standalone **8-tool `constella-mcp`** + 6-table SQLite WAL (`item_private_meta`, RO-SQL escape hatch with pattern telemetry) + Markdown `playbooks/*.md` (`bookmarks.md`, `workona.md`, `youtube.md`, `onepassword.md`, `contacts_prm.md`, `obsidian.md`, `gmail.md`) + tiny 1Password security helper (`op` secret-strip, tag-union write-back, local cleanup selection UI). Real pilots: **~500 YouTube videos** (200/day API quota, Watch Later browser note), **1Password (~2.3k logins, C14 local dedup)**, **Dex PRM + Contacts + LinkedIn + X**, **Workona**. | Offline + pilot checks + **CodeRabbit review**. |
| **Phase 4 & Follow-Ons** | Publish `constella` v1 to PyPI; integrate `constella.core` in-process into **`file-vyasa`** (`max_categories=1`, local Ollama); optional Kosha Mode B (`ask.py` write mode), Mode C Harness / Mac bridge, & remote profile sync; separate plans for Account Cleanup Bot, Gmail Management, and `smriti-memory` Digital Brain expansion (Calendar/Contacts/Apple Photos/`InsightFace`). | PyPI check + downstream project milestones. |

## Phase 2 Algorithm Amendment (2026-12-24): System-1 `needs_new_category` → LLM Taxonomy Expansion Loop

After the Phase 2 Stage 1 real-taxonomy checkpoint, the Choice classification loop is extended with an explicit gap-discovery escape valve alongside `uncategorized`:

- **Two distinct abstentions in `to_choice_options(..., include_new_category=...)` (enabled by default in `score_items` for `kind="choice"`):**
  - `__none__` (wire name `uncategorized`): *"Unclear, low-substance, or off-topic item that does not belong in any category."*
  - `__new_category__` (wire name `needs_new_category`): *"Substantive item on a clear topic or goal that does not fit any other option well and may need a new category or subfolder."*
- **No forced weak fits:** Selecting either `__none__` or `__new_category__` suppresses classifier placements for that item. Items selecting `__new_category__` with no human/agent/classifier category are flagged `Assignment.needs_new_category = True` and surfaced by `diagnose()["needs_new_category"]` (and saved by Kosha's `score_labels` to `@needs_new_folder` or custom `new_as` on both dry-runs and `apply`).
- **System-1 → System-2 expansion loop:** Substantive misfits collected in `@needs_new_folder` are clustered with Leiden (`groups`) and reviewed by the organizing LLM alongside the owner's full memory (GitHub + Obsidian projects, workflows, and goals) to create missing folders/subfolders or split overly coarse categories, then re-scored. Low-substance or ambiguous items remain intentionally in Uncategorized rather than forced into ill-fitting categories.
- **Map rendering bound:** `constella.viz.draw_map(..., max_points=2000)` deterministically subsamples stratified points across groups so UMAP cluster maps stay well under reverse-proxy timeouts on ~8k+ item libraries while keeping full group sizes in labels.
