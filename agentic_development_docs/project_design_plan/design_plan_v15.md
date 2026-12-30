# Constella & Kosha — Design Plan v15 (First-Principles Redesign)

> **Status:** Approved & Finalized **v15.2** (`2026-12-29`; incorporates all 11 Plannotator v15 annotations + all 7 owner selections from the tri-model review triage in [v15_1_tri_model_review_triage.md](v15_1_tri_model_review_triage.md)).
> **Design Basis:** Written from **first principles** directly from [01_vision_and_requirements.md](../requirements/01_vision_and_requirements.md), [02_locked_decisions.md](../requirements/02_locked_decisions.md) (`LD-01`–`LD-45`), [03_empirical_findings_and_open_experiments.md](../requirements/03_empirical_findings_and_open_experiments.md), the owner's Phase 2 Redesign & Grilling Q&A, Round 1 Plannotator annotations, and tri-model review triage (`Opus 5.6 Medium`, `GPT-6.3 Astra`, `Gemini Neon High`). Intentionally avoids inheriting legacy `docs/MCP.md` 12-step flat-tag assumptions.
> **Scope Guard:** Docs-only design artifact. Local archive backup tags `archive/pre-v15-redesign-2026-12-26` exist at `7ca48d9` (`constella`) and `cd692d3` (`kosha-knowledge-library`). Run 3 remains unpromoted; Run 1 remains untouched.
> **Note on `kosha/docs/MCP.md`:** `kosha-knowledge-library/docs/MCP.md` is intentionally left untouched during design review; in Phase 2B.1 its stale Nov 2026 12-step recipe (**starting at line 141**, preserving `promote`/`rollback` at line `139`) will be stripped and replaced with a short pointer to `docs/PLAYBOOK.md`.

---

## 1. Executive Summary & Design Principles

Phase 2 Run 3 proved that the underlying infrastructure (Postgres 18 + `ltree`, Leiden clustering, System-1 decision APIs, `/proposed` preview) is fast and cheap (`$1.73` for ~8k items), yet produced an unsatisfactory organization: a rigid 2-level tree with 23 broad `>150`-item buckets, zero `smriti-memory` updates, dropped media/link signal on 66.9% of cluster cards, zero mid-run approval gates, and an unreadable 947-step raw trace.

**Design Plan v15** resets the architecture around five first-principles tenets:

1. **Human-Assistant Delegation:** The organizing agent behaves like a thoughtful human assistant — first understanding the owner's goals and peeking at the data, leaning toward asking whenever there is ambiguity, continuously updating personal memory, and keeping the owner in the front seat via live Web UI visualization and Pause/Stop/Start/Steer controls.
2. **Claude Code / Codex / T3 Code Composable Toolbox:** No rigid 12-step scripts inside core or MCP docs. `constella` and `kosha` expose orthogonal, chainable elemental primitives (cohorts, pipes, dynamic Leiden up to `k = 200`, Google-Maps spatial lasso, media-rich compact cards, taxonomy CRUD, System-1 verification). Strategy lives in a **host-owned standalone playbook** (`kosha/docs/PLAYBOOK.md`).
3. **Categories-First Scope (`LD-41`):** Kosha Phase 2 focuses cleanly on a dynamic 1–4 level category tree. Orthogonal facets are deferred to a separate later labeling round once usage proves their value.
4. **Empirical Before Locking (`LD-40`):** High-leverage routing choices (full-corpus or full-X deep-tree System-1 routing A/B/C/D on TypeSafe, plus per-mode cutoff calibration) are decided inside Run 4 **before production spend** — preserving full scale so there is no small-sample bias. Secondary measurements run passively during Run 4; re-embedding, multimodal map-image, and loop-style comparisons are deferred cleanly as post-Run 4 controlled experiments (`03_empirical_findings_and_open_experiments.md` §2).
5. **Moderately Simple Yet Robust:** Prefer the simplest mechanism that handles real failure modes cleanly (DB-backed run control state instead of a message broker; Postgres `score_cache` in Kosha / SQLite cache in standalone `constella` with idempotent resume; zero backward-compatibility shims; lean Phase 2B.1 MVP before Run 4).

---

## 2. End-to-End Architecture & Control Plane

```mermaid
flowchart TD
    Owner["Owner (Front-Seat Control & Review)"]
    ADE["ADE Agent (Gemini Neon Medium / T3 Code / Claude Code)"]
    Playbook["Host Playbook (kosha/docs/PLAYBOOK.md)"]
    Smriti["Local smriti-memory (~/.local/share/smriti-memory/)"]
    KoshaMCP["Kosha MCP & HTTP API Server"]
    Constella["Constella In-Process Core (groups, viz, map_region, scoring, assign, trace)"]
    PG["Postgres 18 (items, embeddings, ltree categories, run_control, sets)"]
    WebUI["Kosha Live Web UI (/runs live view, /organize Q&A, /proposed)"]
    Sys1["System-1 APIs (gemini-decision-2, TypeSafe Jev, Fastino GLiDE, Local MLX)"]

    Owner -->|"Answers Q&A, Pause/Stop/Steer, Gate Approvals, Promote"| WebUI
    WebUI <-->|"HTTP / Polling"| KoshaMCP
    Playbook -->|"Guides dynamic loop & gates"| ADE
    ADE <-->|"Two-way Read/Write (auto rules + approval diffs)"| Smriti
    ADE <-->|"Composable MCP Tools"| KoshaMCP
    KoshaMCP --> Constella
    KoshaMCP <--> PG
    Constella <-->|"Cached parallel noul / choice / score"| Sys1
```

### Clean Ownership Boundaries
- **`constella` (domain-agnostic library):** Pure grouping (`Leiden`, `k <= 200`), full-corpus UMAP visualization (`max_points = 15_000`) + coordinate-gridded PNG + interactive HTML explorer + `map_region` geometry, compact card rendering, taxonomy tree & linting, System-1 client/cache/prompt-preview/scoring/reconciliation, and two-tier executive narrative trace generation. Zero Kosha-specific assumptions.
- **`kosha-knowledge-library` (host app):** Postgres 18 storage, bookmark/media/link retrieval, MCP/HTTP pipeline executor, DB-backed live run control plane, Web UI (`/runs`, `/organize`, `/proposed`), Day-2 auto-ingest, and its own **`docs/PLAYBOOK.md`**.
- **`smriti-memory` (standalone personal brain):** Strictly local Markdown files on the owner's Mac, read and updated directly by the local ADE agent (never hosted, never committed to public repos).

---

## 3. Full Composable Primitive Toolbox

Every primitive operates on or produces a **saved set (`@name`)** so the ADE agent can chain operations in any order the data warrants.

### 3.1 Survey, Cohort & Pipe Primitives
- **Corpus & source survey:** `stats`, `count by author|domain|folder|source|type|year|state`, `terms N` (distinctive log-odds / TF-IDF stems vs. rest of library).
- **Source-aware discovery (`LD-42`):** Support arbitrary source slices (`where source:linkedin`, `where source:x`, `where state:uncategorized`, etc.) so the ADE agent can inspect and run discovery/Leiden passes separately for LinkedIn (~833) and X (~7,159) — feeding into **one shared category tree** (`LD-02`) so cross-source topics never fragment.
- **Reuse existing `where (...)` parenthesized boolean parser (`LD-37`):** `kosha/search/query.py` already parses nested parentheses, `OR`, implicit `AND`, `NOT`/`-`, and `@set` references — **do not build a second expression parser**. Use pipeline stages `| union @a`, `| intersect @a`, `| except @a` after ranked stages (`semantic`, `grep`).
  - **Fix silent trap & doc bug:** Make bare `union`, `intersect`, or `except` inside `where` raise a clear `QueryError` with a hint (today they silently parse as literal search terms joined with `AND`). Always use **`category:`** for Kosha taxonomy folders and **`folder:`** for X source folders / playlists.
  - *Working examples:*
    - `where (category:"AI" OR category:"Coding") | semantic "reinforcement learning project" top 300 | as @rl_sem | count`
    - `where source:x state:uncategorized ("grpo" OR "ppo" OR "rlhf") | union @rl_sem | except @reviewed | as @rl_cand | count`
    - `@rl_cand | jev "<question>" >= <cutoff>`
  - *(Note: `-@reviewed` / `| except @reviewed` always runs **after** the final union so semantic search never reintroduces excluded items.)*

### 3.2 Dynamic Leiden Clustering (`k` up to 200) & Response Budgeting (`LD-35`)
- Raise `GROUPS_MAX_K` from `40` to **`200`** in Kosha (`constella.core.groups`), AND test/bump `LEIDEN_RES_HIGH = 60.0` / `LEIDEN_SEARCH_STEPS = 14` so `_leiden_near` reliably reaches `k = 200` on ~8k vectors without stopping short.
- No hardcoded single pass: the ADE agent chooses `k` dynamically (e.g., Macro `~35` for L1/L2 skeleton, Fine `~120` for L3/L4 splits & tight 15–60 item niches, or recursive `@g14 | groups 8 as g14.` drill-down inside any dense cluster).
- **Respect `RESPONSE_MAX_TOKENS = 1500` cleanly (`DR-13`):** When `groups` produces `>20` clusters, never silently drop the smallest (often tightest niche) clusters. Return **one compact index table covering ALL `k` groups** (`id | size | cohesion | top-5 terms | closest_cat`, ~15 tok/row ≈ 1,800 tok for 120 groups), then inspect media-rich cards selectively via **`group_cards @prefix 1..10`** (8–10 cards/page under a dedicated ~5k-token cap).
- **Namespace saved sets by run/arm:** Scope generated `@prefix<N>` sets and `@needs_new_folder` to `run_id` (clearing stale `@f91`–`@f120` on regrouping to `k=90`, isolating benchmark arms, and exempting open `@needs_you` sets from 7-day expiry).

### 3.3 Full-Corpus Map (Async Job) & Lean Phase 2B.1 Spatial MVP (`LD-35`, `LD-36`)
- **Off-request / async full-corpus UMAP (Cloudflare 120s safety):** Local Apple Silicon Mac timings were `13.16s` UMAP / `28.09s` total, whereas Hetzner took **~6 minutes** for `all | groups 30 viz` (`knowledge.md`, 2026-12-24) — well past Cloudflare's **120s** proxy limit and Postgres's `15s` statement timeout. Run full-corpus map generation as an **async background job** (or optional Mac-side compute uploading coordinates), returning a `map_id`, computed **once per embedding version** and reused across overlays and regions (zero downsampling up to `15,000` items; deterministic sampling above `15,000`).
- **Coordinate-gridded static PNG:** Visible `(x, y)` ticks and light reference gridlines; keep static PNG labels capped at the **top ~30–40 clusters by size** so the image stays legible at `k = 120–200`.
- **Interactive HTML Explorer (durable authenticated artifact):** Stored outside temp directories with defined lifetime (not deleted after returning base64 PNG); pan, zoom, hover truncated card across **all 120–200 clusters**, search highlight, and **mouse lasso tool** exporting exact `map_region` polygon/item sets.
- **Lean Phase 2B.1 MVP spatial suite (exact math decoupled from 2D distortion):**
  - `map_region <map_id> box|circle|polygon ... | as @region` (persists `(map_id, item_id, x, y)` + vector revision + projection params in `map_coords`; `@region` chains cleanly with `groups`, `terms`, `grep`, `show`, `jev`).
  - `map_overlay <map_id> @setA [@setB ...]` — superimpose `state:uncategorized` or `@needs_new_folder` brightly over muted L1/L2-colored categorized points (separates *misses inside existing islands* from *isolated unmapped islands*).
  - **Exact 1024-d cosine `neighbors` & `outliers` (decoupled from `map_id`):** `@uncat | neighbors k=5` summarizes candidate folders from true 1024-d nearest categorized items (`$0.00`, zero 2D UMAP distortion, strictly hypotheses for System-1); `where category:X | outliers top 20` returns items furthest from the folder's 1024-d centroid.
- **Deferred to Phase 2B.2:** `ring` region, local UMAP re-projection `map_zoom` (`@patch | groups k viz` already covers it), 2D `map_summary` / `map_centroids` / 2D `map_outliers`.

### 3.4 Media-Rich Compact Cards (Fixing `DR-11` End-to-End)
- **Both Kosha and Constella must change:** Updating Kosha's `_card_items()` alone is insufficient because `constella/core/discover.py:110` currently takes the first 150 chars of `scoring_text()`, hiding media and link markers whenever the body exceeds 150 chars. Render **independently truncated fields**:
  - `[author | domain | type] head150 ◇media100 →link70` (~60–75 tokens mean)
  - Verify with unit tests covering a media-only item, a long body with decisive link title, and the smallest final cluster at `k = 200`.
- **Note on embeddings:** This card fix changes only what the ADE agent reads; it does **not** mutate stored item embeddings (`kosha/search/embeddings.py:33` already caps media input at 2,000 chars). Long raw vs. summarized transcripts for embeddings are tested separately in **Experiment #7** (`03_empirical_findings_and_open_experiments.md`, post-Run 4 Tier 3).

### 3.5 Taxonomy CRUD, `needs_new_folder` Loop & Honest Trial-Isolation Guarantees
- **Unrestricted organic depth (`LD-32`):** Full CRUD (`create`, `rename`, `describe`, `move`, `merge`, `delete`, `set_scorable`) supporting L1–L4+ with zero artificial depth cap and zero `>10%` uncategorized floor (`DR-14`). Add advisory **semantic-overlap lint** (`>=0.85` pairwise cosine similarity on category description embeddings) before Gate 2 to catch X-vs-LinkedIn duplicate folders early.
- **Batched `needs_new_folder` accumulation (`executor.py:690-695`):** Fix `_save_gap_set()` to keep items outside the current batch (`if i not in answered`) instead of wiping earlier batches' hits during 1,000-item Cloudflare-safe pages.
- **`needs_new_folder` discovery loop (`LD-37`):**
  1. System-1 offers `needs_new_category` alongside `uncategorized` and existing categories, accumulating flagged misfits in run-scoped `@needs_new_folder`.
  2. Inside the **reversible Run 4 trial (before Gate 4)**, the ADE agent clusters `@needs_new_folder`, inspects media-rich cards + tree/folder counts, creates provisional gap folders (batching edits — remember under Full-tree `choice`, adding 1 folder invalidates the whole cache, so verify new folders on candidate sets with `noul` only unless re-running `choice` intentionally), and runs per-item System-1 verification.
  3. **Gate 4** presents the created gap folders **with their verified subset counts**, audit, and `/proposed` link for owner approval.
- **Honest trial-isolation wording:**
  - *Trial-local assignments:* Undoable per `batch_id`; Run 1 stays untouched until explicit web-session **Promote** (1-click rollback).
  - *Taxonomy edits:* Individual MCP taxonomy operations commit directly without a general undo stack; take a lightweight **pre-merge trial taxonomy snapshot** before destructive restructuring.
  - *Global item enrichment & cross-run owner rulings:* `enrich fetch` updates shared item records globally; explicit owner rulings remain visibly distinct from autonomous trial edits.

---

## 4. Live Kosha Web UI Design (`/runs` Live View + `/organize`)

Everything the owner needs to watch, steer, answer, and approve lives inside **one web app (Kosha)** (`LD-38`).

```mermaid
stateDiagram-v2
    [*] --> running : Start Trial Run
    running --> awaiting_gate : Reaches Gate 1 / 2 / 3 / 4
    awaiting_gate --> running : Owner Approves (with optional steer note)
    running --> pause_requested : Owner clicks Pause
    pause_requested --> paused : Agent finishes current atomic step/batch
    paused --> running : Owner clicks Resume (with optional steer note)
    running --> stop_requested : Owner clicks Stop
    paused --> stop_requested : Owner clicks Stop
    awaiting_gate --> stop_requested : Owner clicks Stop
    stop_requested --> stopped : Agent saves cached state & exits cleanly
    running --> review : Agent closes run after Gate 4
    review --> promoted : Owner clicks Promote in /proposed
    promoted --> review : Owner clicks Rollback
```

### 4.1 Simple, Robust Run Control, Server Gate Locks & Durable Feedback Protocol
- **Single source of truth (no duplicate `steer_note`):** Add `control_state` (`running | pause_requested | pausing | paused | stop_requested | stopped | awaiting_gate`), `active_gate` (`gate_1 | gate_2 | gate_3a | gate_3b | gate_4 | null`), `gated` (boolean), `last_agent_seen_at` (timestamp for "agent idle" badge), `approved_digests` (JSONB binding gate approvals to taxonomy/prompt/assignment hashes), and `phase_summary` (JSONB) on `organization_runs`, **plus one append-only `owner_feedback` table** storing `id`, `run_id`, `revision`, `body`, `targets` (`["ade_steer", "smriti_memory", "playbook"]`), optional `context_ref` (`item_id | folder_id | gate_id`), `status` (`queued | acknowledged`), and per-destination `receipts` JSONB.
- **Call-entry control checks & single-writer discipline:** `jev.py` dispatches planned calls inside one `asyncio.gather(Semaphore(8))` — there is no mid-call chunk loop. Check `control_state` **at MCP tool entry and under the tree lock before applying writes**, paired with 500–1,000-item pipeline batches (also required for Cloudflare 120s safety). Enforce a single active classification writer per run; show `Pausing` while an in-flight batch finishes and caches.
- **Durable feedback acks (never lose notes on dropped responses):** Return all `queued` `owner_feedback` rows in MCP tool responses **without mutating status**; mark them acknowledged/applied **only** when the agent explicitly sends back IDs via `runs {action: "ack_feedback", ids: [...], receipts: {...}}`.
- **Stateless MCP wakeup contract (no 90s long-poll loops):** On `CONTROL: PAUSED` or `awaiting_gate`, the ADE agent posts a brief summary + Kosha `/runs/:id` Tailscale URL in T3 Code and **ends its turn cleanly** (zero polling). Owner reviews/approves/resumes in Kosha Web UI and replies in T3 Code to resume.
- **Server-enforced gates on `gated=true` runs:** Reuse digest helpers from `runs.py:316-342`. Refuse bulk `apply` until Gate 3a/3b is approved for the current tree + prompt hash; accept **Gate approvals and Promote** on `gated=true` runs **only from authenticated web sessions** (never agent bearer tokens). Material tree/prompt edits automatically invalidate the bound approval.
- **Live UI updates:** `/runs/:id` polls `GET /api/runs/:id/live` every 2–3 seconds while active (proxy-friendly behind Cloudflare, zero WebSocket fragility).

### 4.2 Two-Tier Executive Narrative Trace & Lean Phase 2B.1 Cockpit MVP (`DR-09`)
Both the live `/runs/:id` view and the self-contained exported `trace.html` share the same two-tier structure (preserving existing `trace_store.py` snippet separation, redaction, and sandboxing):
1. **Tier 1 — Executive Narrative (Phase 2B.1 MVP before Run 4):**
   - **Control bar:** Run status badge (`Pausing` / `Paused` / `Awaiting Gate` / `Agent Idle`), active gate banner, **Pause / Resume / Stop** buttons, and live spend/coverage/progress strip.
   - **Persistent "Your Thinking & Steer" composer rail:** Dictation-friendly multi-line free-text box with toggleable destination chips (**`This run (ADE steer)`**, **`smriti-memory`**, **`PLAYBOOK.md` proposal**) and per-destination receipt trail (`Queued → Applied / Diff Proposed`).
   - **Inline "Comment on this" triggers (Phase 2B.1 MVP):** On **items and folders** (pre-filling `context_ref`). *Deferred to Phase 2B.2: inline comment triggers on clusters/prompts/patches & dedicated phone bottom-sheet polish.*
   - **Phase timeline:** Visual cards across all unified Run 4 phases (Survey & Memory → Leiden & Async Map → Draft Tree → `$0` Preflight & Opus Checkpoint → Full/Full-X TypeSafe A/B/C/D → Apply from Cache → Gap/Overlay Recovery → Neon High Audit → Gate 4 + Async Opus Retrospective) with elapsed time, spend, coverage, and acknowledged owner notes.
   - **Tree diff & counts:** Collapsible L1–L4 tree showing created/split/merged folders and counts (highlighting `>150` buckets and tight niche leaves).
   - **Literal System-1 prompt & dry-run panel:** Exact verbatim rendered wire prompts (artifact-backed) + table of ~20 worked item examples with probabilities.
   - **Cluster map & overlay viewer:** Embedded coordinate-gridded full-corpus PNG (with toggle for **uncategorized-over-categorized overlay**) + authenticated link to the interactive HTML lasso explorer.
2. **Tier 2 — Raw Tool-Call Log (Collapsed by Default):**
   - Searchable/filterable view of raw `trace.jsonl` steps for debugging and targeted Opus 5.6 inspection.

### 4.3 Mid-Run Q&A (`/organize`), Unified Gates & Directional Continuation (`LD-39`)
- `/organize` displays one question at a time with clickable single/multi-select, sample items, **optional dictation-friendly free-text thinking box, and destination chips (`This run`, `smriti-memory`, `PLAYBOOK.md`)**.
- **Parallel `@needs_you` continuation:** Park ambiguous items in a run-scoped `@needs_you_<slug>` set (exempt from 7-day expiry) and continue organizing unambiguous branches in parallel.
- **Unified Run 4 Hard-Stop Gates (server-enforced on `gated=true`, web-session approval only):**
  - **Gate 1:** Initial Goal/Intent Q&A + X/LinkedIn data peek + `smriti-memory` diff preview.
  - **Gate 2:** Draft L1–L4 category tree (frozen for benchmark) + rationale + sample media-rich cards + advisory `>=0.85` overlap lint + full-corpus map.
  - **Required Pre-Spend Opus 5.6 Checkpoint (between Gate 2 & Gate 3a):** Read-only review of the frozen tree, `$0` cost preflight, rendered prompts, and benchmark setup before committing dollars.
  - **Gate 3a:** Exact literal rendered prompts for Arms A/B/C/D (TypeSafe) + ~20-item dry run + `$0` preflight spend table + benchmark cap approval.
  - **Gate 3b:** Full-corpus / Full-X A/B/C/D results + sibling-confusion / shortlist-recall / unplaced-recall diagnostics + Gemini Neon High ~200 blind disagreement audit → owner approves winning arm (applied from `score_cache` at `$0.00`).
  - **Gate 4:** Provisional gap folders created & verified inside trial + uncategorized-overlay findings + Gemini Neon High ~200 blind audit of placed/unplaced items + `/proposed` preview before **Promote** *(full Opus 5.6 Meta-Retrospective runs **in parallel** alongside `/proposed`, never blocking Promote)*.
- **Directional stop judgment:** Stop criteria are guidance, not rigid termination rules — the ADE agent may trigger continuation passes (extra `@needs_new_folder` sweep, branch refinement, overlay recovery) based on judgment or owner direction, within budget and never self-promoting.

---

## 5. Two-Way `smriti-memory` Protocol (`LD-34`, Authenticated Kosha Carve-Out)

`smriti-memory` (`~/.local/share/smriti-memory/`) is an active two-way knowledge store, accessed via **`memory_write`** (never raw file edits — preserves locking, secret checks, `history.md`, and git commits; remove references to non-existent "entity files"):

1. **Before organizing (Gate 1):** Read `profile.md`, peek at top X + LinkedIn clusters/cohorts, and ask clarifying questions to confirm current priorities and resolve stale goals.
2. **Authenticated Kosha Web UI carve-out (owner selection, 2026-12-29):** The owner explicitly allows `smriti-memory`-targeted dictation notes and diff previews inside the **authenticated single-user Kosha Web UI** (private Hetzner VPS). Canonical `smriti-memory` Markdown files remain **strictly local on the Mac** (never hosted publicly, never committed to public repos), and static/shared trace exports keep redaction & sandboxing intact.
3. **Destination-chip discipline:** `This run` alone **never** writes to `smriti-memory`. Only explicit Q&A answers or `owner_feedback` rows with the `smriti-memory` chip checked trigger memory writes.
4. **Two-tier write rules (respecting `profile.md`'s 1,500-token budget):**
   - **Tier A — Auto-Append Immediately (Low Risk):** Unambiguous, durable, non-conflicting organizing rules written via `memory_write(..., keep_both=true)` as run-tagged bullets (`- [YYYY-MM-DD, run #N] ...`) under one dedicated **`## Organizing Rules`** heading (one-off filing notes stay in the run's `applied_rule` instead of bloating `profile.md`).
   - **Tier B — Approval-Gated Diff (Risky / Structural):** Any addition, overwrite, or deletion affecting **Identity, Goals, Active Projects**, any conflicting edit (`needs_decision` from `memory_write`), or any **temporal supersede** into `history.md` (with date + reason, never unioning contradictions) requires owner approval via diff preview (idempotent by feedback ID + revision).
5. **Hard Invariant:** Human-written `## Notes` sections are **never** modified or overwritten by any tool or agent.

---

## 6. System-1 Strategy, Prompt Transparency & Unified Routing Benchmark (`LD-40`)

### 6.1 Single Authoritative Wire Renderer & Artifact-Backed Prompt Transparency (`DR-07`)
- Share **one provider-level wire renderer** across `preview_prompts()`, cost estimation, cache identity, and live dispatch so Gate 3a previews match the exact bytes sent on the wire (validating `wire_names()` 128-char tail truncation and deterministic option ordering).
- Because a 225-option rendered prompt is ~12k tokens (exceeding Kosha's 1,500-token MCP reply cap), persist the full rendered prompt manifest as a **run artifact** for the Web UI and return its **hash, byte/token size, and excerpt** to the agent.

### 6.2 Three-Way Fallback Semantics & `choice` Softmax Fixes (`DR-10`, `LD-29`)
- **`Uncategorized` (`unscored` vs. `unplaced`):** Low-substance and genuinely uncertain items land here honestly.
- **`needs_new_folder` (`needs_new_category` System-1 option):** First-class option feeding run-scoped `@needs_new_folder` (accumulating across 1,000-item batches via fixed `_save_gap_set()`).
- **`Miscellaneous` (optional leaf folder):** Not created by default.
- **Fix `choice` secondary-category impossibility (`executor.py:764`):** Decouple `secondary_accept` by mode — stop forcing `max(accept, 0.85)` onto `choice` (a softmax summing to `1.0` mathematically prevented any second option from reaching `0.85`, yielding **0** secondary placements in all 4 historical `choice` configs). Separate primary acceptance, secondary acceptance, `needs_new_category`, and absent-probability handling.
- **Ancestor branch-mass rollup (`assign.py:215-221`):** Evaluate subtree probability mass before `suppress_ancestors` so probability split across parent + child (e.g., `0.35 / 0.30 / 0.30`) doesn't drop a 95%-certain item to `unplaced`.

### 6.3 Cache-Key Safety, Postgres `score_cache` & Tree-Edit Batching (`DR-12`)
- **Per-provider / per-mode / per-size cutoffs:** Replace single uniform `0.80` with an explicit calibrated cutoff registry across providers and modes (`noul` vs. `choice`).
- **Kosha cache is Postgres `score_cache`** (`PostgresScoreCache` in `kosha/jev.py`; SQLite is only `constella`'s standalone local cache). Keys hash `(provider, model, endpoint, layout, exact rendered prompt + ordered option IDs, item_text_hash)`.
- **Never inject live mutable counts** into System-1 prompts. Also note that under **Full-tree `choice`**, adding, renaming, or re-describing **even 1 folder invalidates the entire corpus cache** (`~$3.40–$4.10` on TypeSafe at 225 folders). Freeze the tree during the full pass, batch folder additions, report **"cost of adding 5 folders"**, and verify new gap folders with `noul` on candidate sets only.

### 6.4 Unified Full-Corpus / Full-X Deep-Tree A/B/C/D Routing Benchmark on TypeSafe (`LD-40`)
Executed **inside Run 4 between Gate 3a and Gate 3b** on the **Gate-2-frozen L1–L4 tree** (preserving stable category IDs so the winning arm's `score_cache` rows apply directly to production at **`$0.00`**), running **ALL bookmarks (~7,992)** — or **ALL X (~7,159)** plus a quick LinkedIn validation check — on **TypeSafe (`$0.042/1M`)**:
- **Mandatory `$0.00` cost preflight** after Gate 2 (generating actual rendered requests, checking option limits, verifying uncached cost against Kosha's raised budget caps, surfacing any overrun before spending — note unmodeled multi-sentence "scope overviews" and the frozen-count ablation are **dropped** from the initial pass; keep **`path + 1-line description with examples`** only).
- **Four arms compared on frozen identical eligible IDs & tree:**
  - **(A) Full-tree `choice`:** All `<=253` scorable folders (full path + 1-line description with examples + `uncategorized` + `needs_new_category`), with ancestor branch-mass rollup.
  - **(B) 2-step Coarse→Fine:** Allow **non-scorable containers as routing targets**; use **multi-label `noul` at Step 1** over L1/L2 branches so cross-branch secondaries survive, then expand matching branches' L3/L4 children at Step 2 (`choice` or `noul`).
  - **(C) Wider Flat Shortlist (`N = 16–20`):** Single-pass embedding shortlist widened from 8 to 16–20 with optional **`max_per_root` branch diversification** (e.g., `max_per_root = 8` of `18`) so deep `AI/*` leaves don't crowd out secondary roots like `Career/*`, passing each candidate's full path + 1-line description.
  - **(D) Hybrid (`Full-tree choice` top ~5 → `noul` verification):** Cheap independent `noul` (`+$0.35` on TypeSafe) verifies primary + secondary candidates cleanly without softmax dilution.
- **Evaluation (`LD-25` reaffirmed):** Clean-context **Gemini Neon High blind judge (`~200` disagreement sample)** + full-scale placement/abstention rates, A/B/C/D disagreement matrix, **free tree diagnostics** (sibling-confusion pairs, shortlist recall at 8/16/20 vs. Arm A, unplaced recall), cost of adding 5 folders, latency, and exact USD cost. Gate 3b locks the winner and applies its cached answers at `$0.00`.

### 6.5 Hybrid Opus 5.6 Whole-Run Meta-Retrospective (`LD-45`)
Distinct from Gemini Neon High's clean-context blind item audit (`LD-25`), **Claude Opus 5.6** reviews the run in two clean, non-circular steps:
1. **Required Pre-Spend Checkpoint (after Gate 2 + `$0` preflight, before Gate 3a spend):** Read-only check of the frozen tree, advisory `>=0.85` overlap lint, literal wire-prompt manifest, and benchmark cost envelope — the only review that prevents wasted spend before it happens.
2. **Async Post-Run Meta-Retrospective (runs alongside `/proposed`, never blocking Promote):** Reads a compact **`retrospective_bundle.md` (~8–15k tokens)** emitted by `constella/trace/` (Gate 1–4 summaries, owner feedback, tree diffs, benchmark/spend table, blind audit aggregates, overlay stats, anomalous steps — keeping raw 150k+ `trace.jsonl` on disk for targeted `grep`) and writes a prioritized improvement backlog (Design Plan, algorithm, `constella`, `kosha`, DB/data structure, process, proposed `PLAYBOOK.md` diffs) to a **local gitignored file (`data/traces/run_<id>_retrospective.md`)** — proposals only, never auto-applied.

---

## 7. First-Principles Keep vs. Refactor vs. Redo-from-Scratch Matrix

Every existing Phase 1A/1B module was inspected directly and evaluated strictly on its merits (protected by archive tags `archive/pre-v15-redesign-2026-12-26` at `7ca48d9` / `cd692d3`).

| Component / Module | Verdict | Rationale & Concrete Action |
|---|---|---|
| **`constella/core/groups.py`** (Leiden + 15-NN cosine graph) | **Keep (Test `k=200`)** | Clean, deterministic, fast (`2.74s` graph + `5.4–6.8s` Leiden locally on 7,988 items). Test and bump `LEIDEN_RES_HIGH = 60.0` / `LEIDEN_SEARCH_STEPS = 14` so `_leiden_near` reaches `k = 200` reliably. |
| **`constella/core/taxonomy.py`, `models.py`, `lint.py`, `text.py`** | **Keep (Minor Add)** | Clean single-parent tree, stable IDs, required descriptions, unlimited depth (`L1–L4+`). Add advisory `>=0.85` category-description cosine-overlap lint check before Gate 2. |
| **`constella/core/discover.py`** | **Refactor** | Currently takes the first 150 chars of `scoring_text()` (`line 110`), hiding media/links when body exceeds 150 chars. Render independently truncated body/media/link fields and support compact all-group index table + paged cards (8–10/page, ~5k cap). |
| **`constella/providers/jev.py` & `cache.py`** | **Keep (Minor Refactor)** | Solid multi-provider async client (`typesafe`, `gemini`, `fastino`, `openai`, `local`). Add single authoritative wire renderer shared with preview/estimator/cache/dispatch, validate `wire_names()` 128-char tail truncation, enforce deterministic option ordering, and add calibrated per-provider/mode/size cutoff registry. |
| **`constella/providers/scoring.py`** | **Refactor** | Add `preview_prompts()` using the shared wire renderer; support Arm A Full-tree `choice`, Arm B 2-step Coarse→Fine (non-scorable containers + `noul` Step 1), Arm C diversified shortlist, and Arm D hybrid (`choice` top 5 → `noul`). |
| **`constella/core/assign.py`** | **Refactor** | Remove hardcoded `SHORTLIST = 8` (`DR-06`) and single uniform `0.80` (`DR-12`); decouple `secondary_accept` for `choice`, fix absent-probability handling, add ancestor branch-mass rollup before `suppress_ancestors`, and add optional `max_per_root` to `shortlist_criteria`. |
| **`constella/viz.py`** | **Redo from Scratch (Lean 2B.1 MVP)** | Default `max_points=15_000`, coordinate-gridded PNG (top ~30–40 labels capped for legibility), durable interactive HTML zoom/search/mouse-lasso explorer (all 120–200 labels on hover), `map_region` (`box`/`circle`/`polygon`), `map_overlay`, and decoupled exact 1024-d `neighbors` & `outliers`. Defer `ring`, local UMAP re-projection, and 2D centroids/density to Phase 2B.2. |
| **`constella/trace/` (`writer.py`, `html.py`, `template.html`)** | **Redo from Scratch** | Two-tier Executive Narrative renderer + collapsed raw `trace.jsonl`, preserving existing `trace_store.py` snippet separation, redaction & sandboxing; also emit compact **`retrospective_bundle.md` (~8–15k tokens)** for Opus 5.6. |
| **`kosha/models.py`, `config.py`, `taxonomy_service.py`, `runs.py`, `/proposed` UI** | **Keep (Minor Extension)** | Proven Option 2B schema, Postgres `score_cache`, fast `/proposed` compare (`3.1s`), atomic Promote/Rollback. Raise/parameterize `$0.50/$2.00/$5.00` caps in `config.py`; align `DEFAULT_DECIDER` explicitly (`typesafe` for Run 4); add `control_state`, `active_gate`, `gated`, `last_agent_seen_at`, `approved_digests`, `phase_summary`, append-only `owner_feedback`, and `map_coords`. |
| **`kosha/pipeline/executor.py` & `search/query.py`** | **Refactor** | Raise `GROUPS_MAX_K` `40 → 200` and update Kosha's own `SHORTLIST_LABELS = 8` / `DEFAULT_SECONDARY_ACCEPT_CUTOFF` (`executor.py:764`); fix `_save_gap_set()` (`line 690`) to accumulate across batches; namespace saved sets by run/arm (no expiry on open `@needs_you`); reuse existing `where (...)` parser and error on bare `union`/`intersect`/`except` inside `where`; wire async `viz` job, `map_region`/`map_overlay`, decoupled 1024-d `neighbors`/`outliers`, `group_cards`, artifact-backed `preview_prompts`, call-entry `control_state` check, and server-enforced `gated=true` locks. |
| **Kosha Live Web UI (`/runs/:id` + `/organize`)** | **Build Lean Phase 2B.1 MVP** | Side-by-side Executive Narrative cockpit: control bar (`Pausing`/`Paused`/`Agent Idle`, Pause/Resume/Stop), Gate 1–4 cards with free-text + destination chips (incl. authenticated `smriti-memory` dictation/diff carve-out), persistent Steer composer rail with receipts, embedded map + overlay PNG preview, and **inline comments on items + folders**. Defer comments on clusters/prompts/patches & phone bottom-sheet polish to Phase 2B.2. |
| **`kosha-knowledge-library/docs/MCP.md`** | **Strip From Line 141 (Phase 2B.1)** | Keep tool reference and **`promote`/`rollback` at line `139`**; strip stale Nov 2026 12-step recipe starting at **line `141`**, replacing with a pointer to `docs/PLAYBOOK.md` and updating stale `SHORTLIST=8` / `GROUPS_MAX_K=40` notes. |
| **`kosha-knowledge-library/docs/PLAYBOOK.md`** | **Finalized v15.2** | Host-owned AI-native playbook including §10 1-page Operational Guardrails (CI-tested examples). |
| **`smriti-memory`** | **Keep (`memory_write` Only)** | Use `memory_write` tool (`keep_both=true` only for durable Tier-A rules under `## Organizing Rules`, 1,500-tok budget; drop "entity files" refs). Canonical Markdown stays strictly local on Mac. |

### 7.1 Target MCP Tool & Stage Contract Table (Phase 2A/2B.1)

| Tool / Stage | Contract | Notes |
|---|---|---|
| `runs {action: "open_gate", run, gate, summary}` | Transitions `control_state → awaiting_gate`, persists snapshot digest | Server-enforced on `gated=true`; owner approves via authenticated web session only |
| `runs {action: "milestone", run, phase, summary}` | Appends structured Executive Narrative milestone + updates `last_agent_seen_at` | Powers live `/runs/:id` timeline and `retrospective_bundle.md` |
| `runs {action: "ack_feedback", run, ids, receipts}` | Marks queued `owner_feedback` IDs acknowledged with per-destination receipt | Prevents dropped notes on failed tool replies |
| `query` `group_cards @prefix <start>..<end>` | Returns 8–10 media-rich cards per page (~5k cap) | Companion to compact index table returned by `groups <k>` when `k > 20` |
| `query` `score_labels ... preview` | Writes full rendered wire prompt manifest to run artifact | Returns hash, token count, and excerpt; `$0.00` preflight before Gate 3a |
| `query` `viz` (async job) → `map_id` | Background full-corpus UMAP cached per embedding version | Avoids Cloudflare 120s timeout (~6 min on Hetzner) |
| `query` `map_region <map_id> box\|circle\|polygon ...` | Saves matching item IDs as `@region` | Chainable with `groups`, `terms`, `grep`, `show`, `jev` |
| `query` `map_overlay <map_id> @set [...]` | Re-renders cached PNG/HTML highlighting `@set` over categorized map | `$0.00`, zero UMAP recompute |
| `query` `@set \| neighbors k=<n>` / `where category:X \| outliers top <n>` | Exact 1024-d cosine neighbor/outlier stages | Decoupled from `map_id`, avoids 2D UMAP distortion |

---

## 8. Clean Phased Implementation & Unified Run 4 Plan

Executes in a **fresh T3 Code thread on Gemini Neon Medium** (`LD-43`):

1. **Phase 2A — `constella` Core Fixes & Lean Redo:**
   - Fix `discover.py` independent field truncation + compact group index / paging.
   - Test/bump `groups.py` (`k = 200`); add advisory `>=0.85` description-overlap lint.
   - Refactor `jev.py` (single authoritative wire renderer, 128-char validation, deterministic order, cutoff registry), `scoring.py` (Arms A/B/C/D + artifact-backed `preview_prompts()`), and `assign.py` (`choice` secondary decoupling, branch-mass rollup, `max_per_root`).
   - Redo `viz.py` (lean 2B.1 MVP: `max_points=15_000`, gridded PNG capped ~30–40 labels, durable interactive HTML lasso, `box`/`circle`/`polygon`, `map_overlay`) + `trace/` (two-tier Executive Narrative + `retrospective_bundle.md`, keeping redaction/sandboxing).
   - Unit + integration tests (`uv run pytest`) + CodeRabbit review.
2. **Phase 2B.1 — `kosha` Executor, Server Locks, Async Map & Lean Cockpit MVP:**
   - Update `config.py` (raise/parameterize `$0.50/$2.00/$5.00` caps; set Run 4 `typesafe` default), DB migration (`organization_runs` control/digest cols, `owner_feedback`, `map_coords`, run-scoped `result_sets`).
   - Refactor `executor.py` (`GROUPS_MAX_K=200`, `SHORTLIST_LABELS` & `secondary_accept` fix, `_save_gap_set` accumulation, `where` error on bare `union`/`intersect`/`except`, async `viz` job, MCP contract table stages, call-entry control check, server-enforced `gated=true` approvals & promote, single classification writer).
   - Build lean `/runs/:id` cockpit MVP + upgraded `/organize` (dictation-friendly free-text + destination chips, inline comments on items + folders, authenticated `smriti-memory` dictation/diff carve-out).
   - Strip `kosha/docs/MCP.md` starting at line **`141`** (preserve line `139`); CI parser smoke test for every `PLAYBOOK.md` example.
   - Backend tests + desktop/phone browser pass + CodeRabbit review.
3. **Phase 2C — Unified Run 4 Trial (Owner in Front Seat, `LD-39`, `LD-40`, `LD-45`):**
   - Start **Run 4** (`gated=true`, `targets categories`, `typesafe`, Run 3 archived/unpromoted, Run 1 untouched):
     `Gate 1 (Goal/Intent + data peek + smriti diff) → Discovery (Macro/Fine/LinkedIn/X/Lasso) → Gate 2 (frozen L1–L4 tree + overlap lint + async map) → $0 Cost Preflight & Required Opus 5.6 Checkpoint → Gate 3a (literal wire prompts + ~20 dry run + cap) → Full-Corpus / Full-X TypeSafe A/B/C/D Benchmark (+ LinkedIn check if Full-X) → Gate 3b (Neon High ~200 blind disagreement audit + tree diagnostics → approve winner) → Apply winning arm from score_cache at $0 → Provisional gap folders (noul on candidates) & overlay recovery → Neon High ~200 blind audit → Gate 4 + /proposed (Opus 5.6 full retrospective runs in parallel to local gitignored data/traces/run_<id>_retrospective.md) → Owner Promote`.
   - **Never auto-promote.** Passive telemetry (source yield, overlay recovery, sibling confusion, 3rd-category demand) is recorded during Run 4; Tier 3 controlled experiments (transcript embeddings, multimodal map-image utility, dynamic loop vs. 5-gate wizard, Workona/1Password DOM extraction) stay cleanly deferred post-Run 4.
