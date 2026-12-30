# Constella & Kosha v15.1 — Tri-Model Pre-Implementation Review Triage

> **Date:** `2026-12-29`
> **Purpose:** Consolidates three independent, read-only, first-principles reviews of Design Plan v15.1, `kosha/docs/PLAYBOOK.md`, and the updated requirements (`01`–`03`) — before Phase 2A implementation and before Run 4 labeling. Every finding is evaluated strictly on merits, code reality, and first principles.
> **Scope Guard:** Read-only triage artifact. Zero edits made to the 5 v15.1 docs, codebase, `docs/MCP.md`, or local `smriti-memory`. API spend: `$0.00`.

---

## 1. Executive Summary of All 3 Independent Reviews

| Reviewer | Model / Settings | Findings | Offline Checks Performed | Key Highlights |
|---|---|---:|---|---|
| **Claude Opus 5.6 Medium** | `claudeAgent` / `claude-opus-5-6` (`effort: medium`) | 19 (5 Critical) | Ran Constella's cost estimator, `assign()`, and Kosha's query parser offline | Surfaced ~6-min Hetzner UMAP vs. Cloudflare 120s timeout (`knowledge.md`), circular Phase 2C/2D/Gate 2/3/4 dependencies, `choice` `0.85` secondary impossibility + sibling split drops, `$5` cost envelope overrun at 225 folders, MCP pause/gate wakeup & server enforcement gap, and `smriti-memory` `memory_write` bypass. |
| **GPT-6.3 Astra** | `codex` / `gpt-6.3-astra` (`reasoningEffort: high`) | 19 (4 Critical) | Isolated Python probes on `jev.py` estimator, `assign()`, `_save_gap_set()`, `parser.py`, `discover.py` | Surfaced exact offline cost table (`$3.39–$4.97` TypeSafe vs. `$7.93–$11.23` Gemini at 225 folders), privacy boundary conflict between remote Hetzner cockpit and local `smriti-memory` (`LD-20`–`LD-23`), evaluation bias without independent random + disagreement blind audit, `discover.py` 150-char prefix hiding media/links even after fixing `_card_items()`, non-scorable container blindness in Arm B, and trial-isolation/undo gaps. |
| **Gemini Neon High** | `antigravity` / `gemini-4-neon` (`thought_level: high`) | 11 (2 Critical) | Verified `config.py`, `executor.py`, `query.py`, `groups.py`, `viz.py`, `assign.py`, `jev.py` | Verified hardcoded `$0.50/$2.00/$5.00` Kosha budget caps, `executor.py:748` `secondary_accept=0.85`, `executor.py:706` `_save_gap_set` batch-wipe bug, `query.py` already supporting nested boolean `where (...)` + `folder:` vs. `category:` trap, `groups.py` `MAX_GROUPS=40` / `LEIDEN_SEARCH_STEPS=14` at `k=200`, Arm C branch crowding (`max_per_root`), `viz.py` `NAMED_GROUPS=40` PNG label legibility, and compact `retrospective_bundle.md`. |

**Consensus verdict across all 3 models:** Keep the v15.1 product direction (categories-first, single unified tree with LinkedIn check, media-rich cards, Leiden `k <= 200`, honest `Uncategorized` + `needs_new_folder`, Postgres-backed control with polling, host-owned `PLAYBOOK.md`, reversible trials). **Do not start Run 4 yet** — resolve the concrete sequencing, cost, `choice`-math, batching, privacy, and control-plane bugs first.

---

## 2. Direct Orchestrator Code Verification

Before accepting findings, the orchestrator directly inspected the referenced lines:
- **`kosha/config.py:70-81, 108-119`:** Confirmed `DEFAULT_ACCEPT_CUTOFF = 0.80`, `DEFAULT_SECONDARY_ACCEPT_CUTOFF = 0.85`, `DEFAULT_DECIDER = "fastino"`, `STATEMENT_TIMEOUT_MS = 15_000`, and hardcoded default user caps `jev_run_budget_usd = 0.50`, `jev_run_max_budget_usd = 2.0`, `jev_monthly_budget_usd = 5.0`.
- **`kosha/pipeline/executor.py:690-785`:** Confirmed `_save_gap_set()` keeps only `i in in_scope and i not in answered` (wiping earlier batches' `@needs_new_folder` hits during 1,000-item batched runs) and confirmed line `764` passes `secondary_accept=max(accept, DEFAULT_SECONDARY_ACCEPT_CUTOFF)` (`0.85`) even when `kind == "choice"`.
- **`kosha/docs/MCP.md:135-185`:** Confirmed line `139` documents `promote` and `rollback` (still valid); the stale Nov 2026 12-step recipe starts at line **`141`** (`## Playbook for a labeling agent`). Also confirmed lines `155-160` carry Cloudflare 120s batching & distinct `nf_gap<n>` workarounds that v15.1 `PLAYBOOK.md` had dropped.

---

## 3. Bundle A (`A1`–`A6`) — Code-Verified Bug Fixes & Factual Corrections (Recommended to Adopt)

These 6 cohesive groups fix real bugs, circular dependencies, timeouts, or doc/code contradictions **without changing your core product vision**:

### `A1` — Unified Run 4 Chronology & Cache Reuse
*(Opus F1, Astra F5)*
- Eliminate the circular dependency between Phase 2C, Phase 2D, Gate 2, Gate 3, and Gate 4 by running **one single Run 4 trial**:
  `Start Run 4 → Gate 1 → Discovery (Macro/Fine/LinkedIn/X/Lasso) → Gate 2 (tree frozen) → $0 Cost Preflight & Gate 3a (approve prompts/arms/cap) → Routing Benchmark → Gate 3b (approve winner) → Apply winning arm from cache at $0 → Provisional reversible gap recovery & overlay check → Blind item audit → Gate 4 → Owner Promote (→ post-Gate 4 retrospective addendum if async)`.
- Preserves stable category IDs across benchmark and production so `score_cache` rows are reused at `$0.00` instead of re-billing every `choice` answer.

### `A2` — Fix `choice` Softmax Math, Deep-Tree Routing & Tree Diagnostics
*(Opus F4, F7, F18; Astra F6, F10; Neon F2, F7, F8)*
- **Decouple `secondary_accept` by mode:** Stop passing `max(accept, 0.85)` into `choice` (`executor.py:764`). In a softmax summing to `1.0`, no second option can ever reach `0.85` once the first hits `0.50` (all 4 historical `choice` configs got **0** secondary placements). Fix absent-probability handling and separate primary, secondary, and `needs_new_category` acceptance cleanly.
- **Ancestor branch-mass rollup:** In `assign.py`, evaluate branch probability mass before `suppress_ancestors` so probability split across parent + child (`0.35` / `0.30` / `0.30`) doesn't drop a 95%-certain item to `unplaced`.
- **Add Arm D hybrid:** Full-tree `choice` selects top ~5 candidates → cheap independent `noul` accepts primary + secondary (`~$0.35` extra on TypeSafe).
- **Fix Arm B (Coarse→Fine) & Arm C (Shortlist 16–20):** Allow non-scorable containers as routing targets and use multi-label `noul` at Step 1 in Arm B so cross-branch secondaries survive; add optional `max_per_root` branch diversification to Arm C's shortlist so deep `AI/*` leaves don't crowd out secondary roots like `Career/*`.
- **Batch folder edits under `choice`:** Remember that `jev.py::cache_key` hashes *every* option ID/text, so adding/renaming **1** folder invalidates the whole corpus under Full-tree `choice` (`~$3.40–$4.10` at 225 folders on TypeSafe). Report "cost of adding 5 folders" as a benchmark metric, freeze the tree during full pass, and verify new gap folders with `noul` on candidate sets only.
- **Free tree diagnostics at Gate 3b:** Report sibling-confusion pairs, shortlist recall at `8`/`16`/`20` vs. Arm A's winner, unplaced recall (Run 3 missed 15/20 audited unplaced items), and advisory `>=0.85` category-description cosine-overlap warnings before Gate 2.

### `A3` — Fix Batch, Media-Card, Response-Cap, Wire-Renderer & Doc Bugs
*(Opus F9, F10, F11, F19; Astra F8, F11, F14, F17; Neon F3, F11)*
- **Fix `_save_gap_set()` (`executor.py:690-695`):** Keep items outside the current batch (`if i not in answered`) instead of wiping prior batches' `@needs_new_folder` hits when paging by 1,000 items.
- **Namespace saved sets:** Prefix/scope sets by run & arm so regrouping (`groups 120` → `groups 90`) doesn't leave stale `@f91`–`@f120`, benchmark arms don't contaminate `@needs_new_folder`, and open `@needs_you` sets don't expire after 7 days.
- **Fix media-card rendering end-to-end:** Independently truncate body, media, and link fields in `constella/core/discover.py` (currently `discover.py` takes the first 150 chars of `scoring_text()`, hiding media/links even after fixing Kosha's `_card_items()`).
- **Respect the 1,500-token response cap:** Return a compact index table covering **all** 120–200 groups first, then paginate full media-rich cards (8–10/page under a dedicated ~5k-token cap). Store full `preview_prompts` outputs as a run artifact and return hash + size + excerpt to the agent.
- **Single authoritative wire renderer:** Share one provider-level renderer across preview, cost estimator, cache key, and dispatch; validate long paths against `wire_names()` 128-char tail truncation and enforce deterministic option ordering.
- **1-page Operational Guardrails in `PLAYBOOK.md`:** Restore run startup/budget/close commands, `targets categories`, Cloudflare 120s 1,000-item batching, confirm-token / timeout retry rules, free `where is:thin has:link | enrich fetch`, exact MCP tool/stage contract table (fixing missing `reason` on `taxonomy`, `@uncat`, `is:thin | count`), and parser smoke tests for every example in CI.
- **Fix factual doc/code mismatches:** Strip `MCP.md` starting at line **`141`** (preserve `promote`/`rollback` at line `139`); Kosha uses Postgres `score_cache` (not SQLite); raise/parameterize Kosha's `$0.50/$2.00/$5.00` caps; test/bump `groups.py` (`LEIDEN_RES_HIGH=60`, `LEIDEN_SEARCH_STEPS=14`) at `k=200`; keep static PNG labels capped at top ~30–40 clusters while HTML shows all 120–200; update Kosha's own `SHORTLIST_LABELS = 8` (not just Constella); align `DEFAULT_DECIDER` (`fastino` vs. `typesafe`); fix Experiment `#5 → #7` cross-reference.

### `A4` — Fix Live Control Plane, Server Gate Locks, Durable Feedback Acks & `smriti-memory` Tooling
*(Opus F3, F15, F16; Astra F3, F7, F9, F13; Neon F5, F9)*
- **Explicit stateless MCP wakeup contract:** On `PAUSED` or `awaiting_gate`, the ADE agent posts a concise status + Kosha `/runs/:id` Tailscale URL in T3 Code and **ends its turn cleanly** (zero polling). Owner acts in Kosha Web UI and replies in T3 Code to resume.
- **Call-entry control checks (no mid-`gather` cancellation):** `jev.py` dispatches planned calls in one `asyncio.gather(Semaphore(8))`, so check `control_state` at MCP call entry + under tree lock before applying results, paired with 500–1,000-item pipeline batches. Enforce single active classification writer per run and show `Pausing` until in-flight batch caches & finishes.
- **Server-enforced gates (`gated=true` runs):** Bind Gate 2/3/4 approvals to taxonomy/prompt/assignment digests (reusing `runs.py:316-342`), reject bulk `apply` until Gate 3 is approved for the current tree+prompt hash, and restrict gate approval & promotion to authenticated web sessions (never agent bearer tokens).
- **One durable `owner_feedback` table (drop duplicate `steer_note`):** Include stable ID, revision, `last_agent_seen_at`, and per-destination receipts; delivery stays retryable until the agent explicitly acks by ID (never auto-acking before tool execution succeeds). **`This run` alone never modifies `smriti-memory`.**
- **Use `smriti-memory`'s `memory_write` tool:** Never raw-edit `profile.md` (bypasses locking, secret checks, history, and git commits). Tier A auto-appends only durable, non-conflicting rules (`keep_both=true`) under `## Organizing Rules` (tagged `[YYYY-MM-DD, run #N]`, respecting the 1,500-token profile budget; keep one-off filing notes in the run). Remove references to non-existent "entity files".
- **Honest trial-isolation wording:** Distinguish trial-local assignments, taxonomy snapshots (current taxonomy writes commit individually without undo), global item enrichment, and explicit cross-run owner rulings.

### `A5` — Reuse Existing `where (...)` Boolean Parser & Fix `category:` vs. `folder:` Bug
*(Opus F8; Astra F12; Neon F4)*
- **Cut the redundant second boolean expression parser:** `kosha/search/query.py:394-472` already parses nested parentheses, `OR`, `AND`, `NOT`, `-`, and `@set` references.
- **Fix silent parser trap:** Bare `union`, `intersect`, or `except` inside `where` currently parse as **literal search words joined with AND** (returning wrong empty sets with no error). Make bare `union`/`intersect`/`except` inside `where` raise a clear error with a hint.
- **Fix `folder:` vs. `category:` bug in docs & `PLAYBOOK.md`:** `folder:` matches **X source folders / playlists**, while `category:` matches **Kosha taxonomy folders**. Rewrite examples to working syntax (`where (category:"AI" OR category:"Coding") | semantic "reinforcement learning project" top 300 | as @rl_sem | count`) and move `-@reviewed` **after** the final union in Recipe D so semantic search can't reintroduce excluded items.

### `A6` — Async / Off-Request Full-Corpus UMAP (`viz`) for Cloudflare 120s Safety
*(Opus F2; Astra F16; Neon F6)*
- The recorded `13.16s` UMAP / `28.09s` total in `03_empirical_findings_and_open_experiments.md` §1.4 were **Apple Silicon Mac** timings after SSH export. Project notes record `all | groups 30 viz` on ~8,000 items taking **~6 minutes** on the Hetzner server — far past Cloudflare's **120s** proxy timeout and Postgres's `15s` statement timeout.
- Make full-corpus map generation an **async background job** (or Mac-side compute uploading coordinates), cached once per embedding version and reused for overlays/regions, storing explorer HTML as a durable authenticated artifact (not a temp directory deleted after returning base64 PNG).

---

## 4. Six Product & Locked-Decision Choices (`D1`–`D6`) — Sent to Plannotator Inbox

These touch **cost, evaluation rigor, privacy, scope, or previously locked decisions (`LD-20`–`LD-25`, `LD-36`, `LD-38`–`LD-40`, `LD-45`)**, so they are put to you as clickable cards in Plannotator Inbox.

### Offline Cost Table Driving Card 2 (`LD-40` Routing Benchmark)
Independent offline runs of Constella's `jev.py` cost estimator (`GPT-6.3 Astra` / `Opus 5.6` — synthetic inputs: 900–1,200 char items, ~40-char paths, 120–150 char 1-line descriptions, both abstentions included, `choice` unless noted; excludes extra branch expansions, retries, calibration, and judging):

| Configuration (all 7,992 items unless noted) | TypeSafe (`$0.042/M`) | Fastino (`$0.04/M`) | Gemini (`$0.10/M`) | OpenAI (`$0.10/M` + cache write) |
|---|---:|---:|---:|---:|
| Arm A alone — 100 folders | ~$1.92 | ~$1.76 | ~$4.42 | — |
| Arm A alone — 225 folders | **$3.39–$4.10** | $3.16–$3.84 | **$7.93–$9.62** | $9.98 |
| Arm A alone — 225 folders, 350-char context | **$7.88** | $7.43 | **$18.61** | — |
| Arm A+B+C — 100 folders (`choice`) | $3.20 | $2.78 | $7.04 | $9.06 |
| Arm A+B+C — 225 folders (`choice`) | **$4.97** | $4.46 | **$11.23** | $14.31 |
| Full-X (7,159) A+B+C — 225 folders (`choice`) | **$4.45** | $3.99 | **$10.06** | $12.82 |
| Arm C — 20 options (`choice`) | $0.52 | $0.43 | $1.10 | — |
| Arm C — 20 folders (`noul`) | $0.92 | $1.09 | $2.53 | — |
| Arm D hybrid `noul` verification step (top 5) | +$0.35 | — | — | — |

*Adding a second Full-tree Arm A pass for frozen-count vs. count-free doubles Arm A (`$8.55` TypeSafe / `$19.61` Gemini at 225 folders). Full-tree `choice` has no server-side prefix caching (`by="item"` repeats every option on every item).*

**Summary of the 6 Owner Decision Cards:**
- **Card 2 (`D1`, `LD-40`):** Full-corpus/full-X for all arms (A+B+C+D) vs. A+C+D only vs. **2-stage funnel** (1,500 stratified screen → full-corpus/full-X finalists; recommended). *(Also drops unmodeled multi-sentence "scope overviews" and defers frozen-count ablation.)*
- **Card 3 (`D2`, `LD-25`, `LD-40`):** Blind audit judge & sample design — keep Neon High (~200 disagreements) vs. light Opus 5.6 (~200 mixed) vs. **pre-registered Opus 5.6 blind audit** (~350 random + ~150 disagreements, split calibration/eval, optional 30-item owner eyeball; recommended).
- **Card 4 (`D3`, `LD-20`–`LD-23` vs. `LD-38`):** Remote Hetzner Kosha Web UI vs. local `smriti-memory` privacy boundary — allow memory dictation/diffs in authenticated Kosha vs. **keep personal memory strictly local** (Mac / local Plannotator only; recommended).
- **Card 5 (`D4`, `LD-36`, `LD-38`):** Phase 2A/2B scope trim for Map Suite + Live Cockpit — keep full vs. trim Map only vs. trim Cockpit only vs. **trim both to lean Phase 2B.1 MVP before Run 4** (recommended; keeps `box`/`circle`/`polygon` + HTML lasso + `map_overlay` + exact 1024-d `neighbors`/`outliers` + cockpit control bar/gates/free-text rail/item+folder comments; defers `ring`, local UMAP reprojection, 2D centroids/density, and inline comments on clusters/prompts/patches to 2B.2).
- **Card 6 (`D5`, `LD-39`, `LD-45`):** Opus 5.6 Whole-Run Meta-Retrospective timing — blocking inside Gate 4 vs. **required pre-spend checkpoint (after Gate 2 + preflight) + async retrospective alongside `/proposed`** using compact `retrospective_bundle.md` (recommended).
- **Card 7 (`D6`, Open Experiments):** Run transcript-embedding & map-image tests before Run 4 vs. **sequence by dependency** (routing/cutoffs before Run 4; passive telemetry during Run 4; re-embedding/wizard/map-image after Run 4; recommended).

---

## 5. Five Recommendations Declined on First Principles (`X1`–`X5`)

1. **`X1` — Decline 90s MCP `runs wait` long-poll loop** *(Opus F3 partial)*: Risks Cloudflare 120s timeouts, keeps agent turns open consuming session resources, and conflicts with our no-polling principle. Ending the turn cleanly after posting the Kosha `/runs/:id` link (with owner replying to resume) is simpler and rock-solid.
2. **`X2` — Decline adding `union`/`intersect`/`except` keywords inside `where` AST now** *(Astra F12 partial)*: `where (...)` already supports `OR`, `AND`, `NOT`, `-`, and `@set`, and pipeline stages already have `| union`/`intersect`/`except`. Raising a clear error with hint when bare `union`/`intersect`/`except` appear inside `where` prevents silent bugs with minimal code and zero grammar ambiguity.
3. **`X3` — Decline dropping `circle` from `map_region`** *(Opus F14, Neon F6 partial)*: Euclidean distance inside `map_coords` is ~8 lines of code, adds zero architectural risk, and directly matches your "circle a cluster" mental model (`LD-36`).
4. **`X4` — Decline building a full general-purpose taxonomy undo stack** *(Astra F13 partial)*: Trial runs are already isolated from active Run 1 and assignment batches already have undo; a lightweight pre-merge trial taxonomy snapshot covers realistic recovery needs without a second undo subsystem.
5. **`X5` — Decline silently downgrading `LD-40` from full-corpus to a staged benchmark** *(Opus F5 / Neon F1)*: Because you explicitly locked full-corpus/full-X to avoid small-sample bias, the orchestrator does **not** override `LD-40` unilaterally — it is escalated directly to **Card 2** with real estimator numbers for your explicit choice.

---

## 6. What All 3 Reviews Agree to Keep As-Is

- One shared single-parent category tree with a mandatory LinkedIn-only check (`LD-02`, `LD-42`).
- Categories-first Phase 2 scope, facets deferred (`LD-41`).
- Leiden with agent-chosen `k` up to 200; cluster membership and 2D proximity remain hypotheses verified per-item by System-1 (`LD-31`, `LD-35`, `LD-37`).
- Dynamic L1–L4 depth, parent placement, no forced symmetry, no `>10%` floor (`LD-26`, `LD-32`).
- Honest `Uncategorized` separated from `needs_new_folder` (`LD-29`, `LD-37`).
- Media transcripts and link titles in compact cards without mutating existing embeddings (`DR-11`).
- Literal prompt preview + ~20-item dry run (`DR-07`).
- Postgres-backed run control with lightweight 2–3s HTTP polling — no WebSockets or message broker (`LD-38`).
- Stable IDs, durable human rulings, undo batches, one-pointer promote/rollback (`LD-11`, `LD-18`).
- Host-owned `PLAYBOOK.md` (edits as proposals only) and protected human-written `## Notes` (`LD-33`, `LD-34`).
