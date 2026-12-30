# Solidified Empirical Findings & Open Experiments

> **Purpose:** Separates **verified empirical measurements & platform facts** (already proven on real data/APIs) from **Open Empirical Experiments** that the user explicitly wants decided by real data before locking defaults.
> **Last updated:** 2026-12-29 (**v15.2** — clarified Mac vs. Hetzner UMAP timings, added offline `jev.py` cost envelope, noted embedding media cap, and sequenced open experiments by dependency).

---

## 1. Solidified Empirical Findings (Verified Measurements)

### 1.1 System-1 Decision APIs & Scoring Mechanics
- **Scoring text length (`2,000` chars / ~500 tokens):** On real X posts (`measurements_2026-11-21_jev.md`), sending the first 2,000 characters achieves **99–100% agreement** with full text (mean |Δp| = 0.003–0.013). Truncating to 600 chars (~150 tokens) misses genuine positives on long posts; rule-built summaries miss 21/33 positives.
- **Request layout (per-item vs. per-question packing):**
  - Shared input is billed **once per request** regardless of question count; output tokens are **$0**.
  - Per-item packing (item as shared input, all candidate labels as questions) is cheaper and better calibrated for multi-label scoring; per-question packing (question as shared input, up to 100 items packed) is ~2.5× cheaper for single-question sweeps across many items.
  - The two layouts do **not** return identical probabilities (92–97% agreement at 0.8; per-question is more cautious) — therefore **cache keys must include request layout** and exact rendered question wording.
- **Provider pricing & verified benchmark numbers (Dec 2026):**
  - **Google `gemini-decision-2` (published Dec 15, 2026):** Frontier score **79** on Artificial Analysis Decision Index (up +13 pts from Decision 1, ahead of Fastino's 76); **120–170ms** latency; **$0.10 / 1M input tokens**, **$0 output**; **262,144** input tokens; up to **1,000 questions/request**; native **Text, Image, Video, Audio, PDF**; paid tier not used for training. Supports 3 primitives: `noul` (yes/no), **`choice` (2–255 options returning top option, per-option probabilities & confidence)**, and `score` (2–255 levels).
  - **Fastino GLiDE (`fastino/GLiDE`, measured Dec 6, 2026):** Decision Index 76; **$0.04 / 1M input tokens** (~$0.29/1k items); **90% placed @ 89.1% precision** (`0.8` cutoff) and **79% placed @ 94.2% precision** (`0.9` cutoff) on Kosha Round-2 fixtures; **96.7–100%** held-out belief revision.
  - **TypeSafe Jev (`jev-1.14.0`, measured Nov–Dec 2026):** **$0.042 / 1M input tokens** (~$0.19/1k); 64k token request cap; 260-token fixed request overhead; on 250-item Phase 2 benchmark (`phase2_system1_benchmark.md`), `typesafe_noul @ 0.80` reached **83% acceptable accuracy, 100% precision, 76% recall** at `~$0.51 / 8k` est., while `typesafe_choice @ 0.50` reached **80% acc, 85% prec, 81% rec** at `~$0.44 / 8k` est.
  - **OpenAI Decisions (`gpt-6-luna`, measured Dec 6, 2026):** `$0.10/M` (`$0.125/M` cache write), 145 extra tokens/question, 400-question cap; over-labels at 0.8 (needs `0.90`/`0.95` cutoffs).
  - **Local fallback (`hs-decide-1-flash`):** Apache-2.0, 0.8B, `$0` local Apple Silicon MLX for secret/sensitive items.
- **Append-never-replace enrichment invariant:** Measured in Kosha and Round-2 ablations: replacing raw lead text with an LLM summary loses recall on yes/no topical questions. Enriched metadata or 1-line LLM notes must **always be appended** (placed before the 2,000-char scoring cut), never replacing original text.
- **Factual phrasing > hypothetical phrasing for System-1:** Asking factual predicates (*"shows a 3D game, mechanic, interactive graphics..."*) achieved **72% recall** vs. **24%** for hypothetical intent phrasing (*"useful as inspiration for user's game idea?"*) at 100% precision.
- **LLM `describe` batch size (`phase2_system1_benchmark.md` §3):** On 40 thin items (25–167 chars), `batch_size=10` gave the best latency/yield tradeoff (`3.2s`, 38/40 yield, `$0.00097`), vs. `batch_size=20` (`7.2s`) and `batch_size=40` (`9.5s`).

### 1.2 Real Corpus Facts
- **Kosha live corpus (7,992 items: 7,159 X + 833 LinkedIn):**
  - **5,349 / 7,992 (66.9%)** have image/video/speech media transcripts or extracts. Including those extracts raised thin-item median length **27 → 347 chars (18.5×)** and thin-item recall **25.7% → 82.9%**.
  - **Why `"Open Source Repos"` failed:** A format tag competing in the single topic tree swallowed 387 of 760 GitHub posts. Separating format out of the topic tree + feeding domain-focused link metadata raised GitHub topic placement from **65% → 75%** (93.9% judged recall).
  - **Multi-category cardinality:** ~30% of Kosha bookmarks genuinely span 2 topics; once formats are separated, only **6% (12/200)** span 3 topics — supporting a provisional `max_categories = 2` cap for Kosha.
  - **Cluster snippet sizing:** Plain `head150` drops media/link signal on **80.2%** of Kosha items; a structured compact line (`[author|domain|type] head150 ◇media100 →link70`, ~63 tok mean) recovers 63% of the gap to full text.
  - **Pure cluster peel-off hurts multi-label items:** Peeling off items scoring ≥0.90 on their cluster's single label drops **25.9%** of legitimate secondary branch placements.
- **Other personal corpora inspected:**
  - **Workona export:** 7,140 tabs (6,291 unique URLs), 766 bare/short titles, `Current 1–27` uncategorized (~750+ tabs), heavy `[Bracket]` workarounds due to Workona's 1-level folder limit.
  - **1Password:** 2,327 items (2,296 logins), currently zero org tags; `op item edit --tags` **overwrites** all existing tags unless read-and-unioned first.
  - **Obsidian Vault:** 1,176 notes, 30 top-level folders, depth 1–4.
  - **FileVyasa / local disk:** ~635 shallow files in `~/Downloads`, ~5,492 shallow files + ~232k files inside code repos in local archive folders (validates atomic folder units).

### 1.3 Verified Platform & API Constraints
- **Postgres `ltree`:** Rejects `-`, `+`, and `.` in path labels — requires numeric-ID paths with display paths derived on read.
- **Gmail API:** `gmail.metadata` scope blocks `q=` search — `gmail.readonly` is required for sign-up search.
- **Google Photos API (since 2025):** Can only read app-created photos — Apple Photos (`osxphotos`) is the clean local source.
- **YouTube Data API:** 200 playlist-write quota/day; Watch Later is not API-accessible (requires browser/export).
- **Embedded Graph DBs:** `kuzudb/kuzu` was archived Oct 2025; plain Markdown is simpler and more durable for `smriti-memory`.

### 1.4 Verified Full-Corpus Leiden & UMAP Measurements (2026-12-25)
- **Settled clustering algorithm (`phase1a_clustering_bakeoff.md`, `LD-31`):** `leidenalg` + `igraph` on an undirected 15-NN cosine graph beat `MiniBatchKMeans` decisively (14 vs. 1 repeatable niche topics at ~120 groups, 0.67 vs. 0.39 leave-out stability, exact cross-process determinism).
- **Live full-corpus benchmark (all `7,988` embedded / `7,992` saved Kosha items, 1024-d `voyage-4-large`, `$0.00` — measured on local Apple Silicon Mac after SSH export; media input already capped at 2,000 chars in `kosha/search/embeddings.py:33`):**
  - DB export + SSH transfer: **`19.1s`**
  - 15-NN cosine graph construction (`92,579` edges): **`2.74s`**
  - **Macro Leiden (`k = 35 → 34` clusters):** **`6.79s`** — surfaced only **1** tight niche cluster, median cohesion **`0.7041`**.
  - **Fine Leiden (`k = 120 → 120` clusters):** **`5.40s`** — surfaced **30** tight niche clusters hidden by Macro 35, raised median cohesion **`0.7041 → 0.7464`**, and left only **3** fat clusters `>150` items.
  - **Direct 1024-d full-corpus UMAP (`7,988` points, zero downsampling, Apple Silicon Mac):** **`13.16s`**
  - **Total local Mac graph + dual-pass Leiden + full UMAP runtime:** **`28.09s`**, **`$0.00`** API spend.
  - **Production Hetzner VPS timing (`~/.agents/projects/kosha-knowledge-library/knowledge.md`, 2026-12-24):** `all | groups 30 viz` on ~8,000 items took **~6 minutes** on the server — far past Cloudflare's **120s** proxy timeout and Postgres's `15s` statement timeout, requiring async/off-request map generation cached per embedding version.

### 1.5 Verified Offline Cost Envelope (`constella.providers.jev` Estimator, 2026-12-29)
Synthetic full-corpus estimates (`7,992` items unless noted, 900–1,200 char items, ~40-char paths, 120–150 char 1-line descriptions, both abstentions included, `choice` unless noted; excludes extra branch expansions, retries, calibration, and judging; `by="item"` repeats all options on every request with no server-side prefix caching):

| Configuration | TypeSafe (`$0.042/M`) | Fastino (`$0.04/M`) | Gemini (`$0.10/M`) | OpenAI (`$0.10/M` + cache write) |
|---|---:|---:|---:|---:|
| Arm A alone — 100 folders | ~$1.92 | ~$1.76 | ~$4.42 | — |
| Arm A alone — 225 folders | **$3.39–$4.10** | $3.16–$3.84 | **$7.93–$9.62** | $9.98 |
| Arm A alone — 225 folders, 350-char context | $7.88 | $7.43 | $18.61 | — |
| Arm A+B+C — 100 folders (`choice`) | $3.20 | $2.78 | $7.04 | $9.06 |
| Arm A+B+C — 225 folders (`choice`) | **$4.97** | $4.46 | **$11.23** | $14.31 |
| Full-X (7,159) A+B+C — 225 folders (`choice`) | **$4.45** | $3.99 | **$10.06** | $12.82 |
| Arm C — 20 options (`choice`) | $0.52 | $0.43 | $1.10 | — |
| Arm C — 20 folders (`noul`) | $0.92 | $1.09 | $2.53 | — |
| Arm D hybrid `noul` verification step (top 5) | +$0.35 | — | — | — |

### 1.6 Verified Run 3 Audit Baseline (2026-12-25)
Factual baseline from `experiments/phase2_eval.md` and `visuals/phase2_review/drift_audit_and_grilling_bank.md` (`run_id=3`, `status: review`, unpromoted; active `run_id=1` untouched):
- **Tree shape:** 77 total nodes (70 scorable, 7 containers), **capped at 2 levels** (`0` L3/L4 subfolders) due to the stale `docs/MCP.md` recipe; **23 scorable buckets `>150` items** (14 `>200`, peaking at 321).
- **Coverage & blind precision:** `6,786 / 7,992` (`84.9%`) placed across 70 scorable folders; population-weighted blind precision **`89.3%`** (`95.0%` on confident `>=0.90` and newly created Stage-2 folders, `80.0%` on doubtful `<0.90`, `n=100` blind Gemini Neon High audit); total spend **`$1.7326`**.
- **Identified structural gaps:** `0` `smriti-memory` updates written or proposed; `DR-11` dropped `item_media.extract_text` and `item_links` titles from cluster cards on 66.9% of items; `DR-08` posted intent questions after closing the run with zero mid-run approval gates; `DR-09` emitted a raw 653 KB / 947-step `trace.html` without an executive narrative.

---

## 2. Open Empirical Experiments (Sequenced by Dependency — v15.2)

### Tier 1 — Before Production Spend (Inside Run 4: Gate 3a → Gate 3b)
1. **Full-Corpus (~7,992) or Full-X (~7,159) Deep-Tree System-1 Routing Benchmark (`A/B/C/D`) on TypeSafe (`LD-40`):**
   - Run on the **Gate-2-frozen L1–L4 tree** inside Run 4 (stable IDs reuse the winner's Postgres `score_cache` rows at **`$0.00`**; mandatory `$0` cost preflight after Gate 2; raise Kosha's `$0.50/$2.00/$5.00` caps first).
   - Compare all 4 arms with **`path + 1-line description with examples`** (unmodeled multi-sentence overviews & frozen-count ablation dropped from initial pass): **(A)** Full-tree `choice` (with ancestor branch-mass rollup), **(B)** 2-step Coarse→Fine (non-scorable containers + `noul` Step 1), **(C)** Wider Shortlist `N=16–20` (optional `max_per_root`), and **(D)** Hybrid (`Full-tree choice` top ~5 → `noul`). Include a quick LinkedIn check if Full-X.
2. **Per-Mode / Per-Size Cutoff Calibration & Secondary Verification (`LD-28`, `DR-12`):**
   - Calibrate primary, secondary (`choice` decoupled from `0.85`), and `needs_new_category` cutoffs on TypeSafe using the **clean-context Gemini Neon High ~200 blind disagreement audit** (`LD-25`).

### Tier 2 — Passive Telemetry Recorded During Run 4 (Zero Extra Reruns)
3. **Unified vs. Separate `source:x` & `source:linkedin` Discovery Yield (`LD-42`):** Record how many kept categories/splits came exclusively from LinkedIn-only or X-only discovery vs. the unified map (single shared tree).
4. **Uncategorized-over-Categorized `map_overlay` & 1024-d `neighbors` Recovery (`LD-36`):** Log items recovered via overlay + `neighbors` vs. clustering `@uncategorized` alone.
5. **Tree Diagnostics & Multi-Category Cap (`max_categories = 2` vs. Rare 3-Branch Intersections):** Log sibling-confusion pairs, shortlist recall at 8/16/20 vs. Arm A, unplaced recall (Run 3 missed 15/20), cost of adding 5 folders, and how often items genuinely qualify for a 3rd distinct branch.

### Tier 3 — Deferred Controlled Experiments (Post-Run 4)
6. **Dynamic Leiden `k` Policy (`Round 2 A1`):** Controlled comparison of ADE-chosen dynamic `k <= 200` vs. fixed Macro (~35) + Fine (~120) dual-pass recipe.
7. **Transcript Length Effect on Embeddings (`Round 1 A1 / DR-11`):** Keep existing 2,000-char-capped embeddings fixed through Run 4; test raw vs. summarized transcripts in a separate re-embedding experiment afterward.
8. **Multimodal Cluster Map Image Utility (`V13-C2`, `Round 1 A2`):** Controlled check of gridded map PNG + compact text cards vs. text cards alone.
9. **Agentic Loop Structure (`Round 1 A3`):** Dynamic Claude Code-style loop (`PLAYBOOK.md` + gates) vs. structured 5-gate wizard across a separate controlled run.
10. **DOM HTML Attribute Extraction (`V13-C5`, Workona/1Password Phase):** Confirm highest-signal `$0` HTML/DOM metadata fields on bare URLs.
