# Solidified Empirical Findings & Open Experiments

> **Purpose:** Separates **verified empirical measurements & platform facts** (already proven on real data/APIs) from **Open Empirical Experiments** that the user explicitly wants decided by real data before locking defaults.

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
  - **TypeSafe Jev (`jev-1.14.0`, measured Nov–Dec 2026):** **$0.042 / 1M input tokens** (~$0.19/1k); 64k token request cap; 260-token fixed request overhead; 75.4% overall precision @ 0.8.
  - **OpenAI Decisions (`gpt-6-luna`, measured Dec 6, 2026):** `$0.10/M` (`$0.125/M` cache write), 145 extra tokens/question, 400-question cap; over-labels at 0.8 (needs `0.90`/`0.95` cutoffs).
  - **Local fallback (`hs-decide-1-flash`):** Apache-2.0, 0.8B, `$0` local Apple Silicon MLX for secret/sensitive items.
- **Append-never-replace enrichment invariant:** Measured in Kosha and Round-2 ablations: replacing raw lead text with an LLM summary loses recall on yes/no topical questions. Enriched metadata or 1-line LLM notes must **always be appended** (placed before the 2,000-char scoring cut), never replacing original text.
- **Factual phrasing > hypothetical phrasing for System-1:** Asking factual predicates (*"shows a 3D game, mechanic, interactive graphics..."*) achieved **72% recall** vs. **24%** for hypothetical intent phrasing (*"useful as inspiration for user's game idea?"*) at 100% precision.

### 1.2 Real Corpus Facts
- **Kosha live corpus (7,992 items: 7,159 X + 833 LinkedIn):**
  - **5,349 / 7,992 (66.9%)** have image/video/speech media transcripts or extracts. Including those extracts raised thin-item median length **27 → 347 chars (18.5×)** and thin-item recall **25.7% → 82.9%**.
  - **Why `"Open Source Repos"` failed:** A format tag competing in the single topic tree swallowed 387 of 760 GitHub posts. Separating format into an orthogonal facet + feeding domain-focused link metadata raised GitHub topic placement from **65% → 75%** (93.9% judged recall).
  - **Multi-category cardinality:** ~30% of Kosha bookmarks genuinely span 2 topics; once formats move to facets, only **6% (12/200)** span 3 topics — supporting a max-2 placement cap for Kosha.
  - **Cluster snippet sizing:** Plain `head150` drops media/link signal on **80.2%** of Kosha items; a structured compact line (`[@author|domain|type] head150 ◇media100 →link70`, ~63 tok mean) recovers 63% of the gap to full text.
  - **Pure cluster peel-off hurts multi-label items:** Peeling off items scoring ≥0.90 on their cluster's single label drops **25.9%** of legitimate secondary branch placements.
- **Other personal corpora inspected:**
  - **Workona export:** 7,140 tabs (6,291 unique URLs), 766 bare/short titles, `Current 1–27` uncategorized (~750+ tabs), heavy `[Bracket]` workarounds due to Workona's 1-level folder limit.
  - **1Password:** 2,327 items (2,296 logins), currently zero org tags; `op item edit --tags` **overwrites** all existing tags unless read-and-unioned first.
  - **Obsidian (`SreePersonalNotes`):** 1,176 notes, 30 top-level folders, depth 1–4.
  - **FileVyasa / local disk:** ~635 shallow files in `~/Downloads`, ~5,492 shallow files + ~232k files inside code repos in `~/Harddisk folder` (validates atomic folder units).

### 1.3 Verified Platform & API Constraints
- **Postgres `ltree`:** Rejects `-`, `+`, and `.` in path labels — requires numeric-ID paths with display paths derived on read.
- **Gmail API:** `gmail.metadata` scope blocks `q=` search — `gmail.readonly` is required for sign-up search.
- **Google Photos API (since 2025):** Can only read app-created photos — Apple Photos (`osxphotos`) is the clean local source.
- **YouTube Data API:** 200 playlist-write quota/day; Watch Later is not API-accessible (requires browser/export).
- **Embedded Graph DBs:** `kuzudb/kuzu` was archived Oct 2025; plain Markdown is simpler and more durable for `smriti-memory`.

---

## 2. Open Empirical Experiments (To Decide by Real Data)

The user explicitly requested that the following design choices be **decided empirically on real data**, not assumed up front:

1. **Clustering Algorithm — Leiden vs. `MiniBatchKMeans` (`V13-C3`):**
   - Run a $0 offline comparison on the real 7,992 Kosha vectors comparing `MiniBatchKMeans` (with recursive drill-down) vs. `k-NN + Leiden` (do **not** rule out Leiden solely over license concerns; also evaluate BSD `scikit-network` Leiden). Check whether Leiden surfaces small cohesive niche topics that `MiniBatchKMeans` misses.
2. **System-1 `gemini-decision-2` (`choice` + `noul`) vs. `Fastino GLiDE` (`V13-C4`, `V13-C12`):**
   - Benchmark `gemini-decision-2` using native `choice` (with explicit `"Uncategorized / None of the above"` option) vs. `gemini-decision-2` `noul` vs. `Fastino GLiDE` `noul` on 250 real Kosha items (measuring precision, coverage, multi-label recall, latency, and cost).
3. **DOM HTML Attribute Extraction (`V13-C5`):**
   - Test real URLs across Kosha, Workona, and 1Password to empirically determine which HTML/DOM attributes (or combination: `<title>`, `meta[name=description]`, `og:*`, `twitter:*`, JSON-LD, `<h1>`, first `<p>`) yield the highest-signal link summary at $0 LLM cost.
4. **Tier-2 Selective LLM Enrichment Batch Size (`V13-C6`):**
   - Empirically find the optimal batch size (e.g., 5 vs. 10 vs. 20 vs. 40 items/call) on real thin items, balancing cost, latency, JSON schema compliance, and downstream classification accuracy.
5. **Optional Constellation PNG for Multimodal Agents (`V13-C2`):**
   - Empirically test during Phase 2 whether returning an optional annotated cluster PNG to Claude Opus 5.6 improves macro-taxonomy proposals compared to text-only cluster cards.
6. **Parent-Node Item Placement (`V13-C1`, `LD-26`):**
   - Parent-node placement is **locked ON by default** (broad items land on parents via deepest-node-wins). During the 250-item Kosha test, check only whether specific top-level parents warrant explicit opt-out as pure containers.
