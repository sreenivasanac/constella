# Constella, Kosha & `smriti-memory` — Vision, Mental Model & Requirements

> **Purpose:** Durable, implementation-agnostic capture of user vision, directional requirements, and target domains. Contains no schema DDLs, class signatures, table/column names, or implementation plans so it can be reused to design or redesign the system from scratch.
> **Last updated:** 2026-12-29 (**v15.2** — integrated Phase 2 Redesign & Grilling Q&A, all 11 Plannotator annotations, and all 7 tri-model review triage selections).

---

## 1. High-Level Vision & Mental Model

1. **Skilled Human-Assistant Delegation Feel:**
   - Automated organization should feel as if a **skilled human assistant who understands the owner's goals, projects, relationships, and why each item was saved** sat down and organized everything thoughtfully.
   - Before organizing, the assistant first understands the owner at a high level (goals, intents, background via `smriti-memory` and Q&A) and peeks at the underlying data source. Whenever there is ambiguity, the assistant **leans toward asking the owner** rather than guessing silently.
   - Categorize primarily by **user intent** ("why did I save this?"), not surface format or brittle regex/domain heuristics (e.g., GitHub repos saved for distinct intents should land in their respective topic/intent folders rather than a generic `"Open Source Repos"` bucket; sibling domains like `chase.com` and `jpmorgan.com` should be recognized semantically).
2. **Agentic Toolbox — Not a Rigid Pipeline (Claude Code / Codex / T3 Code Style):**
   - **Constella** is a generic, publishable library and MCP server exposing **orthogonal, composable elemental operations** — analogous to how coding agents like **Claude Code**, **Codex**, and **T3 Code** dynamically compose `grep`, scripts, and tools rather than running a fixed deterministic algorithm.
   - The calling ADE / AI agent decides the organizing workflow and order of operations dynamically based on the data, guided by a **host-owned standalone Markdown Playbook** (e.g., `kosha/docs/PLAYBOOK.md`, separate from generic Constella playbooks; future hosts such as 1Password or Obsidian own theirs).
   - **Human-assistant elemental primitives:** Every operation a human assistant would perform across bookmarks, files, accounts, notes, videos, contacts, and emails must be possible as clean, chainable primitives:
     - **Macro & cohort inspection:** Surveying counts/structure, grouping by author/channel/domain/folder/source, detecting duplicates/variants, and chaining Kosha's existing **`where (...)` parenthesized boolean expressions** (`OR`, implicit `AND`, `NOT`/`-`, `@set`) and pipeline set stages (`| union`, `| intersect`, `| except`) across author, domain, taxonomy `category:`, source `folder:`, `source:x` / `source:linkedin`, `state:uncategorized`, TF-IDF terms, and semantic search (e.g., `where (category:"AI" OR category:"Coding") | semantic "reinforcement learning project" top 300`, then verifying candidates with System-1).
     - **Dynamic Leiden clustering (`k` up to 200):** Running Leiden at macro, fine, source-scoped (`source:x` or `source:linkedin`), or dynamically chosen resolutions — showing a compact index table of all groups plus paged media-rich cards without silently dropping niche groups.
     - **Google-Maps spatial lasso & overlays (Phase 2B.1 MVP):** Plotting the **full corpus** (zero downsampling up to 15,000 items, **async background job** cached per embedding version for Cloudflare 120s safety) as both a coordinate-gridded static PNG (top ~30–40 labels) and a durable interactive zoom/search/lasso HTML map, supporting `box`/`circle`/`polygon` → `@region`, **`map_overlay`** (superimposing `uncategorized` over categorized folder islands), and exact 1024-d cosine **`neighbors` & `outliers`** decoupled from 2D projection distortion (`ring`, local UMAP re-projection, and 2D centroids/density deferred to Phase 2B.2).
     - **Media-rich compact inspection:** Showing truncated item cards that include media transcripts/extracts and link titles (so the agent never flies blind on media-heavy items) while limiting per-item text length to prevent context rot.
     - **Taxonomy & reversible writes:** Drafting, splitting, merging, moving, renaming, and deleting folders/labels; previewing exact literal System-1 prompts and dry-run decisions before full spend; applying changes reversibly with undo/rollback.
   - **Continuous two-way Q&A, free-text thinking capture & parallel continuation:** Like a real human assistant, the agent parks ambiguous items (`@needs_you`) and asks clarifying questions mid-run while continuing to organize unambiguous areas in parallel. Every Q&A card, every Gate 1–4 approval card, and a persistent live **"Your Thinking & Steer"** composer (plus inline item/folder/cluster/prompt comments) offer a **dictation-friendly optional free-text box** with destination chips so the owner's thinking flows directly into the active **ADE run**, **`smriti-memory`**, and/or proposed **`PLAYBOOK.md`** edits. Stop criteria are directional — the ADE agent may also trigger continuation passes when judgment or owner direction warrants it.
3. **System-1 Parallel Classification + System-2 Reasoning Split:**
   - **System-2 (Frontier LLMs):** Used for exploration, discovering/refining taxonomy structure, inspecting clusters/samples (with counts, current tree, and optional cluster visuals), generating clarifying questions, updating memory, orchestrating tool calls, and blind quality evaluation. Never used as a brute-force per-item classifier across tens of thousands of items.
   - **System-1 (Fast, Cheap Parallel Decision Models — e.g., Google `gemini-decision-2`, TypeSafe Jev, Fastino GLiDE, local MLX models):** Used to check items in parallel once intent and taxonomy are understood — both for binary verification (*"Does this item belong in folder X?"*) and direct multi-option selection (*"Which folder does this item best belong to, or Uncategorized / Needs New Folder?"*).
   - **Explicit `needs_new_folder` discovery loop + honest abstention (`Uncategorized`):**
     - Never force poor fits into bad labels. Items where we are not confident of user intent or fit go to derived **`Uncategorized`** (which shrinks over time as the self-organizing process improves), while an optional **`Miscellaneous`** leaf folder handles genuinely miscellaneous items if desired.
     - **`needs_new_folder`** is a first-class System-1 option for substantive items that deserve a folder not yet in the tree. The ADE agent inspects `@needs_new_folder` (combined with semantic/TF-IDF/author sweeps), proposes a folder name and placement in the taxonomy, and re-runs System-1 per item so only the genuine fitting subset enters the new folder.
4. **Dynamic, Non-Rigid Hierarchy Depth (L1–L4):**
   - Organize items dynamically as a human would — **no rigid 2-level cap and no forced symmetry**. A 300-item folder and a 30-item folder can coexist when earned; low-volume or single-intent topics can stay flat at 1–2 levels, while dense or owner-priority domains can naturally reach 3–4 levels.
   - Depth heuristics (size + sub-cluster cohesion, owner-priority focus areas, tight 15–60 item niche leaves) are **directional guidance**, not rigid deterministic rules; empirical data and human judgment decide.
5. **Macro-Level & Cohort Reasoning + Source Awareness:**
   - Not every item needs to be read individually by an LLM. Cohesive folders (e.g., a code repo on disk) can be classified at the folder level; posts by a single-topic author, domain, or curated folder can be grouped by metadata, piped with filters, and verified with System-1.
   - Existing folder structures (e.g., Workona workspaces, Obsidian folders, legacy Kosha tags) are treated only as **soft underlying data / guidance**, never assumed optimal.
   - In mixed-source corpora (e.g., Kosha's ~7,159 X bookmarks + ~833 LinkedIn saves), support slicing/running Leiden & cohort discovery separately for `source:linkedin` and `source:X` (as well as `state:uncategorized`) alongside a unified corpus map, while keeping **one shared category tree** so cross-source topics never fragment.

---

## 2. Core Non-Functional Requirements

- **Scale:** Must scale cleanly to **10,000–30,000+ bookmarks** (Kosha), **20,000–40,000+ emails** (Gmail), **2,300+ accounts** (1Password), **~500+ saved videos** (YouTube), **~1,200+ notes** (Obsidian), and large local file trees (FileVyasa).
- **Token, Cost & Latency Efficiency:**
  - Never dump raw corpora into an LLM context window; pass counts, taxonomy summaries, distinctive terms, metadata distributions, and compact truncated representative samples (plus optional cluster visuals).
  - Use a lazy enrichment waterfall: rely on existing text/transcripts first ($0), then lightweight HTML/DOM metadata fetching ($0 LLM), and invoke 1-line LLM enrichment only selectively where needed.
  - *Note on media transcripts vs. embeddings:* Fixing cluster cards to include media transcripts/extracts and link titles does **not** alter existing embeddings. Whether long raw media transcripts vs. summarized/truncated transcripts materially affect embedding quality is tracked as an explicit empirical experiment before changing embedding inputs.
- **Moderately Simple yet Robust:**
  - Prefer the simplest design that remains genuinely robust. Do not over-engineer for rare/impractical edge cases; weigh every safeguard by real-world frequency and impact.
- **Zero Backward-Compatibility Constraints:**
  - None of **Constella**, **Kosha**, or **FileVyasa** have external users yet. Make the cleanest first-principles design choices without legacy baggage.
- **Privacy & Local-First Data Ownership (with authenticated Kosha Web UI carve-out, v15.2):**
  - Canonical `smriti-memory` Markdown files and private run artifacts stay strictly local on the user's Mac (never hosted publicly, never committed to public code repos). **Carve-out (2026-12-29):** free-text `smriti-memory` dictation and diff previews are permitted inside the **authenticated single-user Kosha Web UI** (private Hetzner VPS), while static/shared trace exports preserve redaction & sandboxing.
  - Hard secret/PII protection: credentials, API keys, passwords, 1Password free-text notes, and local-only private metadata (usernames, contact phones/emails, private family photos) must never be sent to cloud embedders, scorers, or LLMs. Paid / zero-training API tiers are required for private personal corpora.
- **Live Observability, Owner Control & Independent Quality Evaluation:**
  - The owner wants to **visualize organization live as it happens** and **Pause / Stop / Start / Steer** a run directly inside Kosha's Web UI (`/runs/:id` Phase 2B.1 MVP cockpit + `/organize`, inline comments on items & folders; clusters/prompts/patches & phone bottom-sheet deferred to Phase 2B.2).
  - Post-run and live traces present an **executive narrative** (phase timeline, tree diffs, artifact-backed literal prompts, worked examples, spend/coverage) with raw tool-call steps collapsed underneath.
  - **Gemini Neon High** runs the clean-context blind item-level disagreement audit (`~200` items, `LD-25`), while **Claude Opus 5.6** runs the **required pre-spend checkpoint** (after Gate 2 + `$0` preflight) and an **async post-run Whole-Run Meta-Retrospective** alongside `/proposed` (`LD-45`).
  - **Evaluation style:** The user will not hand-label a benchmark set; quality is judged via blind cross-model/clean-context evaluation + eyeballing disagreements and preview results.

---

## 3. Model, Tooling, Media & Budget Preferences

- **Model Roles:**
  - **Redesign, architecture, clean re-implementation & Run 4 orchestration (v15.2):** **Gemini Neon (`Medium`)** builds Phase 2A/2B.1 and drives Run 4.
  - **Blind Item-Level Disagreement Audit (`LD-25` reaffirmed):** **Gemini Neon (`High`)** in a clean context (`~200` disagreement items).
  - **Whole-Run Meta-Retrospective (`LD-45`):** **Claude Opus 5.6** runs the required pre-spend checkpoint (after Gate 2 + `$0` preflight) and the async post-run retrospective alongside `/proposed` (proposals only for Design Plan / algorithm / `constella` / `kosha` / DB / process / `PLAYBOOK.md`).
  - *(Historical note, 2026-12-22–24: Claude Opus 5.6 previously handled Phase 1A/1B implementation and Run 3; both Gemini Neon and Claude Opus remain available in T3 Code.)*
- **Driver Environment:** Running organization primarily via **MCP from T3 Code / Claude Code / Antigravity** (which has direct access to local `smriti-memory`), paired with **Kosha's Web UI** (`/runs` live view, `/organize` mid-run Q&A, `/proposed` preview & promote).
- **Walkthrough & Explainer Media:** Standardize on **Gemini 3.8 Flash TTS (`Charon`)** (~$0.0055/clip, ~$0.06 per 4.5-min video, 24 kHz WAV) for future visual walkthroughs instead of robotic macOS system voices.
- **Budgets & Credits:**
  - Live Kosha bookmark organizing budget: **~$5 average**, up to **$15 ceiling** overall for Phase 2 live runs (ask before exceeding).
  - **CodeRabbit:** User has **100 free CodeRabbit credits expiring January 11, 2027** — explicitly authorized for use on this project's development reviews.

---

## 4. Target Domains, Hosts & Use Cases

| Domain / Host | Scale & Nature | Key User Requirements |
|---|---|---|
| **Kosha Bookmarks** *(Primary Pilot)* | ~8,000+ X & LinkedIn bookmarks (plus future Workona ~7,140 browser tabs & YouTube). Mostly general bookmarks; a sparse subset ties to active projects. | Robust **agent-native bookmark manager** combining powerful agentic search + intent-aware auto-labeling. **Phase 2 scope is categories-first** (hierarchical L1–L4 topic tree); orthogonal facets (project, format, use, etc.) are deferred to a separate later labeling round once usage proves their value. Host-owned playbook at `kosha/docs/PLAYBOOK.md`. Live `/runs` control + `/organize` Q&A + `/proposed` preview before promoting, with easy rollback. Day-2 auto-classification on new bookmarks. Old AI-generated Kosha tags are throwaway (optional quick backup only). |
| **Workona Browser Bookmarks** | ~7,140 tabs / 6,291 unique URLs (many uncategorized `Current 1–27` workspaces). | Both a personal taxonomy reference and a future Kosha/Constella organizing source (many bare URLs needing lightweight HTML metadata fetch). |
| **1Password + Google OAuth Sign-ins** | ~2,327 1Password items (2,296 logins) + websites signed into via Google OAuth (discovered via Gmail sign-up emails & Google connected apps). | Organize accounts using nested tags (e.g., `Finance/Banking`) — **never move items between vaults** and **never overwrite existing tags**. Preserve multi-email / multi-password login variants locally for later dedup without complicating organizing. Support a follow-on **cleanup UI** where user picks accounts to **delete**, **update address**, or **unsubscribe** (actual browser cleanup bot is a separate later project, always with per-account confirmation). |
| **YouTube Saved Videos** | ~500 saved videos across existing playlists/folders. | Better topic organization and playlist curation via ADE agent + Constella MCP + browser/YouTube tools. |
| **Dex PRM + Contacts + LinkedIn + X** | Personal Relationship Management across multiple contact sources. | Organize/label contacts (relationship circles, domains, locations, cadence) and support reversible cross-source person matching via AI agent + Constella MCP. |
| **Gmail** | 20,000–40,000+ emails. | Topic/sender labeling + orthogonal facets (OTP, receipt, newsletter, action: move newsletter to another email, unsubscribe, delete accounts found via email). |
| **Obsidian Vault** | ~1,176 personal notes. | Reference for personal taxonomy style + future organizing target (life-area tree + status/project facets; protect sensitive/journal notes). |
| **FileVyasa (Local Files & Photos)** | Local desktop app (`~/Downloads`, local archive folders, photos). | Strict single physical folder destination + orthogonal facets (people, document type). Treat cohesive code repos/folders as atomic units. Offline/local model support. |
| **Generic / Publishable PyPI & MCP** | External users (e.g., customer support tickets, arbitrary CSV/JSONL corpora). | Keep Constella 100% domain-agnostic, publishable to PyPI, with optional standalone MCP server and host-owned Markdown Playbooks outside core. |

---

## 5. `smriti-memory` — Personal Digital Brain Vision

- **Standalone Cross-App Memory (`smriti-memory`):** Not tied to Constella; reusable by Kosha, FileVyasa, Obsidian, Gmail, Claude Code, Codex, T3 Code, and future personal tools.
- **Active Two-Way Read/Write During Organization:**
  - Organizing runs do **not** treat `smriti-memory` as a static read-only file. As the assistant reads bookmarks/items and receives Q&A answers, it actively proposes memory updates reflecting newly discovered interests, projects, goals, and organizing preferences — and immediately uses those updated learnings in the ongoing organization.
  - **Write safety tiers:** Low-risk organizing rules learned from answered Q&A may be **auto-appended immediately**; risky edits, overwrites, deletions, changes to Identity/Goals/Projects, and supersedes into `history.md` **always require owner approval** via a clear diff preview.
- **What it captures:** High-level, non-obvious personal context — identity, goals, active projects, interests, organizing rules, and key entities/relations (close family, friends, places, organizations, accounts). Avoid storing noisy low-level details.
- **Temporal belief updates (Supersede, Never Union):** When preferences or facts change over time (e.g., dietary preferences, active projects, or city of residence), the old fact must be superseded (moved to `history.md` with date and reason) rather than unioned with the new one, so downstream labels reflect current reality.
- **Human-editable & simple:** Plain Markdown files with clean paths the user can open directly in a text editor/Obsidian; human-written `## Notes` must never be overwritten by tools.
- **Future Digital Brain Expansion (Deferred Phase):** Deep integration with Dex PRM, Contacts, Google Calendar (high-level non-obvious recurring themes & attendees), Apple Photos (`osxphotos`), and optional local-only face recognition (recognizing close family members and key friends to sort local photos in FileVyasa — strictly local, outside git, privacy-hardened).
