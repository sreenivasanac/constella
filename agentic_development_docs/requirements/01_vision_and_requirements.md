# Constella, Kosha & `smriti-memory` — Vision, Mental Model & Requirements

> **Purpose:** Durable, implementation-agnostic capture of user vision, directional requirements, and target domains. Contains no schema DDLs, class signatures, table/column names, or implementation plans so it can be reused to design or redesign the system from scratch.

---

## 1. High-Level Vision & Mental Model

1. **Skilled Human Organizer Feel:**
   - Automated organization should feel as if a **skilled human organizer who understands the owner's goals, projects, relationships, and why each item was saved** sat down and organized everything thoughtfully.
   - Categorize primarily by **user intent** ("why did I save this?"), not surface format or brittle regex/domain heuristics (e.g., GitHub repos saved for distinct intents should land in their respective topic/intent folders rather than a generic `"Open Source Repos"` bucket; sibling domains like `chase.com` and `jpmorgan.com` should be recognized semantically).
2. **Agentic Toolbox — Not a Rigid Pipeline:**
   - **Constella** is a generic, publishable library and MCP server exposing **orthogonal, composable elemental operations** (inspect, filter, stats, group/cluster, peek at link metadata, enrich, score/classify, taxonomy management, assign, diagnose) — analogous to how coding agents like **Claude Code** dynamically compose `grep`, scripts, and tools rather than running a fixed deterministic algorithm.
   - The calling AI agent (Claude Code, T3 Code, Codex, Antigravity, or a host app's LLM layer) decides the organizing workflow and order of operations dynamically based on the data.
   - **Human-assistant elemental operations:** Every operation a human assistant would perform across bookmarks, files, accounts, notes, videos, contacts, and emails must be possible as clean primitives: surveying counts/structure, peeking inside unclear items, grouping by author/channel/domain/folder, detecting duplicates/variants, clustering the messy remainder and zooming in, drafting/refining folders & facets, bulk-assigning obvious piles, checking items cheaply in parallel, verifying cohort patterns (e.g., "≥80% of author X's posts belong to Y"), setting aside ambiguous items to ask the owner, previewing diffs, and applying changes reversibly.
   - **Continuous two-way Q&A:** Like a real human assistant, the agent may pause or park ambiguous items and ask the user clarifying questions (with clickable single-select / multi-select / free-text options and sample items) at any point during organization — not just once up front — and feed those answers back into personal memory.
3. **System-1 Parallel Classification + System-2 Reasoning Split:**
   - **System-2 (Frontier LLMs — e.g., Claude Opus 5.6, Gemini Neon):** Used for exploration, discovering/refining taxonomy structure, inspecting clusters/samples, generating clarifying questions, orchestrating tool calls, and quality evaluation. Never used as a brute-force per-item classifier across tens of thousands of items.
   - **System-1 (Fast, Cheap Parallel Decision Models — e.g., Google `gemini-decision-2`, Fastino GLiDE, TypeSafe Jev, local MLX models):** Used to check items in parallel once intent and taxonomy are understood — both for binary verification (*"Does this item belong in folder X?"*) and direct multi-option selection (*"Which folder/label does this item best belong to, or Uncategorized / None of the above?"*).
   - **Honest abstention (`Uncategorized` / `Miscellaneous`):** Never force poor fits into bad labels. Items that cannot be confidently placed — or low-substance items — should be routed to **Uncategorized** for human review (or **Miscellaneous** where genuinely outside all categories) rather than misclassified.
4. **Macro-Level & Cohort Reasoning (Avoid Needless Per-Item Reading):**
   - Not every item needs to be read individually by an LLM. Cohesive folders (e.g., a code repo on disk) can be classified at the folder level; posts by a single-topic author or videos from a single-topic channel can be grouped by metadata and optionally spot-checked/verified with System-1 models.
   - Existing folder structures (e.g., Workona workspaces, Obsidian folders, current Kosha tags) are treated only as **soft underlying data / guidance**, never assumed optimal.

---

## 2. Core Non-Functional Requirements

- **Scale:** Must scale cleanly to **10,000–30,000+ bookmarks** (Kosha), **20,000–40,000+ emails** (Gmail), **2,300+ accounts** (1Password), **~500+ saved videos** (YouTube), **~1,200+ notes** (Obsidian), and large local file trees (FileVyasa).
- **Token, Cost & Latency Efficiency:**
  - Never dump raw corpora into an LLM context window; pass counts, taxonomy summaries, distinctive terms, metadata distributions, and compact representative samples (plus optional cluster visuals).
  - Use a lazy enrichment waterfall: rely on existing text/transcripts first ($0), then lightweight HTML/DOM metadata fetching ($0 LLM), and invoke 1-line LLM enrichment only selectively where needed.
- **Moderately Simple yet Robust:**
  - Prefer the simplest design that remains genuinely robust. Do not over-engineer for rare/impractical edge cases; weigh every safeguard by real-world frequency and impact.
- **Zero Backward-Compatibility Constraints:**
  - None of **Constella**, **Kosha**, or **FileVyasa** have external users yet. Make the cleanest first-principles design choices without legacy baggage.
- **Privacy & Local-First Data Ownership:**
  - Personal memory (`smriti-memory`) and private run artifacts stay strictly local on the user's Mac (never hosted publicly, never committed to public code repos).
  - Hard secret/PII protection: credentials, API keys, passwords, 1Password free-text notes, and local-only private metadata (usernames, contact phones/emails, private family photos) must never be sent to cloud embedders, scorers, or LLMs. Paid / zero-training API tiers are required for private personal corpora.
- **Observability & Independent Quality Evaluation:**
  - The user wants visibility into how organizing runs proceed (steps, inputs, considerations, reasoning) both during execution and afterward in a structured log, and wants a **second independent LLM** (Gemini Neon) to review/audit run quality and suggest improvements.
  - **Evaluation style:** The user will not hand-label a benchmark set; quality is judged via blind cross-model evaluation + eyeballing disagreements and results.

---

## 3. Model, Tooling & Budget Preferences

- **Model Roles:**
  - **Thinking, architecture, design plans, reviews & quality eval:** **Gemini Neon** (`Medium` / `High`).
  - **Exploration, implementation, testing & execution:** **Claude Opus 5.6** (updated Dec 22, 2026 from Opus 5.5; user has sufficient usage limits in both Gemini Neon and Claude Opus 5.6).
- **Driver Environment:** Running organization primarily via **MCP from Claude Code / T3 Code** (which has direct access to local `smriti-memory` and multiple model options).
- **Budgets & Credits:**
  - Live Kosha bookmark organizing budget: **~$5 average**, up to **$10 total** acceptable (ask before exceeding).
  - **CodeRabbit:** User has **100 free CodeRabbit credits expiring January 11, 2027** — explicitly authorized for use on this project's development reviews.

---

## 4. Target Domains, Hosts & Use Cases

| Domain / Host | Scale & Nature | Key User Requirements |
|---|---|---|
| **Kosha Bookmarks** *(Primary Pilot)* | ~8,000+ X & LinkedIn bookmarks (plus future Workona ~7,140 browser tabs & YouTube). Mostly general bookmarks; a sparse subset ties to active projects. | Robust **agent-native bookmark manager** combining powerful agentic search + intent-aware auto-labeling. Hierarchical topic tree + orthogonal facets (project, format, etc.). Day-2 auto-classification on new bookmarks. Preview trial runs in Web UI before promoting, with easy rollback. Old AI-generated Kosha tags are throwaway (optional quick backup only). |
| **Workona Browser Bookmarks** | ~7,140 tabs / 6,291 unique URLs (many uncategorized `Current 1–27` workspaces). | Both a personal taxonomy reference and a future Kosha/Constella organizing source (many bare URLs needing lightweight HTML metadata fetch). |
| **1Password + Google OAuth Sign-ins** | ~2,327 1Password items (2,296 logins) + websites signed into via Google OAuth (discovered via Gmail sign-up emails & Google connected apps). | Organize accounts using nested tags (e.g., `Finance/Banking`) — **never move items between vaults** and **never overwrite existing tags**. Preserve multi-email / multi-password login variants (`email1+pw1`, `email1+pw2`, `email2+pw3`) locally for later dedup without complicating organizing. Support a follow-on **cleanup UI** where user picks accounts to **delete**, **update address**, or **unsubscribe** (actual browser cleanup bot is a separate later project, always with per-account confirmation). |
| **YouTube Saved Videos** | ~500 saved videos across existing playlists/folders. | Better topic organization and playlist curation via Claude Code + Constella MCP + browser/YouTube tools. |
| **Dex PRM + Contacts + LinkedIn + X** | Personal Relationship Management across multiple contact sources. | Organize/label contacts (relationship circles, domains, locations, cadence) and support reversible cross-source person matching via AI agent + Constella MCP. |
| **Gmail** | 20,000–40,000+ emails. | Topic/sender labeling + orthogonal facets (OTP, receipt, newsletter, action: move newsletter to another email, unsubscribe, delete accounts found via email). |
| **Obsidian Vault** | ~1,176 notes (`SreePersonalNotes`). | Reference for personal taxonomy style + future organizing target (life-area tree + status/project facets; protect sensitive/journal notes). |
| **FileVyasa (Local Files & Photos)** | Local desktop app (`~/Downloads`, `~/Harddisk folder`, photos). | Strict single physical folder destination + orthogonal facets (people, document type). Treat cohesive code repos/folders as atomic units. Offline/local model support. |
| **Generic / Publishable PyPI & MCP** | External users (e.g., customer support tickets, arbitrary CSV/JSONL corpora). | Keep Constella 100% domain-agnostic, publishable to PyPI, with optional standalone MCP server and Markdown Playbooks outside core. |

---

## 5. `smriti-memory` — Personal Digital Brain Vision

- **Standalone Cross-App Memory (`smriti-memory`):** Not tied to Constella; reusable by Kosha, FileVyasa, Obsidian, Gmail, Claude Code, Codex, and future personal tools.
- **What it captures:** High-level, non-obvious personal context — identity, goals, active projects, interests, organizing rules, and key entities/relations (family like wife Aishwarya & mother, friends, places, organizations, accounts). Avoid storing noisy low-level details.
- **Temporal belief updates (Supersede, Never Union):** When preferences or facts change over time (e.g., non-vegetarian → vegetarian; past cities vs. current Bay Area), the old fact must be superseded (moved to history) rather than unioned with the new one, so downstream labels reflect current reality.
- **Human-editable & simple:** Plain Markdown files with clean paths the user can open directly in a text editor/Obsidian; human-written `## Notes` must never be overwritten by tools.
- **Future Digital Brain Expansion (Deferred Phase):** Deep integration with Dex PRM, Contacts, Google Calendar (high-level non-obvious recurring themes & attendees), Apple Photos (`osxphotos`), and optional local-only face recognition (e.g., recognizing Aishwarya, Mom, key friends to sort local photos in FileVyasa — strictly local, outside git, privacy-hardened).
