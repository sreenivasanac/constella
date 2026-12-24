# Locked User Decisions & Provenance Log

> **Purpose:** Authoritative record of every explicit decision made by the user across prompts, Q&A rounds, and Plannotator reviews. Revisit only if the user explicitly changes direction.

---

## 1. Taxonomy & Data Model Decisions

| ID | Topic | Locked Decision | Source |
|---|---|---|---|
| **LD-01** | **Categories vs. Facets** | **Separate hierarchical categories and flat 1-level orthogonal facets** across both Constella and Kosha. Unified only internally when sent to a decision scorer. | Run 48 Q1, Run 58 A1, Run 63 Q1 |
| **LD-02** | **Single Tree + N Flat Facets** | **1 category tree + N flat (1-level) facets** per workspace (extensible later only if a concrete future domain requires multiple trees). | Run 48 Q1 |
| **LD-03** | **No Multi-Parent DAG** | Strict single-parent tree (no multi-parent DAG on categories); an item itself may belong to multiple branches inside the single tree where appropriate. | `v5` C5 |
| **LD-04** | **Per-Item Category Placement Cap** | Configurable per workspace/host: **Kosha = max 2** (primary + optional secondary inside the single tree); **1Password = 1** (so each account appears once in the cleanup UI; open to 2–3 only if data demands); **FileVyasa = 1** (physical folder). | `v10` C7, Run 58 A2 |
| **LD-05** | **Tree Depth** | **No hard depth cap.** Default soft guidance of 2–3 levels, with **depth 4 allowed** whenever folder cohesion and user intent justify it (removed "only" and "huge" restrictions). | Run 8, `v9` C1–C2, `v5` C3 |
| **LD-06** | **Required Descriptions** | Every folder/category, facet, and facet value must have a **1-line description**. Drop the confusing "empty description = skip scoring" shortcut in favor of explicit control. | `v5` C4, `v5` C6 |
| **LD-07** | **Kosha Primary Root Axis** | **Enduring topic domains** as root branches (`AI`, `Software Engineering`, `Design`, `Career`, `India`, `Life`, etc.); active projects live as orthogonal sparse **project facet** labels (most bookmarks are general). | Run 26 A2, `v10` C1 |
| **LD-08** | **Workflow Actions Modeling** | Model cleanup/workflow actions (delete account, update address, unsubscribe, escalate) as a **standard facet** rather than a separate execution-state concept inside Constella core. | Run 48 Q2 |
| **LD-09** | **No Hardcoded Assignment Presets** | **Cut all hardcoded assignment policy presets** and rigid mandatory pipelines from Constella core. Expose parameterized primitives + Markdown Playbooks/Guidelines; hosts and agents compose their own strategies dynamically. | `v5` C10, `v5` C11, Run 61 |
| **LD-10** | **Symmetric CRUD Interfaces** | Expose clean functions/APIs/MCP tools to create, update, rename, describe, move, merge, and delete both categories and facets/facet values. | `v5` C7 |
| **LD-11** | **Human Rejection Semantics** | Removing an item from a category blocks **only that exact category** by default (allowing more specific children), paired with an explicit *"Block whole branch"* option. Durable human pins/rejections must survive re-runs. | Run 58 A3 |
| **LD-12** | **Low-Substance & Low-Confidence Items** | Route both low-substance posts and low-confidence items to **Uncategorized** for human review rather than forcing suboptimal labels. | Run 26 A3, Original Prompt §2 & §4.5 |

---

## 2. Architecture, Integration & Driver Decisions

| ID | Topic | Locked Decision | Source |
|---|---|---|---|
| **LD-13** | **In-Process Hosts + Standalone `constella-mcp`** | **Kosha** and **FileVyasa** integrate Constella **in-process** (no HTTP pull/push sync or duplicate local mirror for Kosha). Standalone **`constella-mcp`** (with a local workspace) serves corpora without their own app DB (YouTube, 1Password, Dex PRM, Obsidian, Gmail, arbitrary CSV/JSONL). | Run 51, Run 63 Q2 |
| **LD-14** | **v1 Agent Driver & Harness Seam** | v1 uses **External Agents via MCP** (Claude Code / T3 Code / Codex / Antigravity) + Kosha Web UI for browsing/previewing/promoting. Preserve a clean seam for a future in-app LLM loop or local subscription Harness. | Run 63 Q3, `v13` C10 |
| **LD-15** | **Continuous Mid-Run Q&A Behavior** | Agents may ask clarifying questions with options + samples at any time. Default: **park ambiguous items in a waiting set and continue organizing unrelated areas**, pausing only before high-impact moves (approving the top-level tree or promoting). | `v5` C2, Run 63 Q4 |
| **LD-16** | **Generic 8-Tool `constella-mcp` + RO SQL Escape Hatch** | Keep `constella-mcp` 100% source-agnostic with typed primitives + a **temporary read-only SQL escape hatch** (isolated from private metadata) whose query patterns are logged so recurring queries graduate into typed primitives and raw SQL is gradually phased out. Source workflows live in Markdown Playbooks/Skills + minimal security-only helpers where Claude Code lacks direct MCP access. | Run 63 Q6 |
| **LD-17** | **Link Metadata Fetcher Ownership** | Lightweight deterministic HTML/DOM link-metadata fetching (no browser needed) lives inside **Constella** as an isolated module (never imported by pure core), while each host owns URL policy. | `v10` C5, Run 58 A2 |
| **LD-18** | **Kosha Day-2 Ingest & Trial Preview** | Auto-classify new bookmarks on ingest inside Kosha (Day-2), and allow browsing unpromoted trial runs in Kosha's Web UI before confirming promotion with instant rollback. | Run 51 |
| **LD-19** | **No Legacy Kosha Tag Migration** | Old AI-generated Kosha tags are throwaway; take a lightweight backup only if easy, and do not invest in restore verification or legacy tag migration. | `v13` C14 |

---

## 3. `smriti-memory`, Privacy & Scope Sequencing Decisions

| ID | Topic | Locked Decision | Source |
|---|---|---|---|
| **LD-20** | **Standalone `smriti-memory` Built Now** | Build standalone `~/SoftwareProjects/smriti-memory` alongside Constella v1. **Code repo: Public** (code/templates only); **personal data strictly local** at `~/.local/share/smriti-memory/` (outside iCloud/Obsidian, never hosted). | Run 8, Run 26 A4, Run 55 A4, `v10` C11, Run 63 Q5 |
| **LD-21** | **Local MCP Memory Access First (Defer Remote Sync)** | Because organizing runs via MCP from Claude Code / T3 Code locally, access `smriti-memory` locally and return Markdown file paths for editor UX. **Defer remote memory profile sync** to later (TBD). | `v13` C10, `v13` C13 |
| **LD-22** | **Primary Profile Seed** | **Workona & Obsidian folder names** are the main seed (plus `Organizing Information.md` and `AI Project Ideas.md`). Calendar (3 yrs, high-level non-obvious themes + attendees only) & 1Password accounts come in later phases. | Run 22, `v10` C3, `v10` C12, Run 55 A4 |
| **LD-23** | **1Password, Gmail & Photos Privacy Boundaries** | **1Password:** Never move items between vaults; never send free-text Notes to cloud AI; never overwrite existing tags; keep usernames and multi-account dedup variants (`email1+pw1`, etc.) strictly local. **Gmail:** Allow `gmail.readonly` in Phase 3 for sign-up search. **Photos:** Apple Photos (`osxphotos`) + local non-commercial `InsightFace` acceptable for personal Phase 4 / FileVyasa use (strictly outside git, restricted permissions). | `v10` C6, `v5` C14, Run 55 A4, Run 58 A3 |
| **LD-24** | **Build & Pilot Order** | Build Constella core + `smriti-memory` MVP → upgrade **Kosha** & run full **~8k Kosha bookmark pass** first → Kosha Day-2 ingest → standalone `constella-mcp`, Playbooks & YouTube / 1Password / Dex PRM pilots → PyPI publish, FileVyasa, and follow-on bots (Account Cleanup, Gmail Management, Digital Brain). | Run 63 Q7, `v10` C8 |
| **LD-25** | **Evaluation Approach** | Skip hand-labeling a 50–60 item ground-truth set; rely on blind cross-model evaluation (Gemini Neon) + user eyeballing disagreements and preview UI. | Original Prompt §3, Run 26 A5, Run 55 A5 |

---

## 4. Final Pre-Build Review Decisions (`v13` → `v14`)

| ID | Topic | Locked Decision | Source |
|---|---|---|---|
| **LD-26** | **Parent-Node Placement** | **Allow parent-node item placement by default** (broad items land on parent via deepest-node-wins; specific parent nodes may opt out explicitly as pure containers). | `v13` Q1 / A1 (`V13-C1`) |
| **LD-27** | **Kosha Q&A Inbox Kept; Remote Profile Sync Deferred** | **Defer remote memory profile sync to later** (local Claude Code / T3 Code accesses `smriti-memory` directly and returns Markdown file paths for editor UX), while **building the clarifying questions inbox inside Kosha's Web UI** in v1. | `v13` Q2 / A2 (`V13-C10`, `V13-C13`) |
| **LD-28** | **System-1 `Choice` + `gemini-decision-2` Benchmark** | Support native multi-option **Choice** (with an explicit `"Uncategorized / None of the above"` abstention option) and **`gemini-decision-2`** alongside **Fastino GLiDE**, then run a `<$0.50` head-to-head benchmark on 250 real Kosha items before locking the full-run default. | `v13` Q3 / A3 (`V13-C4`, `V13-C12`) |
| **LD-29** | **`Miscellaneous` as Folder; `Uncategorized` as Derived State** | **`Miscellaneous`** is an optional normal leaf folder in the category tree (not a core state). **`Uncategorized`** is a derived state (distinguishing never-evaluated from evaluated-with-no-match), surfaced as a virtual sidebar bucket in the UI and as the synthetic abstention option in System-1 Choice prompts. | `v13` Q4 / A4 (`V13-C11`, `V13-C12`) |
| **LD-30** | **Local Visual Trace Viewer Before Live Run** | Build structured run tracing and a local self-contained `trace.html` visual viewer **before** the live Kosha organizing pass (supporting live/post-run inspection and Gemini Neon quality evaluation). | `v13` Q5 / A5 (`v9` C6) |

---

## 5. Decisions After Phase 1A

| ID | Topic | Locked Decision | Source |
|---|---|---|---|
| **LD-31** | **Leiden as the Sole Grouping Algorithm** | `constella.core.group()` uses **Leiden** (`leidenalg` + `igraph`, on an undirected cosine k-NN graph with 15 neighbours). **`MiniBatchKMeans` is removed**, with no option to switch back. Reason: 14 niche topics against 1 and leave-out stability of 0.67 against 0.39 at about 120 groups, with exact repeats across processes. Consequences: `group()` output no longer matches tag `v0.2.0`; `k` and `max_groups` are **targets, not strict limits**; `leidenalg` and `igraph` are GPL and are **accepted as required dependencies** of the MIT-licensed package. | `agentic_development_docs/experiments/phase1a_clustering_bakeoff.md`, owner's decision of 2026-12-23 |
