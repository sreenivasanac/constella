# Constella

A Python library for organising saved items (bookmarks, posts, email threads, notes) into categories and facets, for people who build agents or apps that hold a few thousand of them. An agent reads a small overview and writes the categories. A cheap decision API then checks each item against its nearest categories, so no large model has to read every item.

1. **Group to select.** Items are cut into about 40 groups by embedding, with Leiden on a graph of nearest neighbours. A card shows each group's size, distinctive terms and a few samples. A group helps you choose items and is never applied as a label.
2. **Write a taxonomy.** Categories form a tree of any depth. An item sits in one of them unless you raise `max_categories`. Facets are flat lists beside it, such as kind or status. Each entry has a one-line description that the scorer reads literally.
3. **Check every label per item.** A [decision API](#decision-apis) returns a probability for each item and candidate. `assign()` turns those, an agent's proposals and a person's decisions into one result. What a person decided always stands.

![The trace page of a run: one row for each step, with its reason, item counts and spend. One step failed and is opened.](docs/screenshots/trace-desktop.png)

<img src="docs/screenshots/trace-phone.png" width="260" alt="The same trace on a phone: two lines for each step.">

## Status

`1.0.0a1`, an alpha. The interface changed completely from 0.2.0 and there is no compatibility layer; pin the `v0.2.0` tag to keep the old one.

- The test suite runs offline. TypeSafe, Fastino and Gemini were each called once with invented text and accepted every question type used here.
- OpenAI's live check failed because the account had no credits. Its request format is tested only against its documentation.
- The local decision provider and Ollama were tested against pretend servers only.
- An MCP server and a workspace database are planned and not in this version.

## Quick start

Python 3.11 or later.

```bash
uv add git+https://github.com/sreenivasanac/constella   # or, inside a clone: uv sync
export TYPESAFE_API_KEY=...                             # to score
export OPENAI_API_KEY=...                               # to embed, unless you bring vectors
```

Items are JSON lines: `{"id": ..., "text": ..., "title": ..., "meta": {...}, "sensitive": false}`. Only `id` and `text` are needed.

```bash
uv run constella embed items.jsonl -w ws                 # or --provider voyage, or --vectors pre.npy
uv run constella overview -w ws                          # cards for the groups, at most about 4,000 tokens
uv run constella overview -w ws --group 3                # group 3 again; --pending for items without a category
uv run constella apply-taxonomy taxonomy.json -w ws      # also warns about descriptions a scorer may misread
uv run constella score -w ws --sample 300                # a paid trial that saves no assignments
uv run constella score -w ws                             # refuses above $0.50 unless --max-usd is raised
uv run constella export -w ws -o labelled.jsonl
uv run constella trace --list -w ws                      # then: constella trace RUN -w ws
uv run constella render -w ws                            # a PNG map; needs `uv sync --extra viz`
```

`taxonomy.json`:

```json
{
  "max_categories": 2,
  "categories": [
    {"stable_id": "ai", "name": "AI", "description": "Artificial intelligence, for example language models.", "scorable": false},
    {"stable_id": "rag", "name": "RAG", "parent_stable_id": "ai", "description": "Retrieval-augmented generation, for example a tutorial on chunking documents."}
  ],
  "facets": [
    {"stable_id": "kind", "slug": "kind", "name": "Kind", "description": "What the item is.",
     "values": [{"stable_id": "repo", "slug": "repo", "name": "Repository", "description": "A code repository, for example a GitHub project."}]}
  ]
}
```

## Library

`group(vectors, ids, k=...)` aims for `k` groups and may return a few more or fewer. It tries several resolutions to get there, which takes about 4 seconds for 8,000 items. With `resolution=` it runs once, in about 1 second.

The host brings the vectors and keeps the results; the core never touches a network or a database.

```python
from constella.core import Category, CategoryTree, Item, Taxonomy, assign, cards, group, render_cards, shortlist_criteria
from constella.providers import DiskCache, Jev, estimate_items, score_items

items = [Item("1", "How to chunk documents for retrieval"), ...]
ids = [i.id for i in items]
vectors = ...                                             # numpy float32, one row per item

print(render_cards(cards(items, group(vectors, ids), fields=("author",))))

taxonomy = Taxonomy(CategoryTree((Category("rag", "RAG", "Retrieval-augmented generation, for example chunking."),)))
criteria = taxonomy.to_criteria()
criterion_vectors = embed([f"{c.path_or_slug}: {c.description}" for c in criteria])    # the model that made `vectors`

near = shortlist_criteria(ids, vectors, criteria, criterion_vectors)
client, cache = Jev(provider="fastino"), DiskCache("answers.sqlite")
estimate_items(client, items, taxonomy, shortlist=near, cache=cache).usd               # sends nothing
run = score_items(client, items, taxonomy, shortlist=near, cache=cache, max_usd=0.50)

result = assign(run.scores, taxonomy, accept=0.8, human_decisions=[],
                choice_selections=run.choice_selections, classification_hashes=run.classification_hashes)
result["1"].categories, result["1"].derived_disposition
```

Scoring again with the same cache sends only new questions: a new category, a rewritten description, a changed item. A different cut-off asks nothing. `score_items_async` is the version for async code.

| Package | What is in it |
|---|---|
| `constella.core` | `group`, `drill`, `cards`, `terms`, `grep`, `semantic`, `similar`, `stats`, `near_dupes`; `Taxonomy` with `add`, `update`, `move`, `split`, `merge`, `delete`; `lint`, `assign`, `diagnose`, `audit_sample` |
| `constella.providers` | `Jev`, `Question`, `ask_cached`, `score_items`, `DiskCache` or any object with `get_many` and `put_many`, async included |
| `constella.enrich` | `fetch_many` (link titles and descriptions), `describe` (one line from a chat model), `annotate`, `with_evidence` |
| `constella.trace` | `RunTrace`, `read_trace`, `list_runs`, `serve` |
| `constella.viz` | `draw_map`, with the `viz` extra |

### Thin items

An item that is only a link says little. `fetch_many(urls)` reads the page's title and description for free. `describe(items, base_url, model, prices)` asks any OpenAI-compatible chat endpoint, Ollama included, for one factual line about each item. It is a dry run until you pass `dry_run=False`, and it stops before `max_usd`.

```python
from constella.enrich import fetch_many, with_evidence

link = (await fetch_many(["https://example.com/post"]))[0]
item = with_evidence(item, [link.evidence_line()])        # kept beside the item's own text, and read by the scorer
```

The fetcher connects only to a public address it has just checked, on every redirect, over https. It reads at most 1 MiB and starts at most one request a second per site. Whether a user's links may be fetched is the host's decision: pass `allow=`.

### Decision APIs

`Jev(provider=...)` and `constella score --decider ...` choose one.

| Provider | Model | Key | $ per 1M input tokens | Overhead (tokens) |
|---|---|---|---|---|
| `typesafe` (default) | `jev-1.14.0` | `TYPESAFE_API_KEY` | 0.042 | 260 per request, 8 per question |
| `fastino` | `fastino/GLiDE` | `FASTINO_API_KEY` | 0.04 | 55 per question |
| `gemini` | `gemini-decision-2` | `GEMINI_API_KEY` | 0.10 | 43 per request, 40 per question |
| `openai` | `gpt-6-luna` | `OPENAI_API_KEY` | 0.10 (cached 0.01) | 5 per request, 145 per question |
| `local` | `hs-decide-1-flash` | none | 0 | |

Overheads were measured on 2026-12-05, Gemini's with its earlier model. On 100 bookmarks that day, 89% of Fastino's labels at the 0.8 cut-off were right and it placed 90% of items; TypeSafe scored 75% and 78%, for about two thirds of the cost per item. Gemini Decision 2 has not been measured on real items, and providers calibrate differently, so check the cut-off before switching.

## Cost

About 1,000 input tokens per item with 8 candidate categories, or $0.04 per 1,000 items on TypeSafe (measured on 719 posts, 2026-11-21, in `agentic_development_docs/measurements_2026-11-21_jev.md`). Later runs with longer text and facets came to $0.19–0.29 per 1,000.

## What it stores and sends

- Item text goes to the embedding, decision and chat APIs you choose, and links go to the sites they point to.
- An item marked `sensitive` is never sent to a service on another computer and never shown in cards or terms.
- Fastino keeps request content by default, and Gemini's free tier may train on it. Use paid keys and check their settings before sending private items.
- A trace holds ids, counts, settings and spend. Links, email addresses and key-like strings are removed from its `reason` texts, but a name or a quotation is not recognised, so keep private details out of a reason. `trace.html` also shows item text if the host passes `snippets`.
- `constella trace` listens on 127.0.0.1 only.

## Repository

```
constella/core        pure functions and values
constella/providers   decision APIs, answer cache, scoring
constella/enrich      link reading and one-line descriptions
constella/trace       run log, trace page, local server
experiments/          scripts behind agentic_development_docs/experiments
tests/                uv run pytest (offline)
```

`uv run ruff check constella tests experiments` and `uv run vulture` look for mistakes and dead code. The browser tests of the trace page are skipped unless you run `uv run --group browser playwright install chromium-headless-shell` and then `uv run --group browser pytest tests/trace/test_page.py`.

The design is in `agentic_development_docs/project_design_plan/design_plan_v14.md`. Leiden was chosen over K-means after a comparison on 7,988 real items, in `agentic_development_docs/experiments/phase1a_clustering_bakeoff.md`.

Nothing is deployed: this is a library.

Constella's own code is under the MIT licence. Two packages it needs for grouping, `leidenalg` and `igraph`, are under the GPL. If you distribute an application that bundles them, the GPL's terms apply to that distribution.
