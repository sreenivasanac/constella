"""Command line: the library over a JSONL file of {id, text, title?, meta?, sensitive?} and a workspace folder.

    constella embed items.jsonl -w ws              # or: --vectors precomputed.npy
    constella overview -w ws                       # groups with counts, terms and samples
    constella apply-taxonomy taxonomy.json -w ws
    constella score -w ws
    constella export -w ws -o labelled.jsonl
    constella trace --list -w ws                   # then: constella trace RUN -w ws

Workspace files: items.jsonl, vectors.npy, config.json, taxonomy.json, criterion_vectors.npy, answers.sqlite,
assignments.jsonl, and one folder per scoring run under runs/.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import shutil
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from constella.core import Category, CategoryTree, Facet, FacetValue, Item, Taxonomy, assign, cards, diagnose, drill, group, lint, render_cards, scoring_text, shortlist, shortlist_criteria
from constella.core.assign import ACCEPT
from constella.core.discover import CARDS_MAX_TOKENS
from constella.providers import DiskCache, Jev, JevError, estimate_items, score_items
from constella.providers.jev import DEFAULT_PROVIDER, PROVIDERS
from constella.trace import RunTrace, list_runs, serve
from constella.trace.server import DEFAULT_PORT

# provider -> (endpoint, key variable, default model). Both speak the OpenAI embeddings format.
EMBED_PROVIDERS = {
    "openai": ("https://api.openai.com/v1/embeddings", "OPENAI_API_KEY", "text-embedding-3-small"),
    "voyage": ("https://api.voyageai.com/v1/embeddings", "VOYAGE_API_KEY", "voyage-4-lite"),
}
EMBED_BATCH = 100
OVERVIEW_FIELDS = ("author", "domain")  # metadata counted on each card when the items have it
MAX_USD = 0.50  # `score` refuses to spend more than this without --max-usd
RUNS = "runs"


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_items(path) -> list[Item]:
    items = [Item(str(r["id"]), r.get("text") or "", title=r.get("title"), entity_key=r.get("entity_key"),
                  meta=r.get("meta") or r.get("metadata") or {}, sensitive=bool(r.get("sensitive"))) for r in read_jsonl(path)]
    if len({i.id for i in items}) != len(items):
        sys.exit(f"item ids must be unique in {path}")
    return items


def read_taxonomy(path) -> Taxonomy:
    """{"categories": [...], "facets": [{..., "values": [...]}], "max_categories": 3}, with the field names of ``constella.core``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        facets = [Facet(**f | {"values": tuple(FacetValue(**{"facet_stable_id": f["stable_id"]} | v) for v in f.get("values", ()))}) for f in data.get("facets", ())]
        limit = {"max_categories": data["max_categories"]} if "max_categories" in data else {}
        return Taxonomy(CategoryTree(tuple(Category(**c) for c in data.get("categories", ())), **limit), tuple(facets))
    except (TypeError, KeyError, ValueError) as ex:
        sys.exit(f"{path}: {ex}")


def embed_texts(texts: list[str], provider: str, model: str) -> np.ndarray:
    """Embed texts through an OpenAI-compatible endpoint, EMBED_BATCH at a time."""
    url, key_env, _ = EMBED_PROVIDERS[provider]
    key = os.environ.get(key_env)
    if not key:
        sys.exit(f"{key_env} is not set")
    rows = []
    with httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=120, transport=httpx.HTTPTransport(retries=3)) as client:
        for start in range(0, len(texts), EMBED_BATCH):
            batch = [t or " " for t in texts[start : start + EMBED_BATCH]]
            r = client.post(url, json={"model": model, "input": batch})
            r.raise_for_status()
            rows += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
    return np.asarray(rows, dtype=np.float32)


def load(ws: Path) -> tuple[list[Item], np.ndarray]:
    items, vectors = read_items(ws / "items.jsonl"), np.load(ws / "vectors.npy")
    if len(items) != len(vectors):
        sys.exit(f"{len(items)} items but {len(vectors)} vectors in {ws}")
    return items, vectors


def load_taxonomy(ws: Path) -> tuple[Taxonomy, np.ndarray] | tuple[None, None]:
    if not (ws / "taxonomy.json").exists():
        return None, None
    if not (ws / "criterion_vectors.npy").exists():
        sys.exit("the items were embedded again since the categories were: run apply-taxonomy again")
    return read_taxonomy(ws / "taxonomy.json"), np.load(ws / "criterion_vectors.npy")


def cmd_embed(args):
    ws = Path(args.workspace)
    items = read_items(args.items)
    model = args.model or EMBED_PROVIDERS[args.provider][2]
    if args.vectors:
        vectors = np.load(args.vectors).astype(np.float32)
        if len(vectors) != len(items):
            sys.exit(f"{len(items)} items but {len(vectors)} rows in {args.vectors}")
    else:
        private = sum(i.sensitive for i in items)
        if private:
            sys.exit(f"{private} items are marked sensitive and would be sent to {args.provider}; pass --vectors made on this computer")
        vectors = embed_texts([scoring_text(i) for i in items], args.provider, model)
    ws.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.items, ws / "items.jsonl")
    (ws / "criterion_vectors.npy").unlink(missing_ok=True)  # may come from another model, whose numbers mean nothing beside these
    np.save(ws / "vectors.npy", vectors)
    # category descriptions must later be embedded with the same model as the items
    (ws / "config.json").write_text(json.dumps({"provider": args.provider, "model": model}))
    print(f"{len(items)} items, vectors {vectors.shape} -> {ws}")


def cmd_overview(args):
    ws = Path(args.workspace)
    items, vectors = load(ws)
    taxonomy, criterion_vectors = load_taxonomy(ws)
    if args.pending:
        if not (ws / "assignments.jsonl").exists():
            sys.exit("nothing is scored yet: run score first")
        placed = {r["item_id"] for r in read_jsonl(ws / "assignments.jsonl") if r["categories"]}
        keep = [n for n, i in enumerate(items) if i.id not in placed]
        items, vectors = [items[n] for n in keep], vectors[keep]
    if args.group:
        try:
            members = set(drill(vectors, [i.id for i in items], args.group).ids)
        except ValueError as ex:
            sys.exit(str(ex))
        keep = [n for n, i in enumerate(items) if i.id in members]
        items, vectors = [items[n] for n in keep], vectors[keep]
    shown = cards(items, group(vectors, [i.id for i in items]), fields=args.fields, criteria=taxonomy.to_criteria() if taxonomy else (), criterion_vectors=criterion_vectors)
    print(render_cards(shown, max_tokens=args.max_tokens, prefix=f"{args.group}." if args.group else ""))


def cmd_apply_taxonomy(args):
    ws = Path(args.workspace)
    taxonomy = read_taxonomy(args.taxonomy)
    criteria = taxonomy.to_criteria()
    if not criteria:
        sys.exit(f"{args.taxonomy} has no category or facet value that may hold items")
    _, vectors = load(ws)
    if args.vectors:
        criterion_vectors = np.load(args.vectors).astype(np.float32)
    else:
        config = json.loads((ws / "config.json").read_text())
        criterion_vectors = embed_texts([f"{c.path_or_slug}: {c.description}" for c in criteria], config["provider"], config["model"])
    if criterion_vectors.shape != (len(criteria), vectors.shape[1]):
        sys.exit(f"expected {len(criteria)} vectors of {vectors.shape[1]} numbers, one per category and then per facet value, but got {criterion_vectors.shape}")
    shutil.copyfile(args.taxonomy, ws / "taxonomy.json")
    np.save(ws / "criterion_vectors.npy", criterion_vectors)
    rows = [n for n, c in enumerate(criteria) if c.kind == "category"]
    sizes = np.bincount(shortlist(vectors, criterion_vectors[rows], 1)[:, 0], minlength=len(rows)) if rows else []
    for n, size in zip(rows, sizes):
        print(f"{criteria[n].target_stable_id}  {criteria[n].path_or_slug}  nearest_items={size}")
    for w in lint(taxonomy):
        print(f"warning  {w.path_or_slug}: {w.message}")


def cmd_score(args):
    ws = Path(args.workspace)
    items, vectors = load(ws)
    taxonomy, criterion_vectors = load_taxonomy(ws)
    if not taxonomy:
        sys.exit("no categories yet: run apply-taxonomy first")
    if args.sample:  # a trial on random items; nothing is written to assignments.jsonl
        rows = sorted(random.Random(args.seed).sample(range(len(items)), min(args.sample, len(items))))
        items, vectors = [items[i] for i in rows], vectors[rows]
    criteria = taxonomy.to_criteria()
    cache = DiskCache(ws / "answers.sqlite")
    run_id = f"score-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    public = [i.id for i in items if not i.sensitive]  # a trace names no sensitive item
    try:
        client = Jev(provider=args.decider)
        near = shortlist_criteria([i.id for i in items], vectors, criteria, criterion_vectors)
        expected = estimate_items(client, items, taxonomy, shortlist=near, kind=args.kind, cache=cache)
        if expected.usd > args.max_usd:
            sys.exit(f"estimated ${expected.usd:.2f} for {expected.asked} questions; pass --max-usd to allow it")
        with RunTrace(ws / RUNS, run_id) as trace:
            trace.step("shortlist", "Pick the nearest categories for each item, so only those are asked about",
                       counts={"items_in": len(items), "criteria": len(criteria), "questions": sum(map(len, near.values()))})
            with trace.running("score", args.reason, params={"provider": client.provider, "model": client.model, "kind": args.kind, "max_usd": args.max_usd, "sample": bool(args.sample)}) as step:
                step.item_ids = public
                step.counts = {"items_in": len(items)}
                run = score_items(client, items, taxonomy, shortlist=near, kind=args.kind, cache=cache, max_usd=args.max_usd)
                step.spend = run.spend
                step.counts |= {"items_out": len(run.classification_hashes), "withheld": len(run.withheld_ids), "unanswered": len(run.failed_ids)}
            assignments = assign(run.scores, taxonomy, accept=args.accept, facet_accept=args.accept, choice_selections=run.choice_selections, classification_hashes=run.classification_hashes)
            found = diagnose(assignments, taxonomy)
            trace.step("assign", "Accept the answers at or above the cut-off", params={"accept": args.accept}, counts={"items_in": len(items), "items_out": found["dispositions"]["placed"], **found["dispositions"]})
    except JevError as ex:
        sys.exit(str(ex))
    finally:
        cache.close()
    if not args.sample:
        write_jsonl(ws / "assignments.jsonl", [asdict(a) | {"disposition": a.derived_disposition} for a in assignments.values()])
    path = taxonomy.path_or_slug
    print(f"items={len(items)} " + " ".join(f"{k}={n}" for k, n in found["dispositions"].items()) + f" doubtful={found['doubtful']}" + (" (sample, not saved)" if args.sample else ""))
    hints = found["hints"]
    print("by category:", ", ".join(f"{path(sid)}={n}" for sid, n in sorted(hints["sizes"].items(), key=lambda x: -x[1])[:15] if n) or "none")
    if any(found["facet_values"].values()):
        print("by facet:", ", ".join(f"{path(sid)}={n}" for sid, n in sorted(found["facet_values"].items(), key=lambda x: -x[1])[:15] if n))
    for name, line in (("empty", [path(s) for s in hints["empty"]]), ("broad", [f"{path(s)} {share:.0%}" for s, share in hints["broad"]]),
                       ("overlap", [f"{path(a)} and {path(b)} share {n}" for a, b, n, _ in hints["overlap"]]),
                       ("just missed", [f"{path(s)} {n}" for s, n in found["near_misses"][:5]])):
        if line:
            print(f"{name}:", ", ".join(line))
    if run.withheld_ids:
        print(f"{len(run.withheld_ids)} sensitive items were not sent; --decider local would score them")
    if run.failed_ids:
        print(f"{len(run.failed_ids)} items have questions without an answer; run score again to ask only those")
    s = run.spend
    print(f"asked={s.asked} cached={s.cached} requests={s.requests} input_tokens={s.input_tokens} usd={s.usd:.4f}")
    print(f"trace: {(ws / RUNS / run_id / 'trace.html').absolute()}")


def cmd_export(args):
    ws = Path(args.workspace)
    if not (ws / "taxonomy.json").exists() or not (ws / "assignments.jsonl").exists():
        sys.exit("nothing is scored yet: run apply-taxonomy, then score")
    taxonomy = read_taxonomy(ws / "taxonomy.json")
    assigned = {r["item_id"]: r for r in read_jsonl(ws / "assignments.jsonl")}

    def path(stable_id: str) -> str | None:
        live = taxonomy.resolve(stable_id)  # the taxonomy may have changed since the scoring
        return taxonomy.path_or_slug(live) if live else None

    out = []
    for item in read_items(ws / "items.jsonl"):
        a = assigned.get(item.id) or {"categories": [], "facets": {}, "disposition": "unscored"}
        by_role = {role: [p for m in a["categories"] if m["role"] == role and (p := path(m["category_stable_id"]))] for role in ("primary", "secondary", "other")}
        out.append({
            "id": item.id, "title": item.title, "disposition": a["disposition"],
            "primary": next(iter(by_role["primary"]), None),
            "p": next((m["confidence"] for m in a["categories"] if m["role"] == "primary"), None),
            "secondary": next(iter(by_role["secondary"]), None),
            "others": by_role["other"],
            "facets": {slug: [p.split("/", 1)[1] for m in ms if (p := path(m["facet_value_stable_id"]))] for slug, ms in a["facets"].items() if ms},
        })
    if args.output:
        write_jsonl(args.output, out)
        print(f"{len(out)} rows -> {args.output}")
    else:
        for row in out:
            print(json.dumps(row, ensure_ascii=False))


def cmd_render(args):
    from constella.viz import draw_map

    ws = Path(args.workspace)
    items, vectors = load(ws)
    ids = [i.id for i in items]
    try:
        print(draw_map(vectors, ids, group(vectors, ids), args.output or ws / "map.png"))
    except (ImportError, ValueError) as ex:
        sys.exit(str(ex))


def cmd_trace(args):
    root = Path(args.workspace) / RUNS
    if args.list:
        for r in list_runs(root):
            print(f"{r['run_id']}  last={r['last']}  steps={r['steps']}  usd={r['usd']:.4f}  {r['status']}")
        return
    if not args.run:
        sys.exit("name a run, or use --list to see them")
    try:
        serve(root, args.run, args.port)
    except (FileNotFoundError, ValueError, OSError) as ex:
        sys.exit(str(ex))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="constella", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, fn, summary):
        p = sub.add_parser(name, help=summary, description=summary)
        p.add_argument("-w", "--workspace", required=True)
        p.set_defaults(fn=fn)
        return p

    p = command("embed", cmd_embed, "copy items into the workspace and embed them")
    p.add_argument("items")
    p.add_argument("--vectors", help="precomputed .npy, one row per item, instead of calling an embedding API")
    p.add_argument("--provider", choices=EMBED_PROVIDERS, default="openai")
    p.add_argument("--model")

    p = command("overview", cmd_overview, "groups with counts, terms and samples, capped at about 4,000 tokens")
    p.add_argument("--group", help='group a group again: "3", or "3.1" for a third level')
    p.add_argument("--pending", action="store_true", help="only items the last score left without a category")
    p.add_argument("--fields", nargs="*", default=OVERVIEW_FIELDS, help="metadata to count on each card")
    p.add_argument("--max-tokens", type=int, default=CARDS_MAX_TOKENS)

    p = command("apply-taxonomy", cmd_apply_taxonomy, "set the categories and facets from a JSON file, and warn about unclear descriptions")
    p.add_argument("taxonomy")
    p.add_argument("--vectors", help="precomputed .npy, one row per category and then per facet value")

    p = command("score", cmd_score, "ask about each item's nearest categories; only unanswered questions are sent")
    p.add_argument("--reason", default="Check each item against its nearest categories", help="why this run is made; shown in its trace, so keep private details out")
    p.add_argument("--kind", choices=("noul", "choice"), default="noul", help="a yes/no for each category (noul), or one question that picks a category or none (choice)")
    p.add_argument("--sample", type=int, help="score this many random items and save no assignments; it still costs money")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--accept", type=float, default=ACCEPT)
    p.add_argument("--max-usd", type=float, default=MAX_USD)
    p.add_argument("--decider", choices=list(PROVIDERS), default=DEFAULT_PROVIDER, help="decision API to ask")

    p = command("export", cmd_export, "items with their category paths and facet values, one JSON object per line")
    p.add_argument("-o", "--output")

    p = command("render", cmd_render, "a PNG map of the groups; needs the viz extra")
    p.add_argument("-o", "--output")

    p = command("trace", cmd_trace, "watch a scoring run in the browser, on this computer only")
    p.add_argument("run", nargs="?")
    p.add_argument("--list", action="store_true", help="list the runs, latest first")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
