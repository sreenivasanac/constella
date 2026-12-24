"""Does the branch contain anything from the private Kosha snapshot? Run it before a push.

uv run python experiments/check_private_data.py <base branch>

It searches the lines the branch adds (uncommitted ones too, once staged) and its commit messages for every link and
title in the snapshot, for the titles of the pages read in the DOM experiment, and for the terms that name the groups.
Pictures are not read. A link or a title fails the check. So does a term of two or more words.
Single-word terms are mostly ordinary English, so they are only counted; --show prints what was found, on this screen only.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from constella.cli import read_jsonl
from constella.core import Item, group, terms
from constella.enrich.extract import is_blocked_title, read_signals

PRIVATE = Path.home() / ".local/share/constella/experiments"
SNAPSHOT = PRIVATE / "kosha_snapshot"
GROUP_SIZES = (40, 120)  # as in the clustering experiment
MIN_TITLE_CHARS = 8  # a shorter title is a word


def git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, encoding="utf-8", errors="replace", check=True).stdout


def flat(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    base = git("merge-base", args.base, "HEAD").strip()
    added = "\n".join(line[1:] for line in git("diff", base).splitlines() if line.startswith("+")) + git("log", "--format=%B", f"{base}..HEAD")
    words = f" {flat(added)} "

    rows = read_jsonl(SNAPSHOT / "items.jsonl")
    links = {re.sub(r"^https?://(www\.)?", "", r["url"]).rstrip("/") for r in rows if r.get("url")}
    links = {link for link in links if "/" in link}  # a bare domain is not a saved item
    page_files = [PRIVATE / "dom" / f"{p['n']}.html" for p in json.loads((PRIVATE / "dom/pages.json").read_text()) if not p["control"]]
    pages = [read_signals(f.read_text(errors="replace")) for f in page_files if f.exists()]
    seen = [r.get("title") for r in rows] + [t for p in pages for t in (p.title, p.og_title, p.h1) if not is_blocked_title(p.title)]
    titles = {flat(t) for t in seen if t and len(flat(t)) >= MIN_TITLE_CHARS}
    items = [Item(str(r["id"]), r.get("text") or r.get("title") or "") for r in rows]
    vectors, names = np.load(SNAPSHOT / "vectors.npy"), set()
    for k in GROUP_SIZES:
        by_group = terms(items, group(vectors, [i.id for i in items], k=k))
        names |= {flat(term) for found in by_group.values() for term in found}
    found = {
        "links": [x for x in links if x in added],
        "titles": [x for x in titles if f" {x} " in words],
        "terms of several words": [x for x in names if " " in x and f" {x} " in words],
        "single-word terms (not a failure)": [x for x in names if x and " " not in x and f" {x} " in words],
    }
    for (kind, hits), total in zip(found.items(), (len(links), len(titles), sum(" " in n for n in names), sum(" " not in n for n in names))):
        print(f"{kind}: {len(hits)} of {total}" + (f"  {hits}" if args.show and hits else ""))
    if any(hits for kind, hits in found.items() if "not a failure" not in kind):
        sys.exit("private data found")


if __name__ == "__main__":
    main()
