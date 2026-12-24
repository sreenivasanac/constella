"""A small invented corpus: 60 items on five topics, with vectors built from topic centres. Nothing here is real."""

import numpy as np

from constella.core.models import Item

TOPICS = {
    "bread": ["sourdough starter hydration", "rye loaf crust", "oven steam baking", "dough proofing overnight"],
    "sailing": ["mainsail trim upwind", "keel boat racing", "anchor chain length", "tacking near harbour"],
    "databases": ["postgres index bloat", "query planner statistics", "write ahead log", "vacuum tuning postgres"],
    "chess": ["rook endgame technique", "sicilian defence opening", "knight outpost middlegame", "bishop pair advantage"],
    "gardens": ["compost heap temperature", "tomato seedlings light", "pruning apple trees", "raised bed soil"],
}


def corpus():
    rng = np.random.default_rng(7)
    items, vectors = [], []
    for t, (topic, phrases) in enumerate(TOPICS.items()):
        for n in range(12):
            items.append(Item(f"{topic}-{n}", f"{phrases[n % 4]} and note {n} about {topic}", title=f"{topic.title()} {n}",
                              meta={"author": f"author{n % 3}", "domain": f"{topic}.example"}))
            vectors.append(np.eye(5, 24)[t] + 0.08 * rng.standard_normal(24))
    items[0] = Item("bread-0", "zanzibar secret recipe", title="Hidden zanzibar", meta={"author": "mallory", "domain": "secret.example"}, sensitive=True)
    return items, np.asarray(vectors, dtype=np.float32)
