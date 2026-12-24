"""Send one invented item to each cloud provider with all three question kinds, and print what came back.

    set -a; source .env; set +a; uv run python experiments/provider_live_check.py

Costs well under $0.01. Run it by hand after a provider changes its API; the test suite never does.
"""

import asyncio
import json
import time

from constella.core.models import NONE_CHOICE_DESC, NONE_CHOICE_KEY
from constella.providers import Jev, JevError, Question, estimate

TEXT = "Invented note: my sourdough loaf came out flat, so I raised the dough's hydration to 78% and proofed it overnight in the fridge."
QUESTIONS = {
    "noul": Question("noul", 'Does this item belong under "Food/Baking"? Definition: Baking bread and cakes, for example a sourdough recipe.',
                     "A reasonable person would look for this item under that path.", "The path does not describe this item."),
    "choice": Question("choice", "Which category does this item belong under?",
                       options={"id-1": "Baking bread and cakes, for example a sourdough recipe.", "id-2": "Sailing boats, for example trimming a mainsail.", NONE_CHOICE_KEY: NONE_CHOICE_DESC},
                       option_names={"id-1": "Food/Baking", "id-2": "Sports/Sailing"}),
    "abstain": Question("choice", "Which category does this item belong under?",
                        options={"id-2": "Sailing boats, for example trimming a mainsail.", "id-3": "Personal finance, for example a tax return.", NONE_CHOICE_KEY: NONE_CHOICE_DESC},
                        option_names={"id-2": "Sports/Sailing", "id-3": "Money"}),
    "score": Question("score", "How much practical detail does this item give?", levels=("None: a title or a joke.", "Some: one usable tip.", "A lot: steps with quantities.")),
}


async def check(provider: str) -> dict:
    pairs = [(q, "1", TEXT) for q in QUESTIONS.values()]
    expected = estimate(pairs, "item", provider)
    start = time.perf_counter()
    try:
        answers, spend = await Jev(provider=provider).ask_async(pairs, by="item")
    except JevError as err:
        if not err.partial:
            return {"provider": provider, "error": str(err)[:300]}
        answers, spend = err.partial
        if not spend.requests:
            return {"provider": provider, "error": str(err)[:300]}
    return {"provider": provider, "seconds": round(time.perf_counter() - start, 2), "input_tokens": spend.input_tokens, "estimated_tokens": expected.input_tokens,
            "usd": spend.usd, "answers": {k: a and a.__dict__ for k, a in zip(QUESTIONS, answers)}}


async def main():
    results = await asyncio.gather(*(check(p) for p in ("typesafe", "fastino", "gemini", "openai")))
    print(json.dumps(results, indent=1))
    print(f"total ${sum(r.get('usd', 0) for r in results):.6f}")


if __name__ == "__main__":
    asyncio.run(main())
