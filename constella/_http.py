"""Whether asking a paid API again can help. Shared by the decision client and ``describe``."""

import httpx

RETRY_STATUS = {425, 429, 500, 502, 503, 504, 529}  # too early (Fastino), rate limit, overload and server errors
# OpenAI answers 429 for these too, as the error's type or its code. They last until someone adds credit or raises a limit.
OUT_OF_MONEY = {"insufficient_quota", "credit_balance_exhausted", "project_spend_limit_exceeded", "organization_spend_limit_exceeded"}


def worth_retrying(response: httpx.Response) -> bool:
    if response.status_code not in RETRY_STATUS:
        return False
    try:
        error = response.json()["error"]
        return not OUT_OF_MONEY & {str(error.get("type")), str(error.get("code"))}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):  # says nothing about money
        return True
