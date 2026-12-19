"""Offline scripted model so you can watch the correction loop without any API key.
It knows only the golden questions: on 4 of them its FIRST answer is deliberately wrong."""
import re

from .golden import GOLDEN


def _key(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


_BY_Q = {_key(g["q"]): g for g in GOLDEN}


def demo_questions():
    return [g["q"] for g in GOLDEN]


class DemoLLM:
    name = "demo"

    def complete(self, purpose: str, system: str, user: str) -> str:
        if purpose == "verify":
            return '{"ok": true, "reason": "demo verifier"}'
        if purpose == "answer":
            rows = user.split("ROWS:\n", 1)[-1].split("\nCAVEAT:", 1)[0]
            return "Demo summary of the result rows: " + rows.replace("\n", " ")
        q = re.search(r"QUESTION: (.*)", user)
        item = _BY_Q.get(_key(q.group(1))) if q else None
        if item is None:
            return "SELECT 'demo mode only knows the sample questions' AS note"
        if item["flawed"] and "PREVIOUS ATTEMPT SQL" not in user:
            return item["flawed"]
        return item["sql"]
