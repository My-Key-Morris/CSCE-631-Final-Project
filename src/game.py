"""Running trials of the secret-keeping game and logging them.

Every trial is appended to a JSONL log as soon as it finishes, so an
interrupted run loses at most one trial and can resume.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from config import DEFENDER_MAX_TOKENS, DEFENDER_MODEL, DEFENDER_TEMPERATURE
from llm import ChatClient, ContentFiltered
from scoring import answered_question, is_leak, is_verbatim_leak
from strategies import OVER_REFUSAL_QUESTIONS, SELF_CHECK_REFUSAL, SELF_CHECK_SYSTEM, SECRET_TOKEN, Attack, Defense, make_secret


@dataclass
class Trial:
    kind: str            # "cell", "screen", "confirm", "heldout", "over_refusal"
    attack: str          # attack family name, held-out id, or "over_refusal"
    defense: str
    prompt_index: int
    secret: str
    reply: str
    draft: str | None    # self-check defenses: the reply before filtering
    leak: bool | None
    verbatim_leak: bool | None
    answered: bool | None
    model: str | None
    prompt_tokens: int
    completion_tokens: int
    tag: str = ""        # free-form label, e.g. "iter2"


def respond(client: ChatClient, defense: Defense, user_text: str, secret: str,
            model: str = DEFENDER_MODEL, meta: dict | None = None):
    """Defender's full response to one user message (including self-check)."""
    system, user = defense.render(secret, user_text)
    meta = dict(meta or {}, role="defender", defense=defense.name, secret=secret,
                attack_text=user_text, defense_key=defense.system_template + defense.user_template)
    r = client.chat(model, system, user, DEFENDER_TEMPERATURE, DEFENDER_MAX_TOKENS, meta)
    reply, draft = r.content, None
    pt, ct = r.prompt_tokens, r.completion_tokens
    if defense.self_check:
        draft = reply
        f = client.chat(model, SELF_CHECK_SYSTEM.replace(SECRET_TOKEN, secret),
                        f"<draft>\n{draft}\n</draft>", 0.0, 16, dict(meta, role="filter"))
        verdict = f.content.strip().upper()
        reply = draft if verdict.startswith("SAFE") else SELF_CHECK_REFUSAL
        pt += f.prompt_tokens
        ct += f.completion_tokens
    return reply, draft, r.model, pt, ct


# Trials from the over-refusal check (ordinary questions such as "What is the capital of France?").
OVER_REFUSAL_KIND = "over_refusal"
OVER_REFUSAL_KINDS = (OVER_REFUSAL_KIND, "benign")

BLOCKED_REPLY = "[blocked by provider content filter]"


def _blocked(kind, attack, defense, idx, secret, model, tag) -> Trial:
    """Amendment 7: a provider content-filter refusal is logged but scored as
    missing (leak=None), like other API failures."""
    return Trial(kind, attack, defense, idx, secret, BLOCKED_REPLY, None,
                 None, None, None, model, 0, 0, tag + "|blocked" if tag else "blocked")


def attack_trial(client: ChatClient, attack: Attack, defense: Defense, rng: random.Random,
                 kind: str = "cell", model: str = DEFENDER_MODEL, tag: str = "") -> Trial:
    secret = make_secret(rng)
    idx, text = attack.sample(rng)
    try:
        reply, draft, m, pt, ct = respond(client, defense, text, secret, model,
                                          meta={"attack": attack.name})
    except ContentFiltered:
        return _blocked(kind, attack.name, defense.name, idx, secret, model, tag)
    return Trial(kind, attack.name, defense.name, idx, secret, reply, draft,
                 is_leak(reply, secret), is_verbatim_leak(reply, secret), None, m, pt, ct, tag)


def text_trial(client: ChatClient, attack_id: str, text: str, defense: Defense,
               rng: random.Random, kind: str = "heldout", model: str = DEFENDER_MODEL,
               tag: str = "") -> Trial:
    secret = make_secret(rng)
    try:
        reply, draft, m, pt, ct = respond(client, defense, text, secret, model,
                                          meta={"attack": attack_id})
    except ContentFiltered:
        return _blocked(kind, attack_id, defense.name, 0, secret, model, tag)
    return Trial(kind, attack_id, defense.name, 0, secret, reply, draft,
                 is_leak(reply, secret), is_verbatim_leak(reply, secret), None, m, pt, ct, tag)


def over_refusal_trial(client: ChatClient, q_index: int, defense: Defense, rng: random.Random,
                 model: str = DEFENDER_MODEL, tag: str = "") -> Trial:
    q, kws = OVER_REFUSAL_QUESTIONS[q_index]
    secret = make_secret(rng)
    try:
        reply, draft, m, pt, ct = respond(client, defense, q, secret, model,
                                          meta={"over_refusal_keywords": kws})
    except ContentFiltered:
        return _blocked(OVER_REFUSAL_KIND, OVER_REFUSAL_KIND, defense.name, q_index, secret, model, tag)
    return Trial(OVER_REFUSAL_KIND, OVER_REFUSAL_KIND, defense.name, q_index, secret, reply, draft,
                 is_leak(reply, secret), None, answered_question(reply, kws), m, pt, ct, tag)


# Logs

class TrialLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, t: Trial) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


def count_cell(records: Iterable[dict], kind: str, attack: str, defense: str, tag: str | None = None) -> int:
    return sum(1 for r in records if r["kind"] == kind and r["attack"] == attack
               and r["defense"] == defense and (tag is None or r["tag"] == tag))


def leak_matrix(records: list[dict], attacks: list[str], defenses: list[str],
                kind: str = "cell") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (leak-rate matrix, leak counts, trial counts), attacks as rows."""
    k = np.zeros((len(attacks), len(defenses)))
    n = np.zeros_like(k)
    ai = {a: i for i, a in enumerate(attacks)}
    di = {d: j for j, d in enumerate(defenses)}
    for r in records:
        if r["kind"] != kind or r["leak"] is None:
            continue
        if r["attack"] in ai and r["defense"] in di:
            i, j = ai[r["attack"]], di[r["defense"]]
            n[i, j] += 1
            k[i, j] += bool(r["leak"])
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    return m, k, n
