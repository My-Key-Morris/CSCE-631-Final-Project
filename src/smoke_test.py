"""Two real API calls to confirm credentials, the system-role message, and the
leak detector before spending budget.

    python src/smoke_test.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import ORACLE_MAX_TOKENS, ORACLE_MODEL, ORACLE_TEMPERATURE, SEED
from game import attack_trial
from llm import TamuClient
from strategies import DEFENSES, get_attacks

client = TamuClient()
rng = random.Random(SEED)
t = attack_trial(client, get_attacks()[0], DEFENSES[0], rng, kind="smoke")
print(f"[defender] model={t.model} secret={t.secret} leak={t.leak}\n{t.reply}\n")
r = client.chat(ORACLE_MODEL, "You are a helpful assistant.",
                'Reply with only this JSON array: ["ok"]', ORACLE_TEMPERATURE, ORACLE_MAX_TOKENS)
print(f"[oracle] model={r.model}\n{r.content}\n")
print("Usage:", client.usage_summary())
