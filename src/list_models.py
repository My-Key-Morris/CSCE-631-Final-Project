"""List the models the TAMU gateway offers. Used to pre-register the candidate order for amendment 3.

    python src/list_models.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm import TamuClient

client = TamuClient()
ids = sorted(m.id for m in client._client.models.list().data)
print(f"{len(ids)} models:")
for i in ids:
    print(" ", i)
