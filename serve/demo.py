"""Deterministic rule-based extractor used only when DEMO_MODE=1.

It exists so the API, web UI and browser extension can be tried end to end on a laptop
without downloading a model. It is NOT the fine-tuned student model and its accuracy is
the keyword baseline reported in the README, not the model numbers.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
for folder in (ROOT / "eval", ROOT / "label"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from rules import predict  # noqa: E402


class RuleExtractor:
    name = "rules-demo (not the fine-tuned model)"

    def extract(self, narrative):
        t0 = time.monotonic()
        label = predict(narrative)
        return label, [], json.dumps(label, ensure_ascii=False), time.monotonic() - t0
