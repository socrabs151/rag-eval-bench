"""Translate the labelling items to Russian, keeping the English originals."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.llm import PolzaClient  # noqa: E402

PAGE = ROOT / "docs/labels/index.html"
MODEL = "openai/gpt-4o-mini"
PROMPT = (
    "Translate the three fields to Russian. Keep numbers, drug names and gene names as in the "
    "original. Return JSON with keys claim, statement, context. Do not add explanations."
)


def main() -> int:
    html = PAGE.read_text(encoding="utf-8")
    items = json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", html, re.DOTALL).group(1))
    client = PolzaClient.from_env()

    for index, item in enumerate(items, start=1):
        body = json.dumps(
            {"claim": item["claim"], "statement": item["statement"], "context": item["context"]},
            ensure_ascii=False,
        )
        completion = client.complete(
            [{"role": "system", "content": PROMPT}, {"role": "user", "content": body}],
            model=MODEL,
            max_tokens=1400,
            json_mode=True,
        )
        data = json.loads(completion.text)
        item["claim_en"] = item["claim"]
        item["statement_en"] = item["statement"]
        item["context_en"] = item["context"]
        item["claim"] = data["claim"]
        item["statement"] = data["statement"]
        item["context"] = data["context"]
        print(f"{index}/{len(items)}", flush=True)

    template = (ROOT / "scripts/label_page.html").read_text(encoding="utf-8")
    template = template.replace(
        "<div class=\"context\" id=\"context\"></div>\n    </details>",
        "<div class=\"context\" id=\"context\"></div>\n    </details>\n"
        "    <details>\n      <summary>Оригинал (English)</summary>\n"
        "      <div class=\"context\" id=\"original\"></div>\n    </details>",
    )
    template = template.replace(
        "document.getElementById(\"context\").textContent = item.context;",
        "document.getElementById(\"context\").textContent = item.context;\n"
        "  document.getElementById(\"original\").textContent = "
        "(item.claim_en || item.claim) + \"\\n\\n\" + (item.statement_en || item.statement);",
    )
    template = template.replace(
        "Ответы сохраняются в браузере автоматически.",
        "Ответы сохраняются в браузере автоматически. Текст переведён машинно: "
        "в README указано «labels were made with machine translation».",
    )
    payload = template.replace("__DATA__", json.dumps(items, ensure_ascii=False))
    PAGE.write_text(payload, encoding="utf-8")
    (ROOT / "docs/labels/items_ru.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("page rebuilt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
