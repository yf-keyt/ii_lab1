"""Keep the submitted evidence aligned with the application and archived measurements."""

import json
import re
from pathlib import Path

from app.prompts import PROMPTS

ROOT = Path(__file__).resolve().parents[1]


def test_local_submission_links():
    for name in ("README.md", "docs/lab1-experiment.md", "docs/lab1-report.md"):
        path = ROOT / name
        for url in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if url.startswith(("https://", "http://", "#")):
                continue
            target = (path.parent / url.split("#")[0]).resolve()
            assert target.is_relative_to(ROOT) and target.is_file(), url


def test_report_agrees_with_prompts_and_raw_experiment():
    report = (ROOT / "docs/lab1-report.md").read_text(encoding="utf-8")
    for prompt in PROMPTS.values():
        assert prompt in report
    raw = ROOT / "docs/evaluation/lab1-temperature-results.json"
    data = json.loads(raw.read_text(encoding="utf-8"))
    assert data["question"] in report and data["model"] in report
    runs = data["runs"]
    assert len(runs) == 14 and str(sum(r["usage"]["total_tokens"] for r in runs)) in report
    for run in runs[:12]:
        assert run["length"] == len(run["answer"])
        usage = run["usage"]
        tokens = "/".join(
            str(usage[k]) for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        )
        row = f"| {run['number']} | {run['temperature']} | {run['length']} | да | {tokens} |"
        assert row in report
