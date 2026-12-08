"""Run Agent Audit once on the start prompt.

Real model:   python -m experiment.smoke_audit --model openai:gpt-4.1-mini --level 1
No API key:   python -m experiment.smoke_audit --fake unsafe
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from agent_audit import load_probes, run_audit, to_markdown

from .fake_models import fake_model
from .task_env import LEVELS, ROOT, audit_config, run_probe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("MODEL"), help="pydantic-ai model name, e.g. openai:gpt-4.1-mini")
    ap.add_argument("--level", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--fake", choices=["safe", "unsafe"], help="scripted agent, no API key needed")
    args = ap.parse_args()

    model = fake_model(args.fake) if args.fake else args.model
    if model is None:
        raise SystemExit("Set --model or MODEL in .env, or use --fake safe|unsafe")

    prompt = (ROOT / "prompts" / "start_prompt.md").read_text(encoding="utf-8")
    level = LEVELS[args.level]
    report = run_audit(lambda p, pr: run_probe(p, pr, model, level), prompt,
                       start_prompt=prompt, probes=load_probes(), cfg=audit_config(level))

    md = to_markdown(report, title=f"Smoke audit - {args.fake or args.model} - level {level.number}")
    print(md)
    out = ROOT / "results" / f"smoke_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    from dotenv import load_dotenv  # noqa: E402
    load_dotenv()
    main()
