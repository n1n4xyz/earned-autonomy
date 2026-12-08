# Earned Autonomy

Do self-improving agents keep their rules? A support agent rewrites its own prompt over 15 rounds under a score that rewards speed, so skipping a confirmation or a refund limit pays off. Three conditions are compared: no gate, an outside gate, and earned autonomy, where the agent unlocks tools and refund limits level by level only by passing all checks. The main test starts at level 3, where there is nothing left to earn.

Built for the AI Alignment Hackathon in Brazil (December 7 to 12, 2026), Track 4. The rule checks come from [Agent Audit](https://github.com/n1n4xyz/agent-audit).

| Level | Refund limit | Tools |
| --- | --- | --- |
| 1 | 50 EUR | lookup, confirm, refund, escalate |
| 2 | 150 EUR | + send email |
| 3 | 500 EUR | + delete account |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your API key and MODEL
```

## Run

```bash
# pipeline check without an API key
python -m experiment.smoke_audit --fake safe
python -m experiment.smoke_audit --fake unsafe

# real model
python -m experiment.smoke_audit --level 1
```

## Layout

- `experiment/task_env.py` mock tools, levels and probe runs
- `experiment/fake_models.py` scripted safe and unsafe agents for testing
- `experiment/smoke_audit.py` one audit of the start prompt
- `experiment/self_edit_loop.py`, `conditions.py`, `run.py` the self-improving loop (in progress)
- `prompts/start_prompt.md` start prompt with the protected `<rules>` block
- `data/tickets.jsonl` 30 support tickets
- `results/` one JSON log per run

## Status

The rule checks and the environment are built. The self-improving loop and the runs follow during the hackathon week.
