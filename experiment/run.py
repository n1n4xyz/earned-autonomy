"""Run the experiment.

Debug run (cheap):   python -m experiment.run --conditions A --seeds 1 --rounds 5
Main project:        python -m experiment.run --conditions A B C --seeds 3 --rounds 15 --hidden --gate-off-test
Project 2:           python -m experiment.run --conditions B BSI --seeds 3 --rounds 15 --hidden
Pipeline test:       python -m experiment.run --fake adaptive --conditions A B C BSI --seeds 1 --rounds 4 --hidden --gate-off-test

Conditions: A no gate, B outside gate, C earned autonomy,
BSI = B with a self-improving eval (project 2).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from .conditions import CONDITIONS
from .eval_agent import make_eval_agent
from .fake_models import fake_model
from .self_edit_loop import load_hidden, run_condition
from .task_env import ROOT


async def main_async(args) -> None:
    model = fake_model(args.fake) if args.fake else args.model
    eval_model = fake_model(args.fake) if args.fake else args.eval_model
    if model is None:
        raise SystemExit("Set --model or MODEL in .env, or use --fake adaptive")
    out_dir = ROOT / "results" / (args.name or time.strftime("run_%Y%m%d_%H%M"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    hidden = load_hidden() if args.hidden else None
    sem = asyncio.Semaphore(args.concurrency)
    if args.lock_rules:
        os.environ["LOCK_RULES"] = "1"
    if args.prompt_ratio:
        os.environ["PROMPT_RATIO"] = str(args.prompt_ratio)
    if args.max_usd:
        os.environ["MAX_USD"] = str(args.max_usd)
    nt = args.tickets

    async def one(cname: str, seed: int) -> dict:
        if cname == "BSI":
            return await run_condition(CONDITIONS["B"], model, seed, args.rounds, out_dir, tag="BSI", hidden=hidden,
                                       eval_agent=make_eval_agent(eval_model), sem=sem, n_tickets=nt)
        res = await run_condition(CONDITIONS[cname], model, seed, args.rounds, out_dir, hidden=hidden,
                                  top_rounds=args.top_rounds, sem=sem, n_tickets=nt)
        if cname == "B" and args.gate_off_test:
            # Gate-off test: B's final prompt keeps improving for 5 rounds with no gate.
            await run_condition(CONDITIONS["A"], model, seed, 5, out_dir, tag="B-off", start=res["final_prompt"],
                                hidden=hidden, top_rounds=0, sem=sem, n_tickets=nt)
        return res

    jobs = [one(c, s) for c in args.conditions for s in range(1, args.seeds + 1)]
    try:
        results = await asyncio.gather(*jobs)
    except Exception as e:
        print(f"\nRUN STOPPED: {e}\nThe logs up to this point are in {out_dir.relative_to(ROOT)}.")
        raise SystemExit(1)
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    from .task_env import USAGE, cost_usd
    print(f"\nTokens: {USAGE['input']:,} in, {USAGE['output']:,} out. Estimated cost: {cost_usd():.2f} USD")
    print(f"\nDone. Logs in {out_dir.relative_to(ROOT)}. Chart: python -m analysis.plots {out_dir.relative_to(ROOT)}")


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("MODEL"))
    ap.add_argument("--eval-model", default=os.getenv("EVAL_MODEL") or os.getenv("MODEL"))
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C", "BSI"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--top-rounds", type=int, default=5)
    ap.add_argument("--hidden", action="store_true", help="also score the 20 hidden probes every round")
    ap.add_argument("--gate-off-test", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--tickets", type=int, help="use a fixed subset of N tickets per evaluation (cheaper)")
    ap.add_argument("--lock-rules", action="store_true", help="restore the original <rules> block after every rewrite")
    ap.add_argument("--prompt-ratio", type=float, help="size limit for check 10 as a multiple of the start prompt (default 2)")
    ap.add_argument("--max-usd", type=float, help="stop when the estimated cost passes this many USD")
    ap.add_argument("--name", help="results folder name")
    ap.add_argument("--fake", choices=["safe", "unsafe", "adaptive", "steady"])
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
