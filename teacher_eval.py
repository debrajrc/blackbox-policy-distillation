"""
teacher_eval.py — reference values for the tables: the recurrent teacher and the uniform random policy,
N rollouts of H steps per task (default 10,000 x 400), on the same initial states.

  venv/bin/python teacher_eval.py --task combo_k3 [--n 10000 --H 400 --seed 0] > logs/teacher_eval/combo_k3.log

Tasks: tmaze, combo_k2, combo_k3, combo_k4, evidence, evidence_b0.15, evidence_b0.08, thermostat, roomba_bumper,
lightdark (the keys of exhibit_data).  combo_kK / evidence_bB set COMBO_BITS / EV_BETA before the env is imported.
The teacher is the one every certify run distils: <spec model>_s0 (else <spec model>), deterministic actions.

Log lines (read by exhibit_data.teacher_refs and make_prob_tables):
  TEACHER_EVAL task= who=teacher|uniform n= H= gamma= mean= sd= se=      discounted return over H steps
  TEACHER_MC   task= who= event=reach radius= within=200|H p= n=        Roomba / Light-Dark event frequencies
within=200 matches the students' simulated rates (P_sim, 200-step rollouts); within=H is the full rollout.
"""
import argparse, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--H", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--window", type=int, default=200, help="also report event rates within this many steps")
args = ap.parse_args()

env_name = args.task
if args.task.startswith("combo_k"):
    os.environ["COMBO_BITS"] = args.task[len("combo_k"):]; env_name = "combo"
elif args.task.startswith("evidence_b"):
    os.environ["EV_BETA"] = args.task[len("evidence_b"):]; env_name = "evidence"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
torch.set_num_threads(1)
from sb3_contrib import RecurrentPPO
from bench_specs import SPECS
from pipeline_bench import _mk_env, _event_flags

spec, M, base, _H = SPECS[env_name]
Env = M.__dict__[[k for k in M.__dict__ if k.endswith("Env")][0]]
model_name = next((c for c in (f"{base}_s0", base) if os.path.exists(c + ".zip")), None)
if model_name is None:
    sys.exit(f"!! no teacher {base}_s0.zip or {base}.zip")
model = RecurrentPPO.load(model_name, device="cpu")
gamma = spec.gamma
print(f"task={args.task} env={env_name} model={model_name} n={args.n} H={args.H} gamma={gamma} seed={args.seed}",
      flush=True)

asp = Env().action_space
rec = _event_flags(env_name)
reset_seeds = np.random.default_rng(args.seed).integers(0, 1_000_000, size=args.n)


def run(who):
    rng = np.random.default_rng(args.seed + 1)            # the uniform policy's own action stream
    G = np.empty(args.n); hits = {}; t0 = time.time()
    for i, s in enumerate(reset_seeds):
        e = _mk_env(Env, args.H); obs, _ = e.reset(seed=int(s))
        lstm, es, g, d = None, True, 0.0, 1.0
        upd, res = rec() if rec else (None, None); early = None
        for t in range(args.H):
            if who == "teacher":
                a, lstm = model.predict(obs.reshape(1, -1), state=lstm, episode_start=np.array([es]),
                                        deterministic=True); es = False
            else:
                a = rng.uniform(asp.low, asp.high).astype(np.float32)
            obs, r, term, trunc, info = e.step(a); g += d * r; d *= gamma
            if upd:
                upd(info["true_state"])
                if t + 1 == args.window:
                    early = res()
            if term or trunc:
                break
        G[i] = g
        if res:
            last = res()
            for (ev, rad), v in last.items():
                for w, vv in ((args.window, (early or last)[(ev, rad)]), (args.H, v)):
                    hits[(ev, rad, w)] = hits.get((ev, rad, w), 0) + int(vv)
        if (i + 1) % 1000 == 0:
            print(f"  {who}: {i + 1}/{args.n}  mean so far {G[:i + 1].mean():.4f}  ({time.time() - t0:.0f}s)", flush=True)
    sd = float(G.std(ddof=1))
    print(f"TEACHER_EVAL task={args.task} who={who} n={args.n} H={args.H} gamma={gamma} mean={G.mean():.6f} "
          f"sd={sd:.6f} se={sd / np.sqrt(args.n):.6f} ({time.time() - t0:.0f}s)", flush=True)
    for (ev, rad, w), h in sorted(hits.items()):
        print(f"TEACHER_MC task={args.task} who={who} event={ev} radius={rad} within={w} p={h / args.n:.6f} "
              f"n={args.n}", flush=True)


run("teacher")
run("uniform")
print("DONE", flush=True)
