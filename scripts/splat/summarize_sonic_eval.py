"""Summarize the SONIC-walker evals: per-policy rates over seeds and paired bootstrap differences.

    python3 scripts/splat/summarize_sonic_eval.py [DIR] [TAG=LABEL ...]

TAG is the eval tag without seed (``policy_<TAG>_s11_episodes.csv``; the oracle is ``oracle_<TAG>``).
Differences (success and collision, 95% CI over paired routes) are against the first TAG. Without
arguments: the run 14 evals in research/warehouse/final_eval/sonic.
"""

import csv
import glob
import os
import random
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "research/warehouse/final_eval/sonic"
RUNS = dict(a.split("=", 1) for a in sys.argv[2:]) or {
    "m4549_dock": "Run 14 `model_4549`, handover", "m4549": "Run 14 `model_4549`",
    "m3550_zeroshot": "Run 10 `model_3550` zero-shot", "m4549_light": "Run 14 `model_4549`, lighting DR",
    "m5048_dock": "Run 14b `model_5048`, handover"}
PARTNERS = ("person", "amr", "box", "rack", "floor", "other")


def load(tag):
    rows = {}
    files = glob.glob(os.path.join(D, f"policy_{tag}_s[0-9]*_episodes.csv")) or \
        glob.glob(os.path.join(D, f"oracle_{tag}_s[0-9]*_episodes.csv"))
    for f in sorted(files):
        seed = f.rsplit("_s", 1)[1].split("_")[0]
        for e in csv.DictReader(open(f)):
            rows[(seed, e["row"])] = e
    return rows


def boot(a, b, outcome, n=5000):
    keys = sorted(set(a) & set(b))
    d = [(a[k]["outcome"] == outcome) - (b[k]["outcome"] == outcome) for k in keys]
    rng = random.Random(0)
    ms = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), ms[int(0.025 * n)], ms[int(0.975 * n)], len(keys)


data = {t: load(t) for t in RUNS}
print("| Policy | Routes | Success | Per seed | Collision | Fall | Timeout | Timeout < 0.5 m from goal | SPL | Time (median success) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for t, name in RUNS.items():
    r = list(data[t].values())
    if not r:
        continue
    n = len(r)
    rate = lambda o: sum(e["outcome"] == o for e in r) / n  # noqa: E731
    seeds = sorted({k[0] for k in data[t]})
    per = " / ".join(f"{100 * sum(e['outcome'] == 'success' for k, e in data[t].items() if k[0] == s) / sum(k[0] == s for k in data[t]):.0f}" for s in seeds)
    near = sum(e["outcome"] == "timeout" and float(e["final_geodesic_m"]) < 0.5 for e in r) / n
    spl = sum(float(e["spl"]) for e in r) / n
    times = sorted(float(e["time_s"]) for e in r if e["outcome"] == "success")
    med = f"{times[len(times) // 2]:.1f} s" if times else "-"
    print(f"| {name} | {n} | {100 * rate('success'):.1f}% | {per} | {100 * rate('collision'):.1f}% | "
          f"{100 * rate('fall'):.1f}% | {100 * rate('timeout'):.1f}% | {100 * near:.1f}% | {spl:.2f} | {med} |")

logged = {t: r for t, r in data.items() if r and "hit_with" in next(iter(r.values()))}
if logged:
    print()
    print("Collisions by partner (share of all routes):")
    print()
    print("| Policy | " + " | ".join(PARTNERS) + " |")
    print("|---|" + "---|" * len(PARTNERS))
    for t, r in logged.items():
        n = len(r)
        print(f"| {RUNS[t]} | " + " | ".join(
            f"{100 * sum(e['outcome'] == 'collision' and e['hit_with'] == p for e in r.values()) / n:.1f}%"
            for p in PARTNERS) + " |")
faulted = {t: r for t, r in logged.items() if "robot_fault" in next(iter(r.values()))}
if faulted:
    print()
    print("Moving-agent collisions: robot walking into the agent (> 0.1 m/s towards it) vs agent walking into a "
          "standing / retreating robot (share of all routes):")
    print()
    print("| Policy | person, robot at fault | person, agent's | AMR, robot at fault | AMR, agent's | all, robot at fault |")
    print("|---|---|---|---|---|---|")
    for t, r in faulted.items():
        n = len(r)
        c = [e for e in r.values() if e["outcome"] == "collision"]
        cnt = lambda p, f: sum(e["hit_with"] == p and e["robot_fault"] == f for e in c)  # noqa: E731
        print(f"| {RUNS[t]} | {100 * cnt('person', '1') / n:.1f}% | {100 * cnt('person', '0') / n:.1f}% | "
              f"{100 * cnt('amr', '1') / n:.1f}% | {100 * cnt('amr', '0') / n:.1f}% | "
              f"{100 * sum(e['robot_fault'] == '1' for e in c) / n:.1f}% |")
print()
ref = next(iter(RUNS))
for t in list(RUNS)[1:]:
    if data[ref] and data[t]:
        parts = []
        for o in ("success", "collision"):
            m, lo, hi, k = boot(data[ref], data[t], o)
            parts.append(f"{o} {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        print(f"- {RUNS[ref]} vs {RUNS[t]}: " + ", ".join(parts) + f" points ({k} paired routes)")
