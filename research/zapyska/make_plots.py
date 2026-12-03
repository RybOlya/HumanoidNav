"""Thesis plots (Ukrainian labels) from the eval JSON/CSV files, plus video stills.

Run: python3 research/zapyska/make_plots.py
"""

import csv
import glob
import json
import statistics as st
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plotting import figsize, save_figure, thesis_style  # noqa: E402

EV = ROOT / "warehouse" / "final_eval"
OUT = ROOT / "zapyska" / "figures"
OUT.mkdir(exist_ok=True)

C = {"success": "#2a9d8f", "collision": "#e76f51", "fall": "#264653", "timeout": "#e9c46a"}
LBL = {"success": "успіх", "collision": "зіткнення", "fall": "падіння", "timeout": "вичерпання часу"}
PARTNER = {"rack": "стелаж", "box": "ящик", "person": "людина", "amr": "мобільна платформа AMR"}
PCOL = {"rack": "#6d6875", "box": "#b5838d", "person": "#e76f51", "amr": "#f4a261"}

SONIC = [
    ("14б", "sonic17/policy_m5048_start_s1"),
    ("17", "sonic17/policy_m6047_noshield_s1"),
    ("18", "sonic18/policy_m7046_s1"),
    ("19", "sonic19/policy_m8045_s1"),
    ("20", "sonic20/policy_m20_s1"),
    ("21", "sonic21/policy_m21_s1"),
    ("22", "sonic22/policy_m22_s1"),
]
SONIC_SHIELD = [
    ("17", "sonic17/policy_m6047_s1"),
    ("18", "sonic18/policy_m7046_shield_s1"),
    ("19", "sonic19/policy_m8045_shield_s1"),
    ("20", "sonic20/policy_m20_shield_s1"),
    ("22", "sonic22/policy_m22_shield_s1"),
]


def load(tag):
    return [json.load(open(f)) for f in sorted(glob.glob(str(EV / f"{tag}[123]_eval.json")))]


def rates(tag):
    ds = load(tag)
    return {k: 100 * st.mean(d[f"{k}_rate"] for d in ds) for k in C}


def episodes(tag):
    return [r for f in sorted(glob.glob(str(EV / f"{tag}[123]_episodes.csv"))) for r in csv.DictReader(open(f))]


def stacked(ax, labels, data, rot=0):
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for k in C:
        v = np.array([d[k] for d in data])
        ax.bar(x, v, bottom=bottom, color=C[k], label=LBL[k], width=0.7)
        for xi, (b, vi) in enumerate(zip(bottom, v)):
            if vi >= 6:
                ax.text(xi, b + vi / 2, f"{vi:.0f}", ha="center", va="center", fontsize=7, color="white")
        bottom += v
    if rot:
        ax.set_xticks(x, labels, rotation=rot, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("частка епізодів, %")


EV2 = ROOT.parent / "final_eval"


def rates2(sub, tag, min_seeds=3):
    ds = [json.load(open(f)) for f in sorted(glob.glob(str(EV2 / sub / f"policy_{tag}_s1[123]_eval.json")))]
    assert len(ds) >= min_seeds, (sub, tag, len(ds))
    return {k: 100 * st.mean(d[f"{k}_rate"] for d in ds) for k in C}


def seed_success(sub, tag):
    return [100 * json.load(open(f))["success_rate"]
            for f in sorted(glob.glob(str(EV2 / sub / f"policy_{tag}_s1[123]_eval.json")))]


def fig_final():
    """Final models: difficulty groups (realistic, stress) x condition (normal, low light, lidar), per walker.

    Stacked outcomes per bar, whisker = success range over the three seeds."""
    conds = [("звичайні\nумови", "layouts"), ("слабке\nосвітлення", "lowlight"), ("лідарний\nрівень безпеки", "lidar")]
    groups = [("реалістичний сценарій", "realistic"), ("ускладнений сценарій", "stress")]
    hatch = ["", "////", ".."]
    w, gap = 0.8, 0.9
    fig, axs = plt.subplots(1, 2, figsize=figsize("thesis", 0.5), sharey=True)
    for ax, (walker, title) in zip(axs, [("isaac", "регулятор ходьби Isaac Lab"), ("sonic", "регулятор ходьби SONIC")]):
        xs, xl = [], []
        for g, (gname, lay) in enumerate(groups):
            for c, (cname, sub) in enumerate(conds):
                x = g * (len(conds) + gap) + c
                r = rates2(sub, f"{walker}_{lay}")
                bottom = 0.0
                for k in C:
                    ax.bar(x, r[k], bottom=bottom, color=C[k], width=w, hatch=hatch[c], edgecolor="white", lw=0.3)
                    if r[k] >= 6:
                        ax.text(x, bottom + r[k] / 2, f"{r[k]:.0f}", ha="center", va="center", fontsize=7, color="white",
                                bbox=dict(boxstyle="square,pad=0.1", fc=C[k], ec="none"))
                    bottom += r[k]
                ss = seed_success(sub, f"{walker}_{lay}")
                ax.errorbar(x, r["success"], yerr=[[r["success"] - min(ss)], [max(ss) - r["success"]]],
                            color="k", lw=0.8, capsize=2)
                xs.append(x)
                xl.append(cname)
            mid = g * (len(conds) + gap) + (len(conds) - 1) / 2
            ax.text(mid, -4, gname.replace(" ", "\n", 1), ha="center", va="top", fontsize=8)
        ax.set_xticks([])
        ax.set_ylim(0, 100)
        ax.set_title(title)
    axs[0].set_ylabel("частка епізодів, %")
    h1 = [plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in C]
    h2 = [plt.Rectangle((0, 0), 1, 1, fc="#8d99ae", ec="white", hatch=h, lw=0.3) for h in hatch]
    leg = fig.legend(h1, [LBL[k] for k in C], ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=7)
    fig.legend(h2, [c.replace("\n", " ") for c, _ in conds], ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.06),
               frameon=False, fontsize=7, handleheight=1.2)
    fig.add_artist(leg)
    save_figure(fig, str(OUT / "final_scenarios"))


LEAKE = {  # walker -> layout -> (zero-shot tag, fine-tuned tag) in final_eval/leake
    "isaac": {"realistic": ("m10_zeroshot_v2", "ft_isaac"), "stress": ("m10_zeroshot_stress", "ft_isaac_stress")},
    "sonic": {"realistic": ("m22_zeroshot_v2", "ft_sonic"), "stress": ("m22_zeroshot_stress", "ft_sonic_stress")},
}


def fig_leake():
    """New scene (Leake Street Arches): zero-shot vs fine-tuned, grouped by layout, per walker."""
    conds = ["без\nдонавчання", "після\nдонавчання"]
    groups = [("реалістичний сценарій", "realistic"), ("ускладнений сценарій", "stress")]
    hatch = ["////", ""]
    w, gap = 0.8, 0.9
    fig, axs = plt.subplots(1, 2, figsize=figsize("thesis", 0.5), sharey=True)
    for ax, (walker, title) in zip(axs, [("isaac", "регулятор ходьби Isaac Lab"), ("sonic", "регулятор ходьби SONIC")]):
        for g, (gname, lay) in enumerate(groups):
            for c, tag in enumerate(LEAKE[walker][lay]):
                x = g * (len(conds) + gap) + c
                r = rates2("leake", tag, min_seeds=1)
                bottom = 0.0
                for k in C:
                    ax.bar(x, r[k], bottom=bottom, color=C[k], width=w, hatch=hatch[c], edgecolor="white", lw=0.3)
                    if r[k] >= 6:
                        ax.text(x, bottom + r[k] / 2, f"{r[k]:.0f}", ha="center", va="center", fontsize=7, color="white",
                                bbox=dict(boxstyle="square,pad=0.1", fc=C[k], ec="none"))
                    bottom += r[k]
                ss = seed_success("leake", tag)
                ax.errorbar(x, r["success"], yerr=[[r["success"] - min(ss)], [max(ss) - r["success"]]],
                            color="k", lw=0.8, capsize=2)
            mid = g * (len(conds) + gap) + (len(conds) - 1) / 2
            ax.text(mid, -4, gname.replace(" ", "\n", 1), ha="center", va="top", fontsize=8)
        ax.set_xticks([])
        ax.set_ylim(0, 100)
        ax.set_title(title)
    axs[0].set_ylabel("частка епізодів, %")
    h1 = [plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in C]
    h2 = [plt.Rectangle((0, 0), 1, 1, fc="#8d99ae", ec="white", hatch=h, lw=0.3) for h in hatch]
    leg = fig.legend(h1, [LBL[k] for k in C], ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=7)
    fig.legend(h2, [c.replace("\n", " ") for c in conds], ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.06),
               frameon=False, fontsize=7, handleheight=1.2)
    fig.add_artist(leg)
    save_figure(fig, str(OUT / "leake_transfer"))


def fig_progress():
    stages = [
        ("статична\nсцена", {"success": 95.8, "collision": 2.6, "fall": 1.6, "timeout": 0}),
        ("нові ящики,\nбез навчання", {"success": 57, "collision": 34, "fall": 9, "timeout": 0}),
        ("ящики,\nбез пам’яті", rates("memory360/policy_m2850_s1")),
        ("ящики,\nпам’ять BEV", rates("memory360/policy_m3200_s1")),
        ("+ люди, AMR,\nстикування", rates("compare16/policy_m3550_deploy_s1")),
        ("SONIC без\nдонавчання", {"success": 11.1, "collision": 41.4, "fall": 0, "timeout": 47.5}),
        ("SONIC,\nпрогін 21", rates("sonic21/policy_m21_s1")),
        ("Isaac Lab", rates2("layouts", "isaac_realistic")),
        ("SONIC", rates2("layouts", "sonic_realistic")),
        ("Isaac Lab\n+ лідар", rates2("lidar", "isaac_realistic")),
        ("SONIC\n+ лідар", rates2("lidar", "sonic_realistic")),
    ]
    fig, ax = plt.subplots(figsize=figsize("thesis", 0.5))
    stacked(ax, [s for s, _ in stages], [d for _, d in stages], rot=35)
    ax.axvline(4.5, color="k", lw=0.6, ls="--")
    ax.axvline(6.5, color="k", lw=0.6, ls="--")
    ax.text(2.0, 103, "регулятор ходьби Isaac Lab", ha="center", fontsize=8)
    ax.text(5.5, 103, "SONIC", ha="center", fontsize=8)
    ax.text(8.5, 103, "реалістичний сценарій", ha="center", fontsize=8)
    ax.tick_params(axis="x", labelsize=7, which="both", top=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.4), frameon=False)
    save_figure(fig, str(OUT / "progress"))


def fig_sonic_runs():
    fig, axs = plt.subplots(1, 2, figsize=figsize("thesis", 0.45), sharey=True,
                            gridspec_kw={"width_ratios": [len(SONIC), len(SONIC_SHIELD)]})
    stacked(axs[0], [l for l, _ in SONIC], [rates(t) for _, t in SONIC])
    stacked(axs[1], [l for l, _ in SONIC_SHIELD], [rates(t) for _, t in SONIC_SHIELD])
    axs[0].set_title("без фільтра")
    axs[1].set_title("з фільтром швидкості")
    axs[1].set_ylabel("")
    for a in axs:
        a.set_xlabel("прогін")
        a.tick_params(axis="x", which="both", top=False)
    axs[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.8, -0.25), frameon=False)
    save_figure(fig, str(OUT / "sonic_runs"))


def fig_partners():
    labels = [l for l, _ in SONIC]
    data = [{k: 100 * st.mean(d["collision_with_rate"][k] for d in load(t)) for k in PARTNER} for _, t in SONIC]
    fig, ax = plt.subplots(figsize=figsize("thesis", 0.4))
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for k in PARTNER:
        v = np.array([d[k] for d in data])
        ax.bar(x, v, bottom=bottom, color=PCOL[k], label=PARTNER[k], width=0.7)
        bottom += v
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", which="both", top=False)
    ax.set_xlabel("прогін")
    ax.set_ylabel("маршрутів із зіткненням, %")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    save_figure(fig, str(OUT / "collision_partners"))


def fig_bodies_fault():
    fig, axs = plt.subplots(1, 2, figsize=figsize("thesis", 0.42))
    groups = {"коліно": "knee", "зап’ястя": "wrist", "лікоть/плече": ("elbow", "shoulder"), "стегно/таз": ("hip", "pelvis")}
    for i, (lab, tag) in enumerate([("прогін 21", "sonic21/policy_m21_s1"), ("прогін 22", "sonic22/policy_m22_s1")]):
        bodies = [r["hit_body"] for r in episodes(tag) if r["outcome"] == "collision"]
        cnt = [sum(any(k in b for k in ((v,) if isinstance(v, str) else v)) for b in bodies) for v in groups.values()]
        axs[0].bar(np.arange(len(groups)) + (i - 0.5) * 0.38, cnt, width=0.38, label=lab,
                   color=["#457b9d", "#e63946"][i])
    axs[0].set_xticks(np.arange(len(groups)), list(groups))
    axs[0].set_ylabel("перших контактів, 360 маршрутів")
    axs[0].tick_params(axis="x", which="both", top=False, labelsize=7)
    axs[0].legend(frameon=False)
    axs[0].set_title("ланка першого контакту")

    rows = [r for r in episodes("sonic22/policy_m22_s1") if r["outcome"] == "collision"]
    cnt = Counter((r["hit_with"], r["robot_fault"]) for r in rows)
    keys = list(PARTNER)
    fault = np.array([cnt[(k, "1")] for k in keys]) / 3.6
    other = np.array([cnt[(k, "0")] for k in keys]) / 3.6
    x = np.arange(len(keys))
    axs[1].bar(x, fault, color="#e63946", width=0.6, label="рухався до перешкоди")
    axs[1].bar(x, other, bottom=fault, color="#a8dadc", width=0.6, label="стояв або відступав")
    axs[1].set_xticks(x, [PARTNER[k] for k in keys])
    axs[1].tick_params(axis="x", which="both", top=False, labelsize=7)
    axs[1].set_ylabel("маршрутів, %")
    axs[1].set_title("стан робота в мить зіткнення (прогін 22)")
    axs[1].legend(frameon=False, fontsize=7)
    save_figure(fig, str(OUT / "bodies_fault"))


def fig_route_length():
    bins = [2, 5, 8, 11, 17]
    fig, ax = plt.subplots(figsize=figsize("thesis", 0.4))
    for i, (lab, tag, col) in enumerate([
        ("прогін 10, регулятор ходьби Isaac Lab", "compare16/policy_m3550_deploy_s1", "#457b9d"),
        ("прогін 21, регулятор ходьби SONIC", "sonic21/policy_m21_s1", "#e63946"),
    ]):
        rows = episodes(tag)
        d = np.array([float(r["start_geodesic_m"]) for r in rows])
        s = np.array([r["outcome"] == "success" for r in rows])
        val = [100 * s[(d >= a) & (d < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
        ax.bar(np.arange(4) + (i - 0.5) * 0.38, val, width=0.38, color=col, label=lab)
    ax.set_xticks(np.arange(4), [f"{a}–{b}" for a, b in zip(bins[:-1], bins[1:])])
    ax.tick_params(axis="x", which="both", top=False)
    ax.set_xlabel("шляхова відстань старту, м")
    ax.set_ylabel("успіх, %")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, str(OUT / "route_length"))


def fig_agents_cost():
    cases = [
        ("еталонний\nнабір", "sonic22/policy_m22_s1"),
        ("агенти далі,\nчастина\nпоступається", "sonic22_fair/policy_m22_fair_s1"),
        ("те саме,\nз фільтром", "sonic22_fair/policy_m22_fair_shield_s1"),
        ("без людей\nі платформи", "sonic22_static/policy_m22_static_s1"),
    ]
    fig, ax = plt.subplots(figsize=figsize("thesis", 0.42))
    stacked(ax, [l for l, _ in cases], [rates(t) for _, t in cases])
    ax.tick_params(axis="x", which="both", top=False, labelsize=7)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False)
    save_figure(fig, str(OUT / "agents_cost"))


EN = {
    "успіх": "success", "зіткнення": "collision", "падіння": "fall", "вичерпання часу": "timeout",
    "частка епізодів, %": "episodes, %", "прогін": "run", "без фільтра": "no filter",
    "з фільтром швидкості": "with speed filter", "регулятор ходьби Isaac Lab": "Isaac Lab walker", "регулятор ходьби SONIC": "SONIC walker",
    "статична\nсцена": "static\nscan", "нові ящики,\nбез навчання": "new boxes,\nuntrained",
    "ящики,\nбез пам’яті": "boxes,\nno memory", "ящики,\nпам’ять BEV": "boxes,\nBEV memory",
    "+ люди, AMR,\nстикування": "+ people, AMR,\ndocking", "SONIC без\nдонавчання": "SONIC\nzero-shot",
    "SONIC,\nпрогін 21": "SONIC,\nrun 21", "14б": "14b", "реалістичний сценарій": "realistic warehouse",
    "Isaac Lab\n+ лідар": "Isaac Lab\n+ lidar", "SONIC\n+ лідар": "SONIC\n+ lidar",
    "ускладнений": "stress", "реалістичний": "realistic", "ускладнений,\nтемрява": "stress,\nlow light",
    "реалістичний,\nтемрява": "realistic,\nlow light", "ускладнений,\nлідар": "stress,\nlidar",
    "реалістичний,\nлідар": "realistic,\nlidar", "звичайні\nумови": "normal", "слабке\nосвітлення": "low\nlight",
    "лідарний\nрівень безпеки": "lidar\nsafety layer", "реалістичний сценарій": "realistic warehouse",
    "ускладнений сценарій": "stress test",
    "еталонний\nнабір": "standard\nbenchmark", "агенти далі,\nчастина\nпоступається": "agents start\nfarther,\nsome yield",
    "те саме,\nз фільтром": "same,\nwith filter", "без людей\nі платформи": "no people,\nno AMR",
    "коліно": "knee", "зап’ястя": "wrist", "лікоть/плече": "elbow/shoulder", "стегно/таз": "hip/pelvis",
    "прогін 21": "run 21", "прогін 22": "run 22", "перших контактів, 360 маршрутів": "first contacts, 360 routes",
    "ланка першого контакту": "first contact link", "стелаж": "rack", "ящик": "box", "людина": "person",
    "мобільна платформа AMR": "AMR", "маршрутів, %": "routes, %", "стан робота в мить зіткнення (прогін 22)": "robot state at contact (run 22)",
    "без\nдонавчання": "zero-shot", "після\nдонавчання": "fine-tuned", "без донавчання": "zero-shot",
    "після донавчання": "fine-tuned", "реалістичний\nсценарій": "realistic\nlayout", "ускладнений\nсценарій": "stress\nlayout",
    "рухався до перешкоди": "moving towards it", "стояв або відступав": "standing or backing off",
}


def english(fn, name):
    """Re-draw a figure and swap the Ukrainian labels for the English slides."""
    import matplotlib.text as mt
    fn()
    fig = plt.gcf()
    for t in fig.findobj(mt.Text):
        if t.get_text() in EN:
            t.set_text(EN[t.get_text()])
    for ax in fig.axes:
        labels = ax.get_xticklabels()
        rot = labels[0].get_rotation() if labels else 0
        ax.set_xticks(ax.get_xticks(), [EN.get(l.get_text(), l.get_text()) for l in labels], rotation=rot,
                      ha="right" if rot else "center", rotation_mode="anchor")
    fig.savefig(OUT / f"{name}_en.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def stills():
    vids = [
        ("showcase_chase", ROOT / "warehouse/showcase/policy_r22_chase.mp4", [20, 60, 110]),
        ("showcase_side", ROOT / "warehouse/showcase/policy_r22_side.mp4", [30, 90]),
        ("fair_chase", ROOT / "warehouse/showcase/policy_r22_fair_chase_chase.mp4", [15, 45, 80]),
        ("fair_side", ROOT / "warehouse/showcase/policy_r22_fair_side_side.mp4", [30, 70, 110]),
        ("leake_isaac_side", ROOT.parent / "final_eval/leake/policy_ft_isaac_side_side.mp4", [30]),
        ("leake_sonic_side", ROOT.parent / "final_eval/leake/policy_ft_sonic_side_side.mp4", [30]),
    ]
    for name, path, times in vids:
        for t in times:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t), "-i", str(path),
                            "-frames:v", "1", "-vf", "scale=1280:-1", str(OUT / f"{name}_{t:03d}s.png")],
                           check=True)


if __name__ == "__main__":
    thesis_style()
    plt.rcParams["font.serif"] = ["Liberation Serif", "DejaVu Serif"]
    fig_progress()
    fig_sonic_runs()
    fig_partners()
    fig_bodies_fault()
    fig_route_length()
    fig_agents_cost()
    fig_final()
    fig_leake()
    plt.close("all")
    for fn, name in [(fig_progress, "progress"), (fig_sonic_runs, "sonic_runs"),
                     (fig_bodies_fault, "bodies_fault"), (fig_agents_cost, "agents_cost"), (fig_final, "final_scenarios"),
                     (fig_leake, "leake_transfer")]:
        english(fn, name)
    stills()
    print(sorted(p.name for p in OUT.iterdir()))
