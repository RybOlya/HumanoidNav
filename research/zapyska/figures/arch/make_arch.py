"""Architecture figure of the navigation model (thesis fig. 3.1, slides, project page), drawn as SVG.

Image panels come from an evaluation frame (camera, BEV memory, hazard head) and a chase still (robot);
``--panels`` recuts them. Writes arch_uk / arch_en as .svg, .png and .pdf next to this file.
Run: /tmp/dv/bin/python research/zapyska/figures/arch/make_arch.py [--panels]
"""

import base64
import sys
from pathlib import Path

import cairosvg

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]

FROZEN, TRAINED, GEOM, EDGE, TOK, PANEL = "#F7D38A", "#9CC9F0", "#A8DDB0", "#3A3A3A", "#5B9BD5", "#F3F5F8"

TXT = {
    "en": dict(
        nav="Navigator · trained with PPO · 5 Hz", walkp="Walker · pretrained, frozen · 50 Hz",
        cam="Camera frames t−2 … t", enc="DINOv3", encs="frozen", proj="project to floor",
        mem="BEV memory", mems="4 × 4 m, shifted by odometry", cnn="CNN", haz="Hazard head",
        hazs="occupied now / in 1 s", loss="BCE vs. true map", state="Robot state &amp; goal",
        states="velocity, gyro, gravity, goal, last command", pi="Actor π", pis="MLP",
        cmds="velocity command", walk="SONIC", walks="planner + tracker", joint="joint targets",
        legend=("pretrained, frozen", "trained", "geometric", "training only"),
    ),
    "uk": dict(
        nav="Навігатор · навчається PPO · 5 Гц", walkp="Хода · навчена заздалегідь · 50 Гц",
        cam="Кадри камери t−2 … t", enc="DINOv3", encs="заморожений", proj="проєкція на підлогу",
        mem="Пам’ять BEV", mems="4 × 4 м, зсув за одометрією", cnn="CNN", haz="Передбачення зайнятості",
        hazs="зайнято зараз / через 1 с", loss="BCE з істинною картою", state="Стан робота і ціль",
        states="швидкість, гіроскоп, гравітація, ціль, остання команда", pi="Актор π", pis="MLP",
        cmds="команда швидкості", walk="SONIC", walks="планувальник + трекер", joint="цілі суглобів",
        legend=("заморожене", "навчається", "геометрія", "лише в навчанні"),
    ),
}


def cut_panels() -> None:
    from PIL import Image
    s = 1904 / 1024
    f = {k: Image.open(HERE / f"{k}.png").convert("RGB") for k in ("frame", "frame_prev", "frame_prev2")}

    def crop(im, x0, y0, x1, y1, inset=4):
        return im.crop((int(x0 * s) + inset, int(y0 * s) + inset, int(x1 * s) - inset, int(y1 * s) - inset))

    crop(f["frame"], 0, 136, 240, 270).save(HERE / "p_cam.png")
    crop(f["frame_prev"], 0, 136, 240, 270).save(HERE / "p_cam1.png")
    crop(f["frame_prev2"], 0, 136, 240, 270).save(HERE / "p_cam2.png")
    crop(f["frame"], 240, 136, 376, 270).save(HERE / "p_mem.png")
    crop(f["frame"], 376, 136, 512, 270).save(HERE / "p_haz.png")
    robot = Image.open(REPO / "research/warehouse/showcase/policy_i10_chase_3_chase_reached_01418.png").convert("RGB")
    k = robot.size[0] / 1024
    robot.crop((int(250 * k), int(270 * k), int(590 * k), int(576 * k))).save(HERE / "p_robot.png")


def img(name, x, y, w, h, stroke=EDGE, sw=1.0):
    data = base64.b64encode((HERE / f"p_{name}.png").read_bytes()).decode()
    return (f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" '
            f'href="data:image/png;base64,{data}"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{stroke}" stroke-width="{sw}"/>')


def text(x, y, s, size=15, anchor="middle", weight="normal", color="#222", italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{color}"{st}>{s}</text>')


def rbox(x, y, w, h, fill, r=8, dash=False, stroke=EDGE):
    d = ' stroke-dasharray="6 4"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="1.3"{d}/>')


def trap(x, y, w, h, fill, inset=0.22):
    """Encoder shape: wide on the left, narrow on the right."""
    d = h * inset
    return (f'<polygon points="{x},{y} {x + w},{y + d} {x + w},{y + h - d} {x},{y + h}" fill="{fill}" '
            f'stroke="{EDGE}" stroke-width="1.3" stroke-linejoin="round"/>')


def tokens(x, yc, n=5, w=14, h=11, gap=3):
    top = yc - (n * h + (n - 1) * gap) / 2
    return "".join(f'<rect x="{x}" y="{top + i * (h + gap)}" width="{w}" height="{h}" rx="2" fill="{TOK}"/>'
                   for i in range(n))


def line(points, dash=False, head=True, color=EDGE):
    d = ' stroke-dasharray="6 4"' if dash else ""
    m = ' marker-end="url(#arr)"' if head else ""
    pts = " ".join(f"{x},{y}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6"{d}{m}/>'


def draw(lang: str) -> None:
    t = TXT[lang]
    W, H = 1400, 780
    e = ['<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
         f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{EDGE}"/></marker></defs>',
         f'<rect width="{W}" height="{H}" fill="white"/>']

    # panels: navigator (trained) and walker (frozen)
    e.append(rbox(20, 20, 900, 690, PANEL, r=16, stroke="#C9CED6"))
    e.append(text(40, 50, t["nav"], 17, "start", "bold", "#4A5568"))
    e.append(rbox(990, 205, 395, 300, PANEL, r=16, stroke="#C9CED6"))
    e.append(text(1008, 235, t["walkp"], 14, "start", "bold", "#4A5568"))

    yA, yB, yC = 150, 360, 650                 # row centres: camera, memory, robot state
    xT = 640                                    # token column

    # camera row
    e.append(img("cam2", 64, yA - 82, 200, 112, stroke="#999"))
    e.append(img("cam1", 52, yA - 70, 200, 112, stroke="#999"))
    e.append(img("cam", 40, yA - 58, 200, 112, stroke="#C0392B", sw=2.2))
    e.append(text(152, yA + 78, t["cam"], 14, color="#555"))
    e.append(trap(320, yA - 60, 110, 120, FROZEN))
    e.append(text(370, yA + 6, t["enc"], 17, weight="bold"))
    e.append(text(370, yA + 28, t["encs"], 12, color="#555", italic=True))
    e.append(line([(266, yA), (318, yA)]))
    e.append(line([(432, yA), (xT - 6, yA)]))
    e.append(tokens(xT, yA))

    # memory row
    e.append(line([(375, yA + 48), (375, yB - 72)]))
    e.append(text(387, (yA + yB) / 2 + 10, t["proj"], 13, "start", color="#666", italic=True))
    e.append(img("mem", 305, yB - 70, 140, 140))
    e.append(text(375, yB + 92, t["mem"], 15, weight="bold"))
    e.append(text(375, yB + 112, t["mems"], 13, color="#666"))
    e.append(f'<circle cx="215" cy="{yB}" r="30" fill="{GEOM}" stroke="{EDGE}" stroke-width="1.3"/>')
    e.append(text(215, yB + 5, "SE(2)", 14, weight="bold"))
    e.append(f'<path d="M305,{yB + 35} C270,{yB + 70} 230,{yB + 60} 222,{yB + 33}" fill="none" stroke="{EDGE}" '
             'stroke-width="1.6" marker-end="url(#arr)"/>')
    e.append(f'<path d="M222,{yB - 33} C230,{yB - 60} 270,{yB - 70} 303,{yB - 35}" fill="none" stroke="{EDGE}" '
             'stroke-width="1.6" marker-end="url(#arr)"/>')
    e.append(trap(500, yB - 45, 80, 90, TRAINED))
    e.append(text(540, yB + 6, t["cnn"], 15, weight="bold"))
    e.append(line([(447, yB), (498, yB)]))
    e.append(line([(582, yB), (xT - 6, yB)]))
    e.append(tokens(xT, yB))

    # hazard head (auxiliary)
    hy = yB + 150
    e.append(line([(540, yB + 36), (540, hy - 22)]))
    e.append(rbox(450, hy - 20, 140, 40, TRAINED))
    e.append(text(520, hy + 6, t["haz"], 14))
    e.append(img("haz", 615, hy - 32, 64, 64))
    e.append(line([(592, hy), (613, hy)]))
    e.append(text(520, hy + 40, t["hazs"], 12, color="#666"))
    e.append(line([(647, hy + 34), (647, hy + 62)], dash=True, color="#888"))
    e.append(text(647, hy + 80, t["loss"], 12, color="#666", italic=True))
    e.append(line([(647, hy - 34), (647, yB + 45)]))

    # robot-state row
    e.append(rbox(40, yC - 36, 470, 72, "white"))
    e.append(text(60, yC - 6, t["state"], 15, "start", "bold"))
    e.append(text(60, yC + 18, t["states"], 13, "start", color="#666"))
    e.append(line([(512, yC), (xT - 6, yC)]))
    e.append(tokens(xT, yC))

    # actor
    e.append(trap(745, 95, 120, 600, TRAINED, inset=0.12))
    e.append(text(805, 395, t["pi"], 22, weight="bold"))
    e.append(text(805, 421, t["pis"], 14, color="#555"))
    for y in (yA, yB, yC):
        e.append(line([(xT + 18, y), (743, y)]))

    # command -> walker -> robot
    e.append(line([(867, 360), (1008, 360)]))
    for k, (sym, idx) in enumerate((("v", "x"), ("v", "y"), ("ω", "z"))):
        x0 = 892 + 30 * k
        e.append(text(x0, 340, sym, 16, "start"))
        e.append(text(x0 + 10, 345, idx + ("," if k < 2 else ""), 11, "start"))
    e.append(text(928, 384, t["cmds"], 11, color="#666"))
    e.append(rbox(1010, 310, 175, 100, FROZEN))
    e.append(text(1097, 355, t["walk"], 18, weight="bold"))
    e.append(text(1097, 380, t["walks"], 12, color="#555"))
    e.append(line([(1187, 360), (1260, 360)]))
    e.append(text(1222, 380, t["joint"], 10.5, color="#666"))
    e.append(img("robot", 1262, 265, 110, 190))

    # legend
    lx = 40
    for c, s in zip((FROZEN, TRAINED, GEOM, None), t["legend"]):
        if c:
            e.append(rbox(lx, 737, 22, 16, c, r=3))
        else:
            e.append(line([(lx, 745), (lx + 26, 745)], dash=True, head=False, color="#888"))
        e.append(text(lx + 32, 750, s, 13, "start", color="#444"))
        lx += 70 + 8.2 * len(s)

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="DejaVu Sans, Helvetica, Arial, sans-serif">{"".join(e)}</svg>')
    out = HERE / f"arch_{lang}"
    out.with_suffix(".svg").write_text(svg)
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(out.with_suffix(".png")), scale=2.0)
    cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(out.with_suffix(".pdf")))
    print(out.with_suffix(".png"))


if __name__ == "__main__":
    if "--panels" in sys.argv:
        cut_panels()
    for lang in ("en", "uk"):
        draw(lang)
