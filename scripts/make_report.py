"""Write docs/JSSP_GNN_RL_Report.docx (plain OOXML, no extra packages).

    python scripts/make_report.py

Tables are computed from results/online/*.csv, so they follow the results.
"""
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "JSSP_GNN_RL_Report.docx"
FIG = ROOT / "figures"
BODY, IMAGES = [], []
COUNT = {"Figure": 0, "Table": 0}


# ----------------------------------------------------------------- OOXML helpers
def run(text, bold=False, italic=False, size=None, font=None):
    props = ((f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>' if font else "")
             + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "")
             + (f'<w:sz w:val="{int(size * 2)}"/>' if size else ""))
    return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def rich(text, **kw):
    """**bold** segments inside a paragraph."""
    return "".join(run(part, **(kw | ({"bold": True} if i % 2 else {})))
                   for i, part in enumerate(text.split("**")) if part)


def para(text="", style=None, align=None, extra="", **kw):
    p = (f'<w:pStyle w:val="{style}"/>' if style else "") + extra + \
        (f'<w:jc w:val="{align}"/>' if align else "")
    BODY.append(f"<w:p><w:pPr>{p}</w:pPr>{rich(text, **kw)}</w:p>")


def h1(t):
    para(t, "Heading1")


def h2(t):
    para(t, "Heading2")


def bullets(items):
    for t in items:
        para(t, "Bullet")


def code(text):
    for line in text.strip("\n").split("\n"):
        para(line or " ", "Code")


def page_break():
    BODY.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')


def table(caption, head, rows, widths, note=None):
    COUNT["Table"] += 1
    para(f"**Table {COUNT['Table']}.** {caption}", "Caption", extra="<w:keepNext/>")
    total = 9070
    w = [int(total * x / sum(widths)) for x in widths]
    xml = ['<w:tbl><w:tblPr><w:tblStyle w:val="Grid"/><w:tblW w:w="9070" w:type="dxa"/>'
           '<w:jc w:val="center"/></w:tblPr><w:tblGrid>'
           + "".join(f'<w:gridCol w:w="{x}"/>' for x in w) + "</w:tblGrid>"]
    for r, row in enumerate([head] + rows):
        trpr = "<w:cantSplit/>" + ("<w:tblHeader/>" if r == 0 else "")
        xml.append(f"<w:tr><w:trPr>{trpr}</w:trPr>")
        for c, cell in enumerate(row):
            shade = '<w:shd w:val="clear" w:fill="E7EEF7"/>' if r == 0 else ""
            keep = "<w:keepNext/>" if r < len(rows) else ""
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{w[c]}" w:type="dxa"/>{shade}</w:tcPr><w:p><w:pPr>'
                       f'<w:pStyle w:val="Cell"/>{keep}<w:jc w:val="{"left" if c == 0 else "center"}"/>'
                       f'</w:pPr>{rich(str(cell), bold=r == 0)}</w:p></w:tc>')
        xml.append("</w:tr>")
    BODY.append("".join(xml) + "</w:tbl>")
    para(note or "", "Note")


def figure(path, caption, width_cm=16.0):
    COUNT["Figure"] += 1
    data = path.read_bytes()
    pw, ph = struct.unpack(">II", data[16:24])
    cx = int(width_cm * 360000)
    cy = int(cx * ph / pw)
    IMAGES.append(data)
    n = len(IMAGES)
    BODY.append(
        f'<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline>'
        f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="Figure {n}" descr="{escape(caption)}"/>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{n}" name="image{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="img{n}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
    para(f"**Figure {COUNT['Figure']}.** {caption}", "Caption")


def save():
    ns = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
          'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
          'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
          'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="foot"/>'
            '<w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1418" w:right="1418" w:bottom="1418" '
            'w:left="1418" w:header="708" w:footer="708" w:gutter="0"/><w:titlePg/></w:sectPr>')
    doc = f'<?xml version="1.0" encoding="UTF-8"?><w:document {ns}><w:body>{"".join(BODY)}{sect}</w:body></w:document>'
    footer = (f'<?xml version="1.0" encoding="UTF-8"?><w:ftr {ns}><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
              '<w:fldSimple w:instr="PAGE"><w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>')

    def style(sid, name, ppr="", rpr="", based="Normal", nxt="Normal"):
        return (f'<w:style w:type="paragraph" w:styleId="{sid}"><w:name w:val="{name}"/>'
                f'<w:basedOn w:val="{based}"/><w:next w:val="{nxt}"/><w:qFormat/>'
                f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>")

    font = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri" w:eastAsia="Calibri"/>'
    borders = "".join(f'<w:{s} w:val="single" w:sz="4" w:color="B0B0B0"/>'
                      for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    styles = (
        f'<?xml version="1.0" encoding="UTF-8"?><w:styles {ns}><w:docDefaults><w:rPrDefault><w:rPr>{font}'
        '<w:sz w:val="22"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:pPr>'
        '<w:spacing w:after="140" w:line="264" w:lineRule="auto"/></w:pPr></w:style>'
        + style("Heading1", "heading 1", '<w:keepNext/><w:spacing w:before="320" w:after="160"/><w:outlineLvl w:val="0"/>',
                '<w:b/><w:color w:val="1F3864"/><w:sz w:val="32"/>')
        + style("Heading2", "heading 2", '<w:keepNext/><w:spacing w:before="200" w:after="100"/><w:outlineLvl w:val="1"/>',
                '<w:b/><w:color w:val="1F3864"/><w:sz w:val="26"/>')
        + style("Bullet", "List Bullet", '<w:numPr><w:numId w:val="1"/></w:numPr><w:spacing w:after="80"/>')
        + style("Caption", "caption", '<w:spacing w:before="80" w:after="100"/>', '<w:sz w:val="19"/>')
        + style("Cell", "Table Cell", '<w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/>',
                '<w:sz w:val="17"/>')
        + style("Note", "Table Note", '<w:spacing w:before="60" w:after="160" w:line="240" w:lineRule="auto"/>',
                '<w:i/><w:sz w:val="17"/>')
        + style("Code", "Code", '<w:shd w:val="clear" w:fill="F3F3F3"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:ind w:left="284"/>',
                '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="17"/>')
        + f'<w:style w:type="table" w:styleId="Grid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders>{borders}'
          '</w:tblBorders><w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
          '</w:tblCellMar></w:tblPr></w:style></w:styles>')
    numbering = (f'<?xml version="1.0" encoding="UTF-8"?><w:numbering {ns}><w:abstractNum w:abstractNumId="0">'
                 '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/>'
                 '<w:pPr><w:ind w:left="567" w:hanging="283"/></w:pPr></w:lvl></w:abstractNum>'
                 '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>')
    rt = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
    rels = lambda items: ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                          + "".join(f'<Relationship Id="{i}" Type="{rt}{t}" Target="{g}"/>' for i, t, g in items)
                          + "</Relationships>")
    ct = "application/vnd.openxmlformats-officedocument.wordprocessingml."
    types = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
             + "".join(f'<Override PartName="/word/{p}.xml" ContentType="{ct}{t}+xml"/>' for p, t in
                       (("document", "document.main"), ("styles", "styles"), ("numbering", "numbering"),
                        ("footer1", "footer")))
             + "</Types>")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels([("doc", "officeDocument", "word/document.xml")]))
        z.writestr("word/document.xml", doc)
        z.writestr("word/styles.xml", styles)
        z.writestr("word/numbering.xml", numbering)
        z.writestr("word/footer1.xml", footer)
        z.writestr("word/_rels/document.xml.rels", rels(
            [("sty", "styles", "styles.xml"), ("num", "numbering", "numbering.xml"),
             ("foot", "footer", "footer1.xml")]
            + [(f"img{i}", "image", f"media/image{i}.png") for i in range(1, len(IMAGES) + 1)]))
        for i, data in enumerate(IMAGES, 1):
            z.writestr(f"word/media/image{i}.png", data)


# ----------------------------------------------------------------------- data
SCEN = ["10x10 none", "10x10 medium", "10x10 heavy (unseen)", "6x6 medium (unseen size)",
        "15x15 medium (unseen size)", "20x15 medium (unseen size)"]
SHORT = ["10×10 none", "10×10 medium", "10×10 heavy", "6×6", "15×15", "20×15"]
DF = pd.read_csv(ROOT / "results/online/per_instance.csv")
RUNS = DF.groupby(["method", "scenario", "run"]).gap.mean().groupby(["method", "scenario"])
MEAN, STD, N = RUNS.mean(), RUNS.std(), RUNS.count()
INST = DF.groupby(["method", "scenario", "instance"]).gap.mean()


def cell(m, s):
    return f"{MEAN[m, s]:.2f}" + (f" ± {STD[m, s]:.2f}" if N[m, s] > 1 else "")


def ci(a, b, relative=False):
    d = (100 * (a / b - 1) if relative else a - b).dropna()
    return f"{d.mean():+.1f} ± {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.1f}".replace("-0.0", "0.0")


def gap_table(caption, methods, note=None):
    table(caption, ["Method"] + SHORT, [[label] + [cell(m, s) for s in SCEN] for m, label in methods],
          [2.6, 1, 1, 1, 1, 1, 1], note)


def paired_table(caption, pairs, note=None):
    table(caption, ["First minus second"] + SHORT,
          [[label] + [ci(INST[a, s], INST[b, s]) for s in SCEN] for a, b, label in pairs],
          [2.6, 1, 1, 1, 1, 1, 1], note)


LARGE = pd.read_csv(ROOT / "results/online/large.csv")
LARGE["gap"] = 100 * (LARGE.makespan / LARGE.lower_bound - 1)
seed = LARGE.method.str.extract(r"_s(\d+)", expand=False)
TIMES = LARGE[seed.isna() | (seed == "0")].copy()
TIMES["method"] = TIMES.method.str.replace(r"_s\d+", "", regex=True)
TIMES = TIMES.groupby(["method", "size"]).seconds_per_replan.mean()
LARGE["method"] = LARGE.method.str.replace(r"_s\d+", "", regex=True)
LM = LARGE.groupby(["method", "size", "instance"])[["makespan", "gap"]].mean()


TA = pd.read_csv(ROOT / "results/taillard/per_instance.csv")
TA["gap"] = 100 * (TA.makespan / TA.reference - 1)
TA_SIZES = ["15x15", "20x15", "20x20", "30x15", "30x20", "50x15", "50x20", "100x20"]
TA_SIZE = TA.groupby(["method", "size", "run"]).gap.mean().groupby(["method", "size"]).mean()
TA_INST = TA.groupby(["method", "instance"]).gap.mean()
TA_ALL = TA_INST.groupby("method").mean()

REC = pd.read_csv(ROOT / "results/recovery/per_instance.csv")
REC = REC.groupby(["method", "run"])[["makespan_clean", "makespan_hit", "delay", "absorbed", "recovery"]].mean()
REC = REC.groupby("method").mean()

OFF = {}
for _key, _name in (("static", "random_6x6"), ("dyn", "random_6x6_dyn_b3_l0.3")):
    OFF[_key] = pd.read_csv(ROOT / f"results/offline_6x6/{_name}_summary.csv").set_index("method")


def off(method, key="static"):
    if method not in OFF[key].index:
        return "–"
    r = OFF[key].loc[method]
    spread = f" ± {r['gap_%_std_across_runs']:.2f}" if r.runs > 1 else ""
    return f"{r['gap_%_mean']:.2f}{spread}"


def graph_figure():
    """A 3-job, 3-machine example of the residual heterogeneous graph."""
    route = [[0, 1, 2], [1, 0, 2], [2, 1, 0]]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    mx = {0: 0.7, 1: 2.0, 2: 3.3}
    colours = ["#257de0", "#f47230", "#00b894"]
    for j, r in enumerate(route):
        y = 3.4 - j
        for k, i in enumerate(r):
            ax.plot([k * 1.5 + 0.5, mx[i]], [y, -0.3], color=colours[i], lw=0.9, alpha=0.55, zorder=1)
            if k < 2:
                ax.annotate("", ((k + 1) * 1.5 + 0.26, y), (k * 1.5 + 0.74, y),
                            arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2))
        for k, i in enumerate(r):
            ax.scatter(k * 1.5 + 0.5, y, s=900, color="white", ec=colours[i], lw=2.5, zorder=3)
            ax.text(k * 1.5 + 0.5, y, f"O{j + 1},{k + 1}", ha="center", va="center", fontsize=9, zorder=4)
        ax.text(-0.15, y, f"Job {j + 1}", ha="right", va="center", fontsize=10)
    for i, x in mx.items():
        ax.scatter(x, -0.3, s=1000, marker="s", color=colours[i], zorder=3)
        ax.text(x, -0.3, f"M{i + 1}", ha="center", va="center", color="white", fontsize=10,
                weight="bold", zorder=4)
    ax.set_xlim(-0.8, 4.0)
    ax.set_ylim(-0.75, 3.8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "graph_example.png", dpi=170, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- report
def report():
    bi, sb = "bcexit-hetero + search", "ppoexit-hetero + search"
    mk = lambda m, z: LM.loc[(m, z)].makespan
    vs1 = ci(mk("ppoexit-hetero", "50x20"), mk("CP-SAT 1s", "50x20"), True)
    gain = -(mk("ppoexit-hetero", "50x20") / mk("CP-SAT 1s", "50x20") - 1).mean() * 100
    half = vs1.split("± ")[1]

    # 1. title page
    for _ in range(5):
        para()
    para("Self-Adaptive Graph Reinforcement Learning for Dynamic Job-Shop Scheduling", align="center",
         size=24, bold=True)
    para("Graph Neural Networks + Reinforcement Learning — Project 2", align="center", size=14)
    para("Experimental results report", align="center", size=14, italic=True)
    for _ in range(6):
        para()
    para("**Student:** Nasser Hossam", align="center")
    page_break()

    h1("Abstract")
    para("A job shop must often be rescheduled while it is running, because machines break down and jobs "
         "arrive late. This project studies **online** job-shop scheduling, in which the scheduler learns "
         "of each disruption only when it happens. A heterogeneous graph neural network (GNN) over the "
         "unfinished operations and the machines chooses which job each free machine processes next. It "
         "is trained with Proximal Policy Optimization (PPO) followed by self-improvement on its own "
         "simulated plans, and is compared with dispatching rules, the same agent without a GNN, a GNN "
         "trained only by imitating a solver, and OR-Tools CP-SAT (Perron & Furnon) re-planning at every disruption. All "
         "learned methods were trained on synthetic 10×10 shops with five random seeds and tested on six "
         "scenarios and two large sizes.")
    para(f"On 50×20 shops, the RL-trained GNN produced schedules {gain:.1f} ± {half} % shorter than CP-SAT limited to "
         "1 s per re-plan (mean ± 95 % CI over 10 instances), using about 0.2 s per disruption. It matched "
         "CP-SAT at 5 s and lost at 15 s. Up to 20×15, CP-SAT was better than every learned method. "
         f"Adding policy-guided search reduced the 10×10 medium-disruption gap from {MEAN['ppoexit-hetero', SCEN[1]]:.1f} % "
         f"to {MEAN[sb, SCEN[1]]:.1f} %. The GNN's advantage over a model without message passing was small on "
         "small shops and grew with size. On the 80 Taillard benchmark instances, without retraining, the GNN "
         "policy beat the best dispatching rule on every instance. Self-improvement gave no measurable "
         "test-set gain.")

    h1("1. Introduction and problem definition")
    h2("1.1 Motivation")
    para("In a job shop, each job visits machines in its own fixed order, and each machine processes one "
         "operation at a time. Minimising the time at which the last job finishes (the makespan) is NP-hard. "
         "Real shops add uncertainty: a schedule that was good at the start of a shift can be poor after a "
         "breakdown or an urgent order. Re-solving with an optimiser works well when there is time to wait, "
         "but the computing time grows quickly with shop size. A learned dispatching policy answers in "
         "milliseconds to fractions of a second, so the practical question is when that speed is worth the "
         "loss in solution quality.")
    h2("1.2 Objective and research questions")
    para("The objective is to build and honestly evaluate a graph RL scheduler for a job shop with hidden "
         "machine breakdowns and late job arrivals. The research questions are:")
    bullets(["**RQ1.** Does a learned GNN policy beat dispatching rules, and how close does it come to CP-SAT re-planning?",
             "**RQ2.** Does the graph encoder help compared with the same agent without message passing?",
             "**RQ3.** How does reinforcement learning compare with imitating the solver?",
             "**RQ4.** Does the policy generalise to unseen shop sizes and heavier disruption?",
             "**RQ5.** Is there a regime in which the learned policy is preferable to a time-limited solver?"])
    h2("1.3 Scope")
    para("The study uses a synthetic simulator with deterministic processing times. It does not cover job "
         "priorities, due dates or tardiness, flexible machine assignment, or real factory data. The method "
         "combines existing components (a disjunctive-graph GNN, PPO and expert iteration); no new "
         "algorithm is claimed. The emphasis is on a clean online information model and on careful "
         "comparison.")

    h1("2. Related work")
    para("**Scheduling heuristics.** Priority dispatching rules remain common in practice because they are "
         "instant and easy to explain. Giffler and Thompson (1960) gave the conflict-set construction of "
         "active schedules that is used here to decide when a machine may wait. Fisher and Thompson (1963) "
         "showed early that combining dispatching rules can beat any single rule. Taillard (1993) introduced "
         "the widely used random benchmark generator whose style this project follows. Surveys of dynamic "
         "scheduling, such as Ouelhadj and Petrovic (2009), distinguish reactive, predictive-reactive and "
         "robust approaches; the CP-SAT baseline here is predictive-reactive.")
    para("**Graph neural networks.** GNNs compute node representations by exchanging messages along edges "
         "(Scarselli et al., 2009; Gilmer et al., 2017). Xu et al. (2019) analysed their expressive power and "
         "proposed the Graph Isomorphism Network, and Veličković et al. (2018) introduced attention over "
         "neighbours. Because the same weights are applied at every node, one model can be run on graphs of "
         "different sizes, which is what allows training on 10×10 and testing on 50×20.")
    para("**Learning to schedule.** Zhang et al. (2020) formulated job-shop dispatching as a Markov decision "
         "process on the disjunctive graph, with a GNN policy trained by PPO and a reward based on the change "
         "of a makespan lower bound; the reward and graph idea used here follow their work. Park et al. (2021) "
         "also combined GNN representation learning with RL for job-shop scheduling, and Song et al. (2023) "
         "extended graph RL to the flexible job shop with a heterogeneous graph. Kool et al. (2019) showed for "
         "routing that sampling many solutions from a trained policy improves quality. Expert iteration "
         "(Anthony et al., 2017) alternates search guided by a policy with supervised training on the search "
         "results, which is the idea behind the self-improvement stage.")
    para("**PPO.** Schulman et al. (2017) proposed PPO, an actor-critic method that limits the size of each "
         "policy update with a clipped objective. It is used with action masking so that infeasible jobs "
         "have zero probability.")

    h1("3. Dataset and graph construction")
    h2("3.1 Data source")
    para("All instances are generated by the project code; no external dataset is used, so no third-party "
         "licence applies. Each job visits every machine once in a random order, with integer processing "
         "times drawn uniformly from 1 to 99 (the style of Taillard, 1993). Public benchmark files can be "
         "loaded by the code, but **no public benchmark results are reported**.")
    h2("3.2 Disruptions")
    bullets(["**Late jobs:** a chosen fraction of jobs receives a release time drawn from the first half of a simple makespan lower bound.",
             "**Breakdowns:** random machine, random start in the same window, repair time uniform in 20–100. Overlapping windows on a machine are merged.",
             "**Training distribution:** 0–6 breakdowns and 0–50 % late jobs, drawn independently for each instance."])
    h2("3.3 Splits")
    table("Data splits. Each uses its own random seed, so no instance is shared.",
          ["Split", "Seed", "Content", "Use"],
          [["Training", "run seed 0–4", "fresh 10×10 instances", "PPO, imitation, self-improvement"],
           ["Validation", "12345", "128 disrupted 10×10", "checkpoint selection"],
           ["Test", "777000 + scenario", "6 scenarios, 30–100 each", "Tables 6–9"],
           ["Large test", "888000 + size", "15 (30×20), 10 (50×20)", "Table 10, Figure 4"]],
          [1.2, 1.6, 2.2, 2.6])
    h2("3.4 Graph definition")
    para("At each decision the state is a **residual heterogeneous graph**. It contains a node for every "
         "unfinished (waiting or running) operation of an arrived job and a node for every machine. Finished "
         "operations and jobs that have not arrived are removed. Messages flow from the job predecessor to an "
         "operation, from the job successor to an operation, from operations to their machine (mean), and from "
         "the machine back to its operations. The graph is dynamic: nodes disappear as work finishes and "
         "appear when jobs arrive.")
    figure(FIG / "graph_example.png", "Example graph for 3 jobs and 3 machines: operation nodes (circles, "
           "coloured by required machine), machine nodes (squares), job-order links (arrows) and "
           "operation–machine links (lines).", 12.5)
    table("Node features (12 per operation, 7 per machine). Times are scaled by the mean processing time or "
          "a makespan scale.", ["Node", "Features"],
          [["Operation", "running; selectable now; reserved; remaining processing time; earliest start; remaining work of the job; "
            "fraction of the job's operations left; job lower bound relative to the horizon; waiting time; its machine's "
            "availability, failure flag and lower bound"],
           ["Machine", "time until available; broken; known remaining load; lower bound relative to the horizon; "
            "number of waiting operations; queue length now; reserved flag"]], [1, 6])
    h2("3.5 Limitations of the data")
    para("Uniform processing times and independent random breakdowns are simpler than real shop data, where "
         "routes are correlated, setups exist and failures depend on machine age and use. Results should not "
         "be read as evidence about a particular factory.")

    h1("4. Methodology")
    h2("4.1 Decision process")
    table("Definition of the decision process.", ["Element", "Definition"],
          [["State / observation", "Residual graph built only from known information: arrived jobs and started breakdowns. The repair time is known once a machine fails."],
           ["Action", "When a machine is free and a job is waiting, choose the job it processes next. A job still running elsewhere may be chosen if it arrives before any candidate could finish (Giffler–Thompson conflict set); the machine is then reserved."],
           ["Transition", "The clock advances to the next decision. A breakdown pauses the running operation, which resumes after the repair. Each step commits one operation."],
           ["Reward", "Decrease of a makespan lower bound computed from known information, divided by a scale. The sum over an episode equals (LB₀ − makespan) / scale."],
           ["Discount", "γ = 1"],
           ["Termination", "All operations of all jobs have been started and completed."],
           ["Feasibility", "Infeasible jobs are masked (probability zero). An independent validator checks every test schedule."],
           ["Environment", "Synthetic simulator, vectorised in NumPy."]], [1.5, 5.5])
    para("Allowing a machine to wait matters. A first version used non-delay dispatching, where a free "
         "machine must start any waiting job. GNN + PPO (seed 0) then reached a validation makespan of "
         "998.7, against 965.9 after reservations were added.")
    h2("4.2 GNN architecture")
    para("Operation and machine features are embedded into 64 dimensions and passed through three "
         "heterogeneous message-passing layers. Each layer updates machines from the mean of their "
         "operations, then updates operations from their predecessor, successor and machine, using "
         "two-layer perceptrons with residual connections and layer normalisation. The **actor** scores each "
         "job from the embedding of its next operation joined with a global vector (mean over operations and "
         "mean over machines); infeasible jobs are masked before the softmax. The **critic** estimates the "
         "value from the global vector.")
    code("""
features -> linear embedding (64)  ->  3 x [ ops -> machines (mean)
                                             pred, succ, machine -> op ]
         -> actor:  [op embedding of each job | global] -> masked softmax
         -> critic: [global] -> value
""")
    para("The **MLP baseline** removes all message passing but keeps the same features, including the state "
         "of each operation's machine, and the same global mean pooling. It is therefore an informed "
         "baseline rather than a weak one. Two ablations remove only the job links or only the machine links.")
    h2("4.3 Training")
    para("**PPO.** 32 parallel environments, 300 iterations of complete episodes. Advantages are computed "
         "with generalised advantage estimation over real decisions only; forced moves (one feasible job) "
         "are skipped and their rewards credited to the previous decision.")
    para("**Self-improvement.** Starting from the PPO policy, each of six rounds schedules 256 new instances "
         "with policy-guided search, keeps the last four rounds in a buffer and trains the network to repeat "
         "the decisions of the best plans. No solver is involved, so the whole pipeline learns from "
         "simulated makespans only. This is the proposed method, called **GNN, RL** in the tables.")
    para("**Imitation (GNN without RL).** CP-SAT re-plans 600 training instances (3 s per solve), and the "
         "network is trained for 30 epochs to choose the operation that comes first in the current plan. "
         "Self-improvement can also start from this policy.")
    h2("4.4 Policy-guided search")
    para("Search uses the policy to plan at decision time without seeing the future:")
    code("""
whenever a job arrives or a breakdown starts:
    world <- copy of the shop with hidden jobs and future breakdowns removed
    simulate K completions of world with the policy (1 greedy, K-1 sampled)
    plan  <- the completion with the smallest makespan
follow plan until something new is revealed
""")
    para("K = 16 for the six scenarios and K = 8 for large shops.")

    h1("5. Experimental setup")
    h2("5.1 Methods compared")
    table("Methods and baselines.", ["Method", "GNN", "RL", "Role"],
          [["Dispatching rules: SPT, LPT, MWKR, MOPNR, FIFO, FDD/MWKR, random", "no", "no", "heuristic baselines"],
           ["MLP, RL (with and without search)", "no", "yes", "RL baseline without GNN"],
           ["GNN, imitation (with and without search)", "yes", "no", "GNN baseline without RL"],
           ["GNN, RL (with and without search)", "yes", "yes", "proposed method"],
           ["GNN without job links / machine links", "partial", "no", "ablation"],
           ["Untrained GNN + search", "yes", "no", "control for the effect of sampling"],
           ["CP-SAT re-planning", "no", "no", "optimiser with the same information"]], [4, 0.8, 0.8, 2.6])
    h2("5.2 Hyperparameters")
    table("Main hyperparameters. The same values were used for GNN and MLP models.", ["Setting", "Value"],
          [["Network", "hidden size 64, 3 layers"],
           ["PPO", "32 environments, 300 iterations, learning rate 3e-4 decaying to 10 %, 3 epochs, minibatch 256, GAE λ 0.98, clip 0.2, entropy 0.005, value weight 0.5, gradient clip 0.5"],
           ["Self-improvement", "6 rounds × 256 instances, 16 samples, buffer of 4 rounds, 4 epochs, learning rate 3e-4, batch 512"],
           ["Imitation", "600 instances, 30 epochs, learning rate 1e-3 with cosine decay, batch 512"],
           ["CP-SAT", "4 workers; 10 s per solve in the scenarios; 1, 5 or 15 s on large shops (more time if no plan is found)"]], [1.6, 5.4])
    h2("5.3 Evaluation protocol")
    para("The main metric is the **gap to the hindsight optimum**: makespan divided by the CP-SAT makespan "
         "when all arrivals and breakdowns are known in advance, minus one. No online method can generally "
         "reach it. At 15×15 and 20×15 it was proven optimal for only 19 of 30 and 4 of 30 instances, so the "
         "best known schedule is used and true gaps may be somewhat larger. For large shops no optimum is "
         "available; gaps there are relative to a simple lower bound and overstate the true distance.")
    para("Each learned method was trained with seeds 0–4. Tables report the mean ± standard deviation **across "
         "seeds**. Differences between methods are paired over test instances after averaging seeds, with 95 % "
         "confidence intervals **across instances**. Policy checkpoints were chosen on the validation set only.")
    h2("5.4 Hardware and software")
    para("Python 3.12, PyTorch, Gymnasium, OR-Tools CP-SAT, NumPy, pandas and matplotlib. Seed 0 was trained "
         "on a laptop CPU (Intel i7-6700HQ) and seeds 1–4 on Kaggle GPUs (T4). Large-shop computing times are "
         "taken from the seed 0 run, so that the policy and CP-SAT are timed on the same laptop. The final "
         "scenario evaluation, including imitation-plus-search for seeds 1–4, was run on a second computer; "
         "this affects no time reported for the online scenarios or large shops. That second computer (Intel "
         "i5-13420H, CPU only) also ran the Taillard and recovery tests and trained seeds 1–4 of the 6×6 study.")

    h1("6. Results and analysis")
    h2("6.1 Comparison with baselines")
    gap_table("Gap to the hindsight optimum (%), lower is better; mean ± std over five seeds.",
              [("CP-SAT re-planning", "CP-SAT re-planning"), (bi, "GNN, imitation + search"),
               (sb, "**GNN, RL + search**"), ("ppoexit-mlp + search", "MLP, RL + search"),
               ("bc-hetero", "GNN, imitation"), ("ppoexit-hetero", "**GNN, RL**"),
               ("bc-mlp", "MLP, imitation"), ("ppoexit-mlp", "MLP, RL"),
               ("untrained + search", "Untrained + search"), ("FDD/MWKR", "FDD/MWKR (best rule)"),
               ("MWKR", "MWKR"), ("MOPNR", "MOPNR"), ("FIFO", "FIFO"), ("RANDOM", "Random"),
               ("SPT", "SPT"), ("LPT", "LPT")],
              "Rows without ± are deterministic or use a single run.")
    figure(FIG / "online_gaps.png", "Gap per scenario: mean over five seeds with 95 % CI over test instances.")
    para("**RQ1.** Every trained policy is clearly better than the best dispatching rule in every scenario. "
         "The untrained network with the same search is worse than the best rule everywhere except 6×6, so "
         "the gain comes from learning and not only from trying many plans. CP-SAT re-planning remains better "
         "than every learned method on these sizes.")
    paired_table("Paired differences in gap points (negative: the first method is better), 95 % CI.",
                 [("ppoexit-hetero", "ppoexit-mlp", "GNN − MLP (RL)"),
                  (sb, "ppoexit-mlp + search", "GNN − MLP (RL + search)"),
                  ("ppoexit-hetero", "bc-hetero", "RL − imitation"),
                  (sb, bi, "RL − imitation (search)"),
                  (sb, "ppoexit-hetero", "search − no search"),
                  (sb, "CP-SAT re-planning", "RL + search − CP-SAT")])
    para("**RQ2.** Without search, the GNN beats the MLP in all six scenarios, although the margin on 10×10 "
         "medium is within noise. With search, the two are equal on 10×10 medium and the GNN is ahead on "
         "15×15 and 20×15. The graph therefore matters more as shops grow.")
    para("**RQ3.** RL without a solver comes close to imitating one. Acting greedily it is slightly worse on "
         "10×10 and indistinguishable at the larger unseen sizes. With search, imitation is slightly ahead on "
         "10×10 and 6×6 and RL is ahead on 20×15. Since imitation needs a solver to produce labels and RL does "
         "not, the choice depends on whether a good solver is available for training.")
    h2("6.2 Ablation")
    gap_table("Ablation of the graph (imitation training, no search).",
              [("bc-hetero", "Full graph"), ("bc-nojob", "Without job links"),
               ("bc-nomach", "Without machine links"), ("bc-mlp", "No message passing")])
    paired_table("Cost of removing links (gap points added to the full model), 95 % CI.",
                 [("bc-nojob", "bc-hetero", "no job links"), ("bc-nomach", "bc-hetero", "no machine links"),
                  ("bc-mlp", "bc-hetero", "no message passing")])
    para("Both kinds of link carry useful information: removing either raises the gap in most scenarios. The "
         "ablation was run with imitation training only, which is much cheaper than RL, so it shows the value "
         "of the links for representing the state and not their effect on RL training.")
    para("A second ablation concerns training. Self-improvement changed the test gap of the PPO policy by "
         f"{ci(INST['ppoexit-hetero', SCEN[1]], INST['ppo-hetero', SCEN[1]])} points on 10×10 medium and was within "
         "noise in all scenarios. PPO fine-tuning of the imitation policy also gave no gain. These are "
         "negative results: the added training stages were not worth their cost at this budget.")
    h2("6.3 Generalisation and robustness")
    para("**RQ4.** Models trained on 10×10 with up to six breakdowns were tested with ten breakdowns and half "
         "the jobs late, and on 6×6, 15×15, 20×15, 30×20 and 50×20 shops. Under heavier disruption the gaps "
         "stay close to the medium scenario. Across sizes the policies keep a clear lead over the rules, but "
         "their gap to the hindsight optimum is larger at 15×15 and 20×15 than at 10×10, while CP-SAT's gap "
         "does not grow at these sizes.")
    figure(FIG / "online_gantt.png", "Executed schedules on one unseen 6×6 instance (seed 0 policy). This is an "
           "illustration of a single instance, not evidence of average performance.", 14.5)
    h2("6.4 Large shops under a time limit")
    rows = [(m, label) for m, label in
            [("CP-SAT 1s", "CP-SAT, 1 s per re-plan"), ("CP-SAT 5s", "CP-SAT, 5 s"), ("CP-SAT 15s", "CP-SAT, 15 s"),
             ("ppo-mlp", "MLP, PPO"), ("bc-hetero", "GNN, imitation"), ("FDD/MWKR", "FDD/MWKR")]]
    table("Makespan of GNN, RL (no search) relative to each method (%), negative: GNN is better; mean ± 95 % "
          "CI over instances; and that method's computing time per re-plan.",
          ["Compared with", "30×20 makespan", "50×20 makespan", "30×20 time (s)", "50×20 time (s)"],
          [[label] + [ci(mk("ppoexit-hetero", z), mk(m, z), True) + " %" for z in ("30x20", "50x20")]
           + [f"{TIMES[m, z]:.2f}" for z in ("30x20", "50x20")] for m, label in rows],
          [2.4, 1.5, 1.5, 1.2, 1.2],
          f"GNN, RL itself needs {TIMES['ppoexit-hetero', '30x20']:.2f} s (30×20) and "
          f"{TIMES['ppoexit-hetero', '50x20']:.2f} s (50×20) per re-plan.")
    figure(FIG / "online_reaction_time.png", "Schedule quality against computing time on large shops. The search "
           "point is a single seed.")
    para("**RQ5.** At 50×20 the RL-trained GNN is better than CP-SAT limited to 1 s, equal to CP-SAT at 5 s and "
         "worse than CP-SAT at 15 s, while using about a fifth of a second. At 30×20 it only ties CP-SAT at "
         "1 s. The learned policy is therefore useful only for large shops where an answer is needed almost "
         "immediately. Search improves the policy's schedules but takes seconds, at which point CP-SAT is "
         "competitive or better.")
    h2("6.5 Computational cost")
    table("Time per decision and per CP-SAT re-plan in the six scenarios. CP-SAT times are from the laptop; "
          "single-decision policy latency was a few milliseconds on a CPU.",
          ["", "10×10 medium", "6×6", "15×15", "20×15"],
          [["CP-SAT seconds per re-plan", "0.06", "0.02", "0.79", "3.75"]], [2.6, 1, 1, 1, 1])
    table("Approximate training time per seed (minutes).", ["Model", "Laptop CPU (seed 0)", "Kaggle GPU (mean of seeds 1–4)"],
          [["GNN, PPO", "42", "8"], ["GNN, self-improvement", "110", "29"], ["GNN, imitation (with expert data)", "32", "9"],
           ["MLP, PPO", "12", "6"], ["MLP, self-improvement", "24", "23"]], [3, 2, 2.4],
          "Runs shared the machine two at a time, so these are not precise benchmarks.")
    h2("6.6 Public benchmark: Taillard instances")
    para("The policies trained on random 10×10 shops were run without retraining on the 80 Taillard instances "
         "(ta01–ta80), which are static. The gap is to the best known makespan listed in JSPLIB. JSPLIB lists "
         "none for ta71–ta80 (the 100×20 group), where a simple lower bound is used; this can only overstate "
         "the gap. Search samples 8 plans and CP-SAT has 10 s per instance on 4 threads.")
    table("Taillard: mean gap to the best known makespan (%), lower is better; learned methods over five seeds.",
          ["Method", "15×15", "20×15", "20×20", "30×15", "30×20", "50×15", "50×20", "100×20", "All"],
          [[label] + [f"{TA_SIZE[m, z]:.1f}" for z in TA_SIZES] + [f"{TA_ALL[m]:.1f}"] for m, label in
           [("CP-SAT 10s", "CP-SAT, 10 s"), (sb, "GNN, RL + search"), (bi, "GNN, imitation + search"),
            ("bc-hetero", "GNN, imitation"), ("ppoexit-hetero", "**GNN, RL**"), ("bc-mlp", "MLP, imitation"),
            ("ppoexit-mlp", "MLP, RL"), ("FDD/MWKR", "FDD/MWKR"), ("MWKR", "MWKR")]],
          [2.6] + [0.75] * 9)
    para(f"The GNN policy beats the best rule on all 80 instances (RL, no search: "
         f"{ci(TA_INST['FDD/MWKR'], TA_INST['ppoexit-hetero']).lstrip('+')} gap points, 95 % CI). The graph matters "
         f"much more here than on the project's own test sets: the MLP is worse than the GNN by "
         f"{ci(TA_INST['ppoexit-mlp'], TA_INST['ppoexit-hetero']).lstrip('+')} points with RL training. CP-SAT is far "
         "better on the small instances. From 50×20 upwards the searched policies match or beat its 10 s result, "
         "and on 100×20 even the policy without search does, in about 6 s on a laptop CPU (Intel i5-13420H). Search takes about "
         "40 s there, so that comparison does not use equal time budgets.")
    h2("6.7 Recovery after a single breakdown")
    para("To measure recovery, 100 new 10×10 shops were each run with and without one breakdown (random machine, "
         "start in the first half of the makespan lower bound, repair 20–100 time units). **Delay** is the "
         "increase in makespan. **Absorbed** is the share of shops that finish no later. **Recovery time** is the "
         "time after the repair until the shop has completed as many operations as it would have without the "
         "breakdown.")
    table("Recovery after one breakdown (means; learned methods over five seeds).",
          ["Method", "Makespan without", "Makespan with", "Delay", "Absorbed", "Recovery time"],
          [[label, f"{REC.makespan_clean[m]:.0f}", f"{REC.makespan_hit[m]:.0f}", f"{REC.delay[m]:.1f}",
            f"{100 * REC.absorbed[m]:.0f} %", f"{REC.recovery[m]:.1f}"] for m, label in
           [("CP-SAT re-planning", "CP-SAT re-planning"), (bi, "GNN, imitation + search"),
            (sb, "GNN, RL + search"), ("bc-hetero", "GNN, imitation"), ("ppoexit-hetero", "**GNN, RL**"),
            ("ppoexit-mlp", "MLP, RL"), ("FDD/MWKR", "FDD/MWKR"), ("MWKR", "MWKR")]],
          [2.4, 1.2, 1.2, 0.8, 1, 1.1])
    para("A small delay does not mean a good schedule. The dispatching rules are delayed least because their "
         "long schedules contain idle time that absorbs the breakdown. CP-SAT re-planning is delayed most, "
         "because its schedules are tight, but still finishes first. The GNN shows no recovery advantage over "
         "the MLP.")
    h2("6.8 Earlier offline study (6×6)")
    para("Before the online study, an offline version was built in which all release times and breakdowns are "
         "known at the start. It uses a disjunctive graph, a Graph Isomorphism Network and left-shift "
         "insertion. Learned methods were trained with five seeds. CP-SAT solved all 100 test instances "
         "optimally.")
    table("Offline 6×6 gap to optimal (%), mean ± std over five seeds; 100 test instances.",
          ["Method", "Greedy", "Best-of-32", "Unseen disruptions, greedy"],
          [[label, off(f"{m} (greedy)" if m.islower() or "_" in m else m),
            off(f"{m} (best-of-32)"), off(f"{m} (greedy)" if "_" in m else m, "dyn")] for m, label in
           [("bcppo-gin_6x6", "BC + PPO fine-tune"), ("bc-gin_6x6", "GNN behaviour cloning"),
            ("gin_6x6", "GNN + PPO"), ("FDD/MWKR", "FDD/MWKR"), ("mlp_6x6", "MLP + PPO"),
            ("RANDOM", "Random")]],
          [3, 1.5, 1.5, 2])
    para("Imitation followed by PPO beats the best rule in all five seeds. PPO with the graph alone does not. "
         "The graph helps greedy decisions, but with 32 samples the GNN and MLP policies are about equal.")

    h1("7. Discussion and limitations")
    h2("7.1 Where the method fails")
    bullets(["On small and medium shops the solver is both fast enough and clearly better; a learned policy has no practical use there.",
             "Greedy policies lose several points to their own search version, so single decisions are often poor even when the plan is recoverable.",
             "Quality relative to the hindsight optimum degrades at larger unseen sizes.",
             "Reservations are never cancelled, so a breakdown that delays the awaited job can leave a machine idle."])
    h2("7.2 Threats to validity")
    bullets(["Five seeds give only a rough estimate of training variability.",
             "The large-shop test has 10–15 instances per size, and the crossover with CP-SAT depends on the hardware and the number of solver workers.",
             "Hyperparameters were not searched systematically. The simulator design was revised after looking at validation results.",
             "Seeds were trained on two kinds of hardware, so seed 0 and seeds 1–4 are not bit-for-bit comparable.",
             "Many paired comparisons are reported without correction for multiple testing; small differences should be read with caution."])
    h2("7.3 What was not measured")
    para("The assignment also suggests total tardiness and machine utilisation. These were not measured: "
         "instances have no due dates. Recovery was measured for a single breakdown only (section 6.7). Feasibility "
         "was checked rather than measured as a rate: every evaluated schedule had to pass the validator.")
    h2("7.4 Practical and ethical considerations")
    para("This is an educational simulator study, not a deployable scheduler. A real deployment would need "
         "safety interlocks, human override, uncertain processing times and monitoring for shifts in the "
         "work mix. Automated dispatching also changes the work of human planners, who should be able to see "
         "and overrule its choices.")

    h1("8. Conclusion and future work")
    para("A graph RL dispatcher trained only on simulated 10×10 shops handles hidden disruptions, beats "
         "dispatching rules at every tested size and, on 50×20 shops with a one-second limit, beats solver "
         "re-planning. The solver wins whenever it is given enough time. Planning at decision time was the "
         "largest single improvement, the graph encoder mattered more as shops grew, and two extra training "
         "stages did not help.")
    para("Useful next steps are: train on a mix of shop sizes; warm-start CP-SAT with the policy's plan; add "
         "uncertain processing times, due dates and tardiness; and test other public benchmarks with "
         "disruptions added.")

    h1("References")
    for ref in [
        "Anthony, T., Tian, Z., & Barber, D. (2017). Thinking fast and slow with deep learning and tree search. Advances in Neural Information Processing Systems, 30, 5360–5370.",
        "Fisher, H., & Thompson, G. L. (1963). Probabilistic learning combinations of local job-shop scheduling rules. In J. F. Muth & G. L. Thompson (Eds.), Industrial Scheduling (pp. 225–251). Prentice-Hall.",
        "Giffler, B., & Thompson, G. L. (1960). Algorithms for solving production-scheduling problems. Operations Research, 8(4), 487–503.",
        "Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., & Dahl, G. E. (2017). Neural message passing for quantum chemistry. Proceedings of the 34th International Conference on Machine Learning, PMLR 70, 1263–1272.",
        "Kool, W., van Hoof, H., & Welling, M. (2019). Attention, learn to solve routing problems! International Conference on Learning Representations.",
        "Ouelhadj, D., & Petrovic, S. (2009). A survey of dynamic scheduling in manufacturing systems. Journal of Scheduling, 12(4), 417–431.",
        "Park, J., Chun, J., Kim, S. H., Kim, Y., & Park, J. (2021). Learning to schedule job-shop problems: representation and policy learning using graph neural network and reinforcement learning. International Journal of Production Research, 59(11), 3360–3377.",
        "Perron, L., & Furnon, V. OR-Tools [software]. Google. https://developers.google.com/optimization",
        "Scarselli, F., Gori, M., Tsoi, A. C., Hagenbuchner, M., & Monfardini, G. (2009). The graph neural network model. IEEE Transactions on Neural Networks, 20(1), 61–80.",
        "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.",
        "Song, W., Chen, X., Li, Q., & Cao, Z. (2023). Flexible job-shop scheduling via graph neural network and deep reinforcement learning. IEEE Transactions on Industrial Informatics, 19(2), 1600–1610.",
        "Taillard, E. (1993). Benchmarks for basic scheduling problems. European Journal of Operational Research, 64(2), 278–285.",
        "Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. International Conference on Learning Representations.",
        "Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). How powerful are graph neural networks? International Conference on Learning Representations.",
        "Zhang, C., Song, W., Cao, Z., Zhang, J., Tan, P. S., & Xu, C. (2020). Learning to dispatch for job shop scheduling via deep reinforcement learning. Advances in Neural Information Processing Systems, 33, 1621–1632."]:
        para(ref, extra='<w:ind w:left="567" w:hanging="567"/>', size=10)

    h1("Appendix: reproducibility")
    para("Commands, run from the repository root:")
    code("""
pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_online_experiments.py --seeds 0 1 2 3 4
python evaluate_online.py --models "runs/on-*_10x10_s*/best.pt" \\
       --search "runs/on-*exit-*_10x10_s*/best.pt"
python evaluate_large.py --models <best.pt of each model and seed>
python scripts/download_benchmarks.py --all-taillard
python evaluate_taillard.py
python evaluate_recovery.py
python evaluate.py --samples 32 --models "runs/*_6x6_s*/best.pt" --out results/offline_6x6
python evaluate.py --samples 32 --breakdowns 3 --late_frac 0.3 --models "runs/*_6x6_s*/best.pt" \\
       --out results/offline_6x6
python scripts/summarize_seeds.py
python scripts/plot_online.py
python scripts/make_report.py
""")
    para("Each run folder stores its configuration, training log and best checkpoint. **Attribution:** the "
         "project code and this report were written with AI assistance (Claude). The libraries listed in "
         "Section 5.4 are open source; the problem formulation follows Zhang et al. (2020), and the "
         "implementation is independent.")


if __name__ == "__main__":
    graph_figure()
    report()
    save()
    print("wrote", OUT, "tables", COUNT["Table"], "figures", COUNT["Figure"])
