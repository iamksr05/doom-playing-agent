"""Rebuild the selected agent's two-page PDF with ReportLab (authoring only)."""
from pathlib import Path
import json

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/pdf/project_brief.pdf"
D = ROOT / "training/results/side_room/router"
ink, teal, grey = "#182B33", "#00685D", "#425861"
story = []


def read(name):
    return json.loads((D / name).read_text())


def para(text, size=11, leading=15, color=ink, font="Helvetica", after=7):
    style = ParagraphStyle("_", fontName=font, fontSize=size, leading=leading, textColor=colors.HexColor(color))
    story.extend([Paragraph(text, style), Spacer(1, after)])


def heading(text):
    story.append(Spacer(1, 5))
    para(text, 14, 18, teal, "Helvetica-Bold", 5)


def table(header, rows, widths):
    def cell(text, first, top):
        style = ParagraphStyle("_", fontName="Helvetica-Bold" if top else "Helvetica",
                               fontSize=10, leading=13, alignment=0 if first else TA_RIGHT,
                               textColor=colors.white if top else colors.HexColor(ink))
        return Paragraph(str(text), style)
    data = [[cell(t, j == 0, i == 0) for j, t in enumerate(row)] for i, row in enumerate([header, *rows])]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(teal)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EEF4F3"), colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([t, Spacer(1, 9)])


def frame(c, doc):
    w, h = A4
    c.setTitle("Can It Play DOOM? | Yugaantar DevForge")
    c.setFillColor(colors.HexColor(teal))
    c.setFont("Helvetica-Bold", 9)
    c.drawString(45, h-32, "YUGAANTAR DEVFORGE   /   TRACK 1")
    c.setFillColor(colors.HexColor(grey))
    c.drawRightString(w-45, h-32, "PROJECT BRIEF")
    c.setStrokeColor(colors.HexColor("#C3D5D0"))
    c.line(45, h-40, w-45, h-40)
    c.line(45, 39, w-45, 39)
    c.setFont("Helvetica", 9)
    url = "https://github.com/iamksr05/doom-playing-agent"
    c.drawString(45, 25, "github.com/iamksr05/doom-playing-agent")
    c.linkURL(url, (45, 21, 238, 36))
    c.drawRightString(w-45, 25, f"{doc.page} / 2")


def rate(x, n):
    return f"{x}/{n} ({100*x/n:.1f}%)"


def main():
    final = json.loads((ROOT/"docs/project/FINAL_RESULTS.json").read_text())
    decision = read("decision.json")
    base, new = decision["fresh"]["baseline"], decision["fresh"]["candidate"]
    random = read("fresh_random.json")["tasks"]
    para("Can It Play DOOM?", 30, 35, ink, "Helvetica-Bold")
    para("Learning when to explore for a key", 18, 22, teal, after=12)
    para("Two compact PPO policies learn different behaviors. A small trained classifier remembers which kinds of objects the agent has sensed and selects a policy for each decision. On 32 reserved layouts this design reached 608 exits in 640 episodes, up from 553 for the previous single policy.")

    heading("How one decision reaches the game")
    para("<b>Sense.</b> ViZDoom runs the level. The official wrapper provides 64 ray distances, ray hit types, player vitals and visible entities. Each actor reads 465 numbers from the rays and vitals.")
    para("<b>Remember and choose.</b> The router keeps 20 presence indicators for ray categories, key inventory and visible entity classes observed in the episode. A linear classifier reads their running maxima and selects one of two learned actors. Reset clears that history.")
    para("<b>Act.</b> The selected actor supplies nine probabilities. PyTorch samples the buttons and the wrapper holds them for four ticks. All 154,942 parameters load once from a bundled checkpoint. The policy runs offline using official observations.")

    heading("Training and design choice")
    para("The custom PPO loop uses 512-decision rollouts, four update epochs, minibatches of 128 and clipping at 0.2. An actor learns button probabilities. A critic estimates future return so training can compare an action's outcome with its expectation.")
    para("The side-room curriculum added 48 layouts where the key sits beyond a side passage and 24 ordinary-door layouts to 296 prior practice layouts. Two 65,536-decision runs completed 756 episodes. Rewards included exit +1, first key +0.55 and a passable locked door after pickup +0.5. One resulting expert reached 18/20 on the starter map. The other selected expert came from earlier broad-map PPO training.")
    para("To fit the router, we collected one rollout per practice layout using a randomly chosen expert. The training manifest supplied the progression label for 8,758 sampled sensor histories. Only the learned weights and episode-local sensory history are needed during play.")

    story.append(PageBreak())
    para("Measured performance", 26, 30, ink, "Helvetica-Bold")
    para("Each pair used the same layouts and seeds. A win required an engine-confirmed exit within 2,100 ticks. The starter result counts 20 episodes on one map.", after=9)
    table(["Evaluation", "Previous policy", "Selected policy"], [
        ["Starter map", rate(7,20), rate(decision["starter"],20)],
        ["24 validation layouts", rate(423,480), rate(decision["validation"],480)],
        ["32 reserved layouts", rate(sum(base.values()),640), rate(sum(new.values()),640)],
        ["10 earlier mixed layouts", rate(195,200), rate(190,200)]], [166, 155, 155])
    heading("Reserved layouts by task")
    table(["Task (160 episodes each)", "Random", "Previous", "Selected"], [
        [title, random[k]["exit"], base[k], new[k]] for k,title in [
            ("combat","Combat"),("navigation","Navigation"),("progression","Key progression"),("unlocked_door","Ordinary doors")]], [179,94,98,105])
    para("The selected policy won 66 episodes that the previous policy lost and lost 11 that the previous policy won. The largest net gain was on ordinary doors. On the earlier mixed suite, key progression fell from 37/40 to 31/40.")
    heading("Selection and limits")
    para("The starter and validation suites were reused during development. We froze the router before evaluation. It cleared the requirements of 16/20 starter exits and 433/480 validation exits, then improved on all four reserved task groups. The reserved maps come from our procedural generator. Results on the organizers' hidden difficulty tiers and their weighted scoring system are unknown.")
    heading("Verify this submission")
    para("The repository includes PPO updates, training rewards, layout hashes, episode seeds, starter replays, the two expert checkpoints and routing data. Run <b>python validate.py --device cpu</b> for integration and latency. Use the benchmark guide to rerun the gameplay comparisons. Local macOS checks leave Linux resource enforcement and CUDA behavior unverified.")
    para(f"Checkpoint SHA-256<br/>{final['submission_sha256']}", 8.5, 12, grey, after=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=45, rightMargin=45,
                      topMargin=51, bottomMargin=47).build(story,onFirstPage=frame,onLaterPages=frame)


if __name__ == "__main__":
    main()
