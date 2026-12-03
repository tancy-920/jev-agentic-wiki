"""Grouped SVG diagrams for locally curated workbench overviews."""

from dataclasses import dataclass
from xml.etree.ElementTree import Element, tostring

from jev_rag.task_agent.rendering import block, element, text, wrap

INK, MUTED, ARROW = "#17342f", "#425b56", "#4d6c64"
ALERT, ALERT_BG = "#8a3028", "#fff0eb"


@dataclass(frozen=True)
class Step:
    name: str
    detail: str
    failure: str = ""


@dataclass(frozen=True)
class Stage:
    name: str
    steps: tuple[Step, ...]
    ink: str
    background: str


@dataclass(frozen=True)
class Handoff:
    label: str
    target_step: int = 0
    dependency: bool = False


@dataclass(frozen=True)
class TeachingFlow:
    title: str
    explanation: str
    lead: Stage
    heading: str
    stages: tuple[Stage, ...]
    handoff: Handoff
    example: tuple[str, ...]
    references: tuple[tuple[str, str], ...]

    def render(self):
        stages = (self.lead, *self.stages)
        steps = [step for stage in stages for step in stage.steps]
        if (not self.stages or any(not stage.steps for stage in stages)
                or not 0 <= self.handoff.target_step < len(self.stages[0].steps)
                or any(not step.name.strip() or not step.detail.strip() for step in steps)
                or not self.explanation.strip() or not self.handoff.label.strip()
                or not self.example or not self.references):
            raise ValueError("teaching_flow_missing_explanation")
        description = "\n".join([self.title, self.explanation, self.handoff.label, self.heading, *(
            stage.name + "\n" + "\n".join(
                f"{step.name}。{step.detail}" + (f" 易错点：{step.failure}。" if step.failure else "")
                for step in stage.steps
            ) for stage in stages
        )])
        return {
            "title": self.title, "description": description,
            "views": [draw_pipeline(self, description, width=width) for width in (900, 320)],
            "example": list(self.example),
            "references": [{"title": title, "url": url} for title, url in self.references],
        }


def draw_pipeline(flow, description, *, width):
    wide = width >= 760
    margin, gutter = 24, 24
    inner = width - 2 * margin
    svg = Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "role": "img",
                          "aria-labelledby": "title", "aria-describedby": "description",
                          "font-family": "Segoe UI,PingFang SC,Microsoft YaHei,sans-serif"})
    element(svg, "title", id="title").text = flow.title
    element(svg, "desc", id="description").text = description
    defs = element(svg, "defs")
    arrow = element(defs, "marker", id="flow-arrow", markerWidth=7, markerHeight=7,
                    refX=6, refY=3.5, orient="auto", markerUnits="userSpaceOnUse")
    element(arrow, "path", d="M0 0 L7 3.5 L0 7 Z", fill=ARROW)
    background = element(svg, "rect", width=width, fill="#f8faf9")
    y = 32 + block(svg, flow.title, margin, 32, inner, size=22, weight=700, fill=INK)
    y += block(svg, flow.explanation, margin, y + 1, inner, size=13, fill=MUTED) + 20

    def connector(path, *, dependency=False):
        element(svg, "path", d=path, fill="none", stroke=ARROW, stroke_width=1.6,
                stroke_dasharray="4 3" if dependency else "none", marker_end="url(#flow-arrow)")

    def card_height(step, w):
        return (49 + 21 * len(wrap(step.detail, int((w - 24) / 7.28)))
                + (11 + 20 * len(wrap(step.failure, int((w - 38) / 6.72))) if step.failure else 0))

    def cards(stage, x, top, w, *, across=False):
        pad, gap = 12, 17
        count = len(stage.steps)
        card_width = (w - 2 * pad - (count - 1) * gap) // count if across else w - 2 * pad
        heights = [card_height(step, card_width) for step in stage.steps]
        panel_height = 46 + (max(heights) if across else sum(heights) + gap * (count - 1)) + pad
        element(svg, "rect", x=x, y=top, width=w, height=panel_height, rx=12, fill=stage.background)
        text(svg, stage.name, x + pad, top + 28, size=16, weight=700, fill=stage.ink)
        card_x, card_y = x + pad, top + 46
        boxes = []
        for step, height in zip(stage.steps, heights, strict=True):
            left, upper = card_x, card_y
            right = left + card_width
            if across:
                height = max(heights)
            element(svg, "rect", x=left, y=upper, width=card_width, height=height, rx=8,
                    fill="#ffffff", stroke="#d5e2db")
            text(svg, step.name, left + 12, upper + 24, size=15, weight=700, fill=INK)
            used = block(svg, step.detail, left + 12, upper + 46, card_width - 24, size=13, fill=MUTED)
            if step.failure:
                alert_y = upper + 34 + used
                element(svg, "rect", x=left + 10, y=alert_y, width=card_width - 20,
                        height=18 + 20 * (len(wrap(step.failure, int((card_width - 38) / 6.72))) - 1),
                        rx=4, fill=ALERT_BG)
                block(svg, step.failure, left + 19, alert_y + 13, card_width - 38, size=12, fill=ALERT)
            boxes.append((left, upper, right, upper + height))
            if across:
                card_x += card_width + gap
            else:
                card_y += height + gap
        for current, following in zip(boxes, boxes[1:]):
            left, top_card, right, lower = current
            if across:
                center = (top_card + lower) / 2
                connector(f"M{right + 1} {center} H{following[0] - 2}")
            else:
                center = (left + right) / 2
                connector(f"M{center} {lower + 1} V{following[1] - 2}")
        return boxes, top + panel_height

    lead_boxes, lead_end = cards(flow.lead, margin, y, inner, across=wide)
    heading = lead_end + (57 if wide else 61)
    text(svg, flow.heading, margin, heading, size=18, weight=700, fill=INK)
    panel_top = heading + 14
    column = (inner - gutter * (len(flow.stages) - 1)) // len(flow.stages) if wide else inner
    panels = []
    for i, stage in enumerate(flow.stages):
        x = margin + i * (column + gutter) if wide else margin
        top = panel_top if wide or not panels else panels[-1][1] + gutter
        panels.append(cards(stage, x, top, column))

    lead_left, _, lead_right, lead_bottom = lead_boxes[-1]
    start = (lead_left + lead_right) / 2
    rail_y, rail_x = lead_end + 15, 12
    target_left, target_top, _, target_bottom = panels[0][0][flow.handoff.target_step]
    connector(f"M{start} {lead_bottom + 1} V{rail_y} H{rail_x} V{(target_top + target_bottom) / 2}"
              f" H{target_left - 2}", dependency=flow.handoff.dependency)
    text(svg, flow.handoff.label, margin, rail_y + 16, size=12, fill=MUTED)

    for (current, stage_bottom), (following, _) in zip(panels, panels[1:]):
        left, top, right, bottom = current[-1]
        next_left, next_top, _, next_bottom = following[0]
        if wide:
            start_y, end_y = (top + bottom) / 2, (next_top + next_bottom) / 2
            mid = (right + next_left) / 2
            connector(f"M{right + 1} {start_y} H{mid} V{end_y} H{next_left - 2}")
        else:
            center, entry = (left + right) / 2, (next_top + next_bottom) / 2
            connector(f"M{center} {bottom + 1} V{stage_bottom + gutter / 2} H{rail_x}"
                      f" V{entry} H{next_left - 2}")

    y = max(end for _, end in panels) + 23
    legend = "箭头表示数据如何进入下一步，红底标出常见易错点。"
    if flow.handoff.dependency:
        legend = "实线表示数据流，虚线表示读取上方产物，红底标出常见易错点。"
    y += block(svg, legend, margin, y, inner, size=12, fill=MUTED)
    height = y + 9
    background.set("height", str(height))
    svg.set("viewBox", f"0 0 {width} {height}")
    svg.set("width", str(width))
    svg.set("height", str(height))
    return tostring(svg, encoding="unicode")
