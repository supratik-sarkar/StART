"""Draw the animated result panel of the README from the stored results: python docs/images/panel.py

Every number and every mark comes from a result file. There is one layout for wide pages and one for phones, and
someone who has asked their system for less motion sees the finished picture.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "dark": {"back": "#0b1220", "edge": "#24324a", "ink": "#f1f5f9", "soft": "#9fb0c8", "rest": "#26354d"}
    | {"good": "#2dd4bf", "bad": "#fb7185", "warm": "#fbbf24", "blue": "#60a5fa"},
    "light": {"back": "#ffffff", "edge": "#d5dde8", "ink": "#0f172a", "soft": "#526077", "rest": "#dfe6ef"}
    | {"good": "#0d9488", "bad": "#e11d48", "warm": "#d97706", "blue": "#2563eb"},
}


class Panel:
    """An SVG picture that plays in a loop and rests on its final state."""

    def __init__(self, theme: str, height: int, seconds: float, label: str, width: int = 860) -> None:
        self.color, self.height, self.seconds, self.label = THEMES[theme], height, seconds, label
        self.width = width
        self.parts: list[str] = []
        self.frames: dict[str, str] = {}

    def _name(self, frames: str, rest: str = "") -> str:
        """A class for these key frames. Equal ones share a class."""
        return self.frames.setdefault(frames + "|" + rest, f"a{len(self.frames)}")

    def _at(self, seconds: float) -> str:
        return f"{100 * seconds / self.seconds:.2f}%"

    def show(self, start: float, end: float | None = None, fade: float = 0.12) -> str:
        """Appear at ``start``. With an ``end`` it goes away again and is not part of the final state."""
        a, b = self._at(start), self._at(start + fade)
        if end is None:
            return self._name(f"0%,{a}{{opacity:0}}{b},97%{{opacity:1}}100%{{opacity:0}}")
        hold = "animation-timing-function:step-end"
        early = f"0%{{opacity:0;{hold}}}" if start else ""
        return self._name(f"{early}{a}{{opacity:1;{hold}}}{self._at(end)},100%{{opacity:0}}", "opacity:0")

    def pop(self, start: float) -> str:
        """Appear a little too large and settle."""
        a, b, c = self._at(start), self._at(start + 0.25), self._at(start + 0.5)
        return self._name(
            f"0%,{a}{{opacity:0;transform:scale(.6)}}{b}{{opacity:1;transform:scale(1.12)}}"
            f"{c},97%{{opacity:1;transform:scale(1)}}100%{{opacity:0;transform:scale(1)}}",
            "transform-box:fill-box;transform-origin:center",
        )

    def add(self, tag: str, motion: str = "", inside: str = "", **values: object) -> None:
        cls = f' class="{motion}"' if motion else ""
        rest = "".join(f' {k.replace("_", "-")}="{self.color.get(str(v), v)}"' for k, v in values.items())
        self.parts.append(f"<{tag}{cls}{rest}>{inside}</{tag}>" if inside else f"<{tag}{cls}{rest}/>")

    def text(
        self, x: float, y: float, words: str, size: int = 16, fill: str = "ink", bold: bool = False,
        anchor: str = "start", motion: str = "",
    ) -> None:  # fmt: skip
        self.add(
            "text", motion, escape(words), x=round(x, 1), y=y, font_size=size, fill=fill,
            font_weight=700 if bold else 400, text_anchor=anchor,
        )  # fmt: skip

    def counter(self, x: float, y: float, steps: list[tuple[float, str]], **look: object) -> None:
        """Show each text from its moment until the next one. The last one stays."""
        for (start, words), after in zip(steps, [*steps[1:], None], strict=True):
            self.text(x, y, words, motion=self.show(start, after[0] if after else None, 0.01), **look)  # type: ignore[arg-type]

    def save(self, name: str) -> None:
        css = "".join(
            f".{n}{{animation:{n} {self.seconds}s linear infinite;{rest}}}@keyframes {n}{{{frames}}}"
            for n, (frames, rest) in ((n, key.split("|")) for key, n in self.frames.items())
        )
        size = f'width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}"'
        frame = f'<rect x="1" y="1" width="{self.width - 2}" height="{self.height - 2}" rx="16" '
        frame += f'fill="{self.color["back"]}" '
        frame += f'stroke="{self.color["edge"]}" stroke-width="1.5"/>'
        (HERE / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" {size} role="img" font-family="{FONT}">'
            f"<title>{escape(self.label)}</title><style>text{{font-variant-numeric:tabular-nums}}{css}"
            f"@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>{frame}"
            + "".join(self.parts)
            + "</svg>\n",
            encoding="utf-8",
        )


def stored(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


LABEL = "How often a leak is flagged, by how closely the leaking column copies the answer"


def draw(theme: str) -> None:
    leaks = stored("docs/results/detection.json")["leaks"]
    p = Panel(theme, 450, 12, LABEL)
    p.text(36, 50, "How strong must a leak be before it is noticed?", 27, bold=True)
    p.text(36, 78, "Every square is one made-up data set of 2,000 customers. Lit: flagged.", 16, "soft")
    wide = 788 / len(leaks)
    for n, leak in enumerate(leaks):
        x, start, seen = 36 + n * wide, 0.5 + n * 0.55, leak["flagged"]
        for i in range(leak["runs"]):
            box = {
                "x": round(x + (i % 5) * 11.6, 1),
                "y": 306 - (i // 5) * 19,
                "width": 9.4,
                "height": 16,
                "rx": 2,
            }
            p.add("rect", fill="rest", **box)
            if i < seen:
                fill = "good" if seen == leak["runs"] else "warm"
                p.add("rect", p.show(start + (i // 5) * 0.05), fill=fill, **box)
        mid = x + 28
        p.text(mid, 122, f"{seen}", 20, "good" if seen == leak["runs"] else "warm" if seen else "soft", True, "middle",
               p.show(start))  # fmt: skip
        p.text(
            mid, 346, "none" if leak["copy"] is None else f"{leak['copy']:.0%}", 16, "ink", False, "middle"
        )
    p.text(
        430, 372, "the leaking column matches the answer in this share of rows", 15, "soft", anchor="middle"
    )
    strong = [k for k in leaks if k["copy"] and k["copy"] >= 0.96]
    caught, runs = sum(k["flagged"] for k in strong), sum(k["runs"] for k in strong)
    p.text(36, 424, f"{caught} of {runs}", 34, "good", bold=True, motion=p.pop(6.8))
    p.text(232, 421, "strong leaks flagged", 17, motion=p.show(7))
    p.text(480, 424, f"{leaks[0]['flagged']} of {leaks[0]['runs']}", 34, "ink", bold=True, motion=p.pop(7.4))
    p.text(610, 421, "false alarms on clean data", 17, motion=p.show(7.6))
    p.save(f"panel-{theme}.svg")


def draw_phone(theme: str) -> None:
    leaks = stored("docs/results/detection.json")["leaks"]
    p = Panel(theme, 660, 12, LABEL, 400)
    p.text(20, 42, "How strong must a leak be", 24, bold=True)
    p.text(20, 70, "before it is noticed?", 24, bold=True)
    p.text(20, 100, "A square is one made-up data set. Lit: flagged.", 16, "soft")
    for n, leak in enumerate(leaks):
        y, start, seen = 126 + n * 32, 0.5 + n * 0.55, leak["flagged"]
        fill = "good" if seen == leak["runs"] else "warm" if seen else "soft"
        p.text(66, y + 18, "none" if leak["copy"] is None else f"{leak['copy']:.0%}", 17, anchor="end")
        for i in range(leak["runs"]):
            box = {
                "x": round(78 + (i // 2) * 10.4, 1),
                "y": y + (i % 2) * 12,
                "width": 8.4,
                "height": 10,
                "rx": 2,
            }
            p.add("rect", fill="rest", **box)
            if i < seen:
                p.add("rect", p.show(start + (i // 5) * 0.05), fill=fill, **box)
        p.text(380, y + 18, f"{seen}", 20, fill, bold=True, anchor="end", motion=p.show(start))
    p.text(20, 498, "Left: how often the leaking column matches", 15, "soft")
    p.text(20, 518, "the answer. Right: flagged, out of 50.", 15, "soft")
    strong = [k for k in leaks if k["copy"] and k["copy"] >= 0.96]
    caught, runs = sum(k["flagged"] for k in strong), sum(k["runs"] for k in strong)
    p.text(20, 566, f"{caught} of {runs}", 32, "good", bold=True, motion=p.pop(6.8))
    p.text(200, 564, "strong leaks flagged", 18, motion=p.show(7))
    p.text(20, 616, f"{leaks[0]['flagged']} of {leaks[0]['runs']}", 32, "ink", bold=True, motion=p.pop(7.4))
    p.text(200, 614, "false alarms", 18, motion=p.show(7.6))
    p.save(f"panel-phone-{theme}.svg")


if __name__ == "__main__":
    for theme in THEMES:
        draw(theme)
        draw_phone(theme)
