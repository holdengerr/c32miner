"""Run python tools/plot_benchmarks.py with Pillow 12.2.0 to refresh the PNGs.

Values come from docs/benchmarks.md. Uses Arial on Windows or Liberation Sans
on Linux. Install fonts-liberation or fonts-liberation2 on Debian if needed.
"""

from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DOCS = Path(__file__).resolve().parents[1] / "docs"
INK = "#132c3e"
MUTED = "#455f73"
BLUE = "#275ec2"
TEAL = "#007867"
GOLD = "#a14b00"
PALE = "#edf2f6"
WIDTH = 1560
SCALE = 2


@lru_cache(None)
def font(size, bold):
    for filename in (
        "arialbd.ttf" if bold else "arial.ttf",
        "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(filename, size * SCALE)
        except OSError:
            pass
    raise RuntimeError("Install Arial or Liberation Sans to draw charts")


def measurements():
    rows = {}
    for line in (DOCS / "benchmarks.md").read_text(encoding="utf8").splitlines():
        if not line.startswith("| "):
            continue
        cells = [part.strip() for part in line.strip("|").split("|")]
        rows[tuple(cells[:2])] = cells[2:]
    return rows


def chart(system):
    data = measurements()
    if system:
        title = "Whole-system energy and speed"
        note = "All four configurations cleared the speed minimum. The lowest cost was 2.13 times the bounty limit."
        footer = (
            "AC power includes the complete host and both supplies on the dual GPU system.",
            "Each V100 run covered 320 graphs. Each RTX result combines two runs of 40 graphs.",
        )
        rows = [
            ("2 × V100 SXM2", "960 MHz", "Two V100s, 960 MHz", "CP177"),
            ("2 × V100 SXM2", "Unlocked", "Two V100s, unlocked", "CP177"),
            ("RTX 4070 Ti SUPER", "171 W cap", "RTX 4070 Ti SUPER, 171 W cap", "CP131"),
            ("RTX 4070 Ti SUPER", "171 W cap", "RTX 4070 Ti SUPER, 171 W cap", "CP182"),
        ]
    else:
        title = "Single V100 SXM2 16 GB"
        note = "Historical measurements on one card. The miners used different inputs, clocks and timing windows."
        footer = (
            "CP72 and CP73 each solved the same 64 graphs and recovered all 65 verified proofs.",
            "lolMiner reported four 15-second speeds. Its energy estimates use separate active GPU samples.",
        )
        rows = [
            ("lolMiner 1.98a", "OpenCL", "lolMiner 1.98a, C32 benchmark", "125 W"),
            ("lolMiner 1.98a", "OpenCL", "lolMiner 1.98a, C32 benchmark", "300 W"),
            ("CP72 compact", "1,312 MHz", "CP72, compact layout at 1,312 MHz", "300 W"),
            ("CP73 prefix reuse", "1,312 MHz", "CP73, prefix reuse at 1,312 MHz", "300 W"),
            ("CP73 prefix reuse", "1,530 MHz requested", "CP73, 1,530 MHz requested", "300 W"),
        ]

    pitch = 115
    bottom = 320 + len(rows) * pitch
    height = bottom + 140
    image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), "white")
    draw = ImageDraw.Draw(image)

    def box(x1, y1, x2, y2, fill):
        draw.rectangle(tuple(round(v * SCALE) for v in (x1, y1, x2, y2)), fill)

    def label(x, y, value, size, bold=False, color=INK, right=False, space=None):
        face = font(size, bold)
        length = draw.textlength(value, font=face) / SCALE
        start = x - length if right else x
        if start < 0 or start + length > WIDTH or (space and length > space):
            raise ValueError(f"Label exceeds chart column: {value!r}")
        draw.text((x * SCALE, y * SCALE), value, font=face, fill=color,
                  anchor="rm" if right else "lm")

    box(0, 0, WIDTH, 9, TEAL)
    label(60, 58, "GRIN    /    CUCKATOO32", 25, True, TEAL)
    label(1500, 58, "OFFLINE SOLVER TESTS", 24, True, MUTED, right=True)
    label(58, 126, title, 58, True)
    label(60, 188, note, 30, color=MUTED, space=1440)
    box(0, 232, WIDTH, 320, "#f5f8fa")
    label(60, 276, "System and build" if system else "Miner and power cap", 29, True)
    label(576, 276, "Wall W" if system else "GPU W", 29, True, right=True)
    columns = [
        (636, 1032, "Graphs/s", 2.4 if system else 1.2, BLUE, 1),
        (1094, 1500, "Wall J/graph" if system else "GPU J/graph", 300 if system else 350, TEAL, 100),
    ]
    for x, end, heading, maximum, color, target in columns:
        label(x, 276, heading, 29, True, color)
        if system:
            label(end, 276, "Minimum 1" if target == 1 else "Maximum 100",
                  26, True, GOLD, right=True)
        else:
            label(end, 276, "Higher is better" if target == 1 else "Lower is better",
                  24, color=MUTED, right=True)
    for i, (name, setting, source, variant) in enumerate(rows):
        rate, watts, energy = data[source, variant][:3]
        y = 320 + i * pitch + pitch // 2
        label(60, y - 17, name, 32, True, space=380)
        detail = f"{variant}   /   {setting}" if system else f"{variant} cap  /  {setting}"
        label(60, y + 23, detail, 23, color=MUTED, space=380)
        label(576, y, watts, 31, right=True)
        for (x, end, _, maximum, color, target), value in zip(columns, [rate, energy]):
            width = end - x - 126
            number = float(value.lstrip("~"))
            if number > maximum:
                raise ValueError("Update chart scale")
            box(x, y - 13, x + width, y + 13, PALE)
            box(x, y - 13, x + width * number / maximum, y + 13, color)
            if system:
                marker = x + width * target / maximum
                box(marker - 2, y - 19, marker + 2, y + 19, "white")
                box(marker - 1, y - 19, marker + 1, y + 19, GOLD)
            display = f"{number:.3f}" if target == 1 else value
            label(end, y, display, 31, True, right=True, space=120)
        box(60, y + pitch // 2, 1500, y + pitch // 2 + 1, "#dce5ea")
    box(0, bottom, WIDTH, height, INK)
    for i, line in enumerate(footer):
        label(60, bottom + 48 + 45 * i, line, 28, color="white", space=1440)
    name = "wall-benchmarks.png" if system else "v100-benchmarks.png"
    image.resize((WIDTH, height), Image.Resampling.LANCZOS).save(DOCS / name, optimize=True)


if __name__ == "__main__":
    chart(system=True)
    chart(system=False)
