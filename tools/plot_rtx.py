"""Run python tools/plot_rtx.py with Pillow and Arial or Liberation Sans."""

from PIL import Image, ImageDraw

from plot_benchmarks import BLUE, DOCS, INK, MUTED, PALE, SCALE, TEAL, WIDTH, font


def plot():
    rows = []
    for line in (DOCS / "rtx.md").read_text(encoding="utf8").splitlines():
        if line.startswith("| ") and "| Pooled |" in line:
            row = [x.strip() for x in line.strip("|").split("|")]
            rows.append((row[0], *map(float, row[-3:])))
    if len(rows) != 2:
        raise ValueError("Expected two pooled measurements")
    height = 772
    image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), "white")
    draw = ImageDraw.Draw(image)

    def box(x1, y1, x2, y2, color):
        draw.rectangle(tuple(round(x * SCALE) for x in (x1, y1, x2, y2)), color)

    def label(x, y, text, size, bold=False, color=INK, right=False):
        draw.text((x * SCALE, y * SCALE), text, font=font(size, bold), fill=color,
                  anchor="rm" if right else "lm")

    box(0, 0, WIDTH, 9, TEAL)
    label(60, 58, "GRIN    /    CUCKATOO32", 25, True, TEAL)
    label(1500, 58, "WINDOWS    /    OFFLINE TESTS", 24, True, MUTED, True)
    label(58, 126, "RTX 4070 Ti SUPER", 58, True)
    label(60, 188, "One GPU   /   285 W power limit   /   NVIDIA driver 610.88   /   Two runs per miner", 30, color=MUTED)
    box(0, 232, WIDTH, 320, "#f5f8fa")
    label(60, 276, "Miner", 29, True)
    label(532, 276, "Active GPU W", 27, True, right=True)
    label(594, 276, "Graphs/s", 29, True, BLUE)
    label(1090, 276, "Estimated GPU J/graph", 29, True, TEAL)
    for i, (name, speed, watts, energy) in enumerate(rows):
        y = 390 + i * 140
        label(60, y - 17, name, 31, True)
        label(60, y + 25, "CUDA" if name.startswith("C32Miner") else "OpenCL", 25, color=MUTED)
        label(532, y, f"{watts:.2f}", 33, right=True)
        for x, end, value, maximum, color, digits in (
            (594, 1020, speed, 1.4, BLUE, 4), (1090, 1500, energy, 400, TEAL, 2)
        ):
            if not 0 <= value <= maximum:
                raise ValueError("Adjust the chart scale")
            width = end - x - 140
            box(x, y - 17, x + width, y + 17, PALE)
            box(x, y - 17, x + width * value / maximum, y + 17, color)
            label(end, y, f"{value:.{digits}f}", 34, True, right=True)
        box(60, y + 69, 1500, y + 70, "#dce5ea")
    box(0, 600, WIDTH, height, INK)
    for i, line in enumerate((
        "Different inputs and timers. C32Miner completed 160 graphs. lolMiner reported eight 15-second windows.",
        "GPU energy estimates divide mean board power at 90% or higher GPU utilization by the pooled speed.",
        "The tests exclude wall power and pool performance.",
    )):
        label(60, 644 + 43 * i, line, 27, color="white")
    image.resize((WIDTH, height), Image.Resampling.LANCZOS).save(DOCS / "rtx-benchmarks.png", optimize=True)


if __name__ == "__main__":
    plot()
