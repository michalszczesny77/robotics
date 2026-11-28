import argparse
from pathlib import Path

import cv2
import numpy as np

from robotics.envs.so101.calibration import (
    add_board_args,
    board_spec_from_args,
    board_spec_from_config,
    calib_dir,
    make_charuco,
)
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config

A4_LANDSCAPE_MM = (297, 210)
PX_PER_MM = 12  # 304.8 dpi, integer pixels per mm keeps squares exact
RULER_MM = 100


def board_image(spec, px_per_mm: int) -> np.ndarray:
    square_px = round(spec.square_mm * px_per_mm)
    size = (spec.cols * square_px, spec.rows * square_px)
    if spec.pattern == "charuco":
        return make_charuco(spec).generateImage(size, marginSize=0, borderBits=1)
    cells = np.indices((spec.rows, spec.cols)).sum(axis=0) % 2
    return np.kron(1 - cells, np.ones((square_px, square_px))).astype(np.uint8) * 255


def a4_sheet(spec, px_per_mm: int = PX_PER_MM) -> np.ndarray:
    page_w, page_h = (v * px_per_mm for v in A4_LANDSCAPE_MM)
    board = board_image(spec, px_per_mm)
    bh, bw = board.shape
    margin = 10 * px_per_mm
    if bw > page_w - 2 * margin or bh > page_h - 4 * margin:
        raise SystemExit(
            f"board {bw / px_per_mm:.0f}x{bh / px_per_mm:.0f} mm does not fit on A4 with margins; "
            "use fewer or smaller squares"
        )
    page = np.full((page_h, page_w), 255, np.uint8)
    top, left = (page_h - bh) // 2, (page_w - bw) // 2
    page[top : top + bh, left : left + bw] = board

    label = f"{spec.pattern} {spec.cols}x{spec.rows} squares, square {spec.square_mm:g} mm"
    if spec.pattern == "charuco":
        label += f", marker {spec.marker_mm:g} mm, {spec.dictionary}"
    label += ". Print at 100% (no fit to page)."
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.6, 3
    cv2.putText(page, label, (margin, margin), font, scale, 0, thick, cv2.LINE_AA)

    y = page_h - margin
    x0, x1 = margin, margin + RULER_MM * px_per_mm
    cv2.line(page, (x0, y), (x1, y), 0, 4)
    for mm in range(0, RULER_MM + 1, 10):
        tick = 40 if mm % 50 == 0 else 20
        x = margin + mm * px_per_mm
        cv2.line(page, (x, y), (x, y - tick), 0, 4)
    cv2.putText(page, f"{RULER_MM} mm", (x1 + 30, y), font, scale, 0, thick, cv2.LINE_AA)
    return page


def main() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    defaults = board_spec_from_config(cfg)
    parser = argparse.ArgumentParser(description="Generate a printable A4 calibration board")
    add_board_args(parser, defaults)
    parser.add_argument(
        "--out", default=None, help="output PNG (default outputs/calib/board_a4.png)"
    )
    args = parser.parse_args()
    spec = board_spec_from_args(args, defaults)

    page = a4_sheet(spec)
    out = Path(args.out) if args.out else calib_dir(cfg) / "board_a4.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), page)
    print(f"Wrote {out}")
    try:
        from PIL import Image
    except ImportError:
        print("Pillow not installed, skipping PDF (print the PNG at 304.8 dpi / 100%).")
    else:
        pdf = out.with_suffix(".pdf")
        Image.fromarray(page).save(pdf, resolution=PX_PER_MM * 25.4)
        print(f"Wrote {pdf} (A4 landscape, exact scale)")
    print(
        "\nPrint at 100% (disable 'fit to page'), glue flat on a rigid board, measure one square "
        "with a ruler and pass it as --square-mm to the calibration scripts "
        f"(nominal {spec.square_mm:g} mm). The 100 mm ruler on the sheet checks the print scale."
    )


if __name__ == "__main__":
    main()
