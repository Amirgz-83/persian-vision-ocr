"""Generate an original Persian text image for the public demo."""

from pathlib import Path

import arabic_reshaper

from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont, features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "assets" / "demo"

TEXT = (
    "پردازش تصویر و هوش مصنوعی "
    "برای تشخیص خودکار متن فارسی"
)

FONT_PATH = Path("C:/Windows/Fonts/tahoma.ttf")


def main():
    if not FONT_PATH.is_file():
        raise FileNotFoundError("Tahoma font was not found.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    font = ImageFont.truetype(str(FONT_PATH), size=32)

    if features.check("raqm"):
        render_text = TEXT
        layout_options = {
            "direction": "rtl",
            "language": "fa",
        }
        backend = "RAQM"

    else:
        reshaped_text = arabic_reshaper.reshape(TEXT)
        render_text = get_display(reshaped_text, base_dir="R")
        layout_options = {}
        backend = "Arabic Reshaper + Python BiDi"

    probe = Image.new("RGB", (1, 1), "white")
    draw = ImageDraw.Draw(probe)

    bbox = draw.textbbox(
        (0, 0),
        render_text,
        font=font,
        **layout_options,
    )

    width = bbox[2] - bbox[0] + 48
    height = bbox[3] - bbox[1] + 32

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    draw.text(
        (24 - bbox[0], 16 - bbox[1]),
        render_text,
        font=font,
        fill="black",
        **layout_options,
    )

    image_path = OUTPUT_DIR / "persian_demo.png"
    reference_path = OUTPUT_DIR / "persian_demo_reference.txt"

    image.save(image_path)

    reference_path.write_text(
        TEXT + "\n",
        encoding="utf-8",
    )

    print("=" * 60)
    print("DEMO IMAGE CREATED")
    print("=" * 60)
    print("Rendering backend:", backend)
    print("Image:", image_path)
    print("Reference:", reference_path)
    print("Dimensions:", image.size)


if __name__ == "__main__":
    main()