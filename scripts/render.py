#!/usr/bin/env python3
"""Grade source photos and render one centered Han character plus U+3002."""

import argparse
import io
import json
import math
import os
import re
import sys
import tempfile
import unicodedata
from colorsys import rgb_to_hsv
from pathlib import Path

try:
    from PIL import Image, ImageCms, ImageDraw, ImageFilter, ImageFont, ImageOps, ImageStat
except ImportError:
    sys.exit("需要 Pillow。请使用已安装 Pillow 的 Python，或在当前环境安装 Pillow。")


PALETTE = {
    "red": "#FF160B",
    "orange": "#FF5C00",
    "amber": "#FFAA00",
    "yellow": "#FFF000",
    "chartreuse": "#BCFF00",
    "lime": "#3DFA1C",
    "green": "#00F600",
    "mint": "#00FFA1",
    "turquoise": "#00FFD8",
    "cyan": "#00D1F6",
    "azure": "#0098FF",
    "blue": "#1749FF",
    "violet": "#8628FF",
    "purple": "#BA00FF",
    "magenta": "#FF00E5",
    "pink": "#FF1E91",
}
FONT_CANDIDATES = (
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 2),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 1),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    (str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyhbd.ttc"), 0),
)
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def parse_character(value):
    if isinstance(value, str):
        character = value.strip().removesuffix("。")
        if len(character) == 1 and unicodedata.name(character, "").startswith(
            ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
        ):
            return character
    raise ValueError("character 需要一个汉字，可带一个中文句号。")


def number(job, key, default, lower, upper):
    value = job.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lower <= value <= upper:
        raise ValueError(f"{key} 需要是 {lower:g} 至 {upper:g} 之间的数字。")
    return value


def read_photo(path):
    with Image.open(path) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("需要一张静态照片。")
        photo = ImageOps.exif_transpose(source)
        alpha = None
        if "A" in photo.getbands() or "transparency" in photo.info:
            alpha = photo.convert("RGBA").getchannel("A")

        rgb = photo.convert("RGB")
        profile = photo.info.get("icc_profile")
        if profile:
            try:
                profile_image = photo if photo.mode in ("L", "RGB", "CMYK", "LAB") else rgb
                rgb = ImageCms.profileToProfile(
                    profile_image, ImageCms.ImageCmsProfile(io.BytesIO(profile)), SRGB, outputMode="RGB"
                )
            except (ImageCms.PyCMSError, OSError, ValueError):
                print(f"警告：{path.name} 的色彩配置不可用，按 RGB 继续处理。", file=sys.stderr)
        return rgb, alpha


def grade_photo(rgb, strength):
    if strength == 0:
        return rgb

    median = ImageStat.Stat(rgb.convert("L")).median[0]
    shadow_protection = min(1.0, max(0.08, median / 108))
    stops = 0.22 * strength * shadow_protection
    curve = []
    for value in range(256):
        position = value / 255
        weight = 0.38 + 0.62 * math.sin(math.pi * position)
        curve.append(round(value * 2 ** (-stops * weight / 2.2)))

    reduced = rgb.point(curve * 3)
    light, blue, red = reduced.convert("YCbCr").split()
    light = light.filter(
        ImageFilter.UnsharpMask(
            radius=max(0.65, min(1.5, min(rgb.size) / 950)),
            percent=round(23 * strength * (0.55 + 0.45 * shadow_protection)),
            threshold=4,
        )
    )
    return Image.merge("YCbCr", (light, blue, red)).convert("RGB")


def glyph_mask(font, character, stroke_width):
    left, top, right, bottom = font.getbbox(character, stroke_width=stroke_width)
    mask = Image.new("L", (max(1, right - left), max(1, bottom - top)))
    ImageDraw.Draw(mask).text(
        (-left, -top), character, font=font, fill=255, stroke_width=stroke_width
    )
    bounds = mask.getbbox()
    return mask.crop(bounds) if bounds else None


def font_glyphs(character, height, candidates):
    font_size = max(120, height * 3)
    for path, index in candidates:
        try:
            font = ImageFont.truetype(path, font_size, index=index)
        except OSError:
            continue

        style = font.getname()[1].lower()
        bold = any(weight in style for weight in ("bold", "heavy", "black", "w6"))
        stroke = 0 if bold else max(1, round(font_size * 0.012))
        glyph = glyph_mask(font, character, stroke)
        period = glyph_mask(font, "。", stroke)
        missing = glyph_mask(font, chr(0x10FFFF), stroke)
        if glyph is None or period is None:
            continue
        if missing is not None and any(
            mask.size == missing.size and mask.tobytes() == missing.tobytes()
            for mask in (glyph, period)
        ):
            continue
        return glyph, period

    raise ValueError(f"找不到同时支持「{character}」和「。」的字体。可用 --font 指定中文字体。")


def scale_glyph(mask, width, height):
    return mask.resize((max(1, round(width)), max(1, round(height))), Image.Resampling.LANCZOS)


def layout_mask(character, height, candidates):
    glyph, period = font_glyphs(character, height, candidates)
    glyph = scale_glyph(glyph, glyph.width * height / glyph.height * 0.60, height)
    period_height = max(2, round(height * 0.29))
    period = scale_glyph(period, period_height * 0.62, period_height)
    gap = max(1, round(height * 0.085))
    layout = Image.new("L", (glyph.width + gap + period.width, height))
    layout.paste(glyph, (0, 0))
    layout.paste(period, (glyph.width + gap, height - period.height))
    return layout.crop(layout.getbbox())


def linear_channel(byte):
    value = byte / 255
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def luminance(rgb):
    return sum(
        coefficient * linear_channel(channel)
        for channel, coefficient in zip(rgb, (0.2126, 0.7152, 0.0722))
    )


def pixels(image):
    if hasattr(image, "get_flattened_data"):
        return image.get_flattened_data()
    return image.getdata()


def separates_by_hue(color, samples):
    ink_hue, _, _ = rgb_to_hsv(*(channel / 255 for channel in bytes.fromhex(color[1:])))
    distinct = 0
    for pixel in samples:
        hue, saturation, value = rgb_to_hsv(*(channel / 255 for channel in pixel))
        distance = abs(ink_hue - hue)
        distinct += saturation >= 0.33 and value >= 0.2 and min(distance, 1 - distance) >= 0.25
    return distinct >= 0.7 * len(samples)


def choose_color(rgb, mask, position, requested, preferred):
    if not isinstance(requested, str):
        raise ValueError("color 需要是 auto、色名或 #RRGGBB。")
    if requested.lower() != "auto":
        color = PALETTE.get(requested.lower(), requested)
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
            raise ValueError(f"无法识别颜色 {requested!r}。可用 {', '.join(PALETTE)} 或 #RRGGBB。")
        return color
    if preferred is not None and (not isinstance(preferred, str) or preferred not in PALETTE):
        raise ValueError(f"prefer 需要是以下色名之一：{', '.join(PALETTE)}。")

    x, y = position
    sample_size = (min(mask.width, 32), min(mask.height, 32))
    sample = rgb.crop((x, y, x + mask.width, y + mask.height)).resize(
        sample_size, Image.Resampling.BOX
    )
    sampled_mask = mask.resize(sample_size, Image.Resampling.BOX)
    samples = [
        pixel
        for pixel, coverage in zip(pixels(sample), pixels(sampled_mask))
        if coverage > 48
    ]
    if not samples:
        return PALETTE[preferred or "mint"]

    background = [luminance(pixel) for pixel in samples]
    scores = {}
    for name, color in PALETTE.items():
        light = luminance(tuple(bytes.fromhex(color[1:])))
        ratios = sorted(
            (max(light, value) + 0.05) / (min(light, value) + 0.05)
            for value in background
        )
        scores[name] = ratios[len(ratios) // 4]

    best = max(scores, key=scores.get)
    if preferred:
        candidate = PALETTE[preferred]
        if scores[preferred] >= 3.0 or separates_by_hue(candidate, samples):
            return candidate
    return PALETTE[best]


def default_size(width, height):
    aspect = width / height
    if aspect < 1:
        return 0.16 + 0.06 * max(0, (aspect - 0.75) / 0.25)
    return 0.22 + 0.03 * min(1, (aspect - 1) * 3)


def save_png(image, output):
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".render-", delete=False) as staging:
            temp_path = Path(staging.name)
            image.save(staging, "PNG", icc_profile=SRGB.tobytes())
        os.link(temp_path, output)
    except FileExistsError as error:
        raise ValueError(f"输出已存在：{output.name}。请换一个输出目录。") from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def render(job, manifest_dir, output_dir, index, fonts):
    if not isinstance(job, dict):
        raise ValueError("每一项需要是一个包含 input 和 character 的对象。")
    path = job.get("input")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("input 需要是待处理图片的路径。")
    character = parse_character(job.get("character"))
    strength = number(job, "strength", 1.0, 0, 1.35)
    rgb, alpha = read_photo(manifest_dir / Path(path).expanduser())
    size = number(job, "size", default_size(*rgb.size), 0.06, 0.30)
    rgb = grade_photo(rgb, strength)

    height = round(min(rgb.size) * size)
    if height < 9:
        raise ValueError("照片或指定字号太小，中文句号无法清晰显示。")
    mask = layout_mask(character, height, fonts)
    position = ((rgb.width - mask.width) // 2, (rgb.height - mask.height) // 2)
    color = choose_color(rgb, mask, position, job.get("color", "auto"), job.get("prefer"))
    if alpha is None:
        rgb.paste(color, position, mask)
        result = rgb
    else:
        rgb.putalpha(alpha)
        overlay = Image.new("RGBA", mask.size, color)
        overlay.putalpha(mask)
        rgb.alpha_composite(overlay, dest=position)
        result = rgb

    output = output_dir / f"{index:02d}-{character}.png"
    save_png(result, output)
    return output, color


def main():
    parser = argparse.ArgumentParser(description="批量生成「单字句号」照片。")
    parser.add_argument("manifest", type=Path, help="JSON 清单")
    parser.add_argument("--output-dir", required=True, type=Path, help="成片目录")
    parser.add_argument("--font", type=Path, help="粗黑 CJK 字体文件")
    parser.add_argument("--font-index", type=int, default=0, help="自选 TTC 字体索引")
    args = parser.parse_args()

    if args.font_index < 0:
        parser.error("--font-index 需要为非负整数。")
    if args.font and not args.font.expanduser().is_file():
        parser.error("--font 指定的文件不存在。")

    try:
        manifest = args.manifest.expanduser().absolute()
        jobs = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(jobs, list) or not jobs:
            raise ValueError("清单需要是至少包含一项的 JSON 数组。")
        output_dir = args.output_dir.expanduser().absolute()
        output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    fonts = ((str(args.font.expanduser()), args.font_index),) if args.font else FONT_CANDIDATES
    failed = 0
    for index, job in enumerate(jobs, start=1):
        try:
            output, color = render(job, manifest.parent, output_dir, index, fonts)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            failed += 1
            print(f"[{index:02d}] 失败：{error}", file=sys.stderr)
        else:
            print(f"[{index:02d}] {output}  {color}")

    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
