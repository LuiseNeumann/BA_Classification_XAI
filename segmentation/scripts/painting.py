"""Compose a review image from ranked instance masks."""

from colorsys import hsv_to_rgb

from PIL import Image, ImageChops, ImageFilter


def compose_overlay(original, masks):
    overlay = original
    outlines = []
    for index, mask in enumerate(masks):
        hue = (0.47 + index * 0.61803398875) % 1
        color = tuple(round(channel * 255) for channel in hsv_to_rgb(hue, 0.85, 1.0))
        tint = Image.new("RGB", original.size, color)
        overlay = Image.composite(Image.blend(overlay, tint, 0.42), overlay, mask)
        outline = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3)))
        outlines.append((tint, outline))

    for tint, outline in outlines:
        overlay = Image.composite(tint, overlay, outline)
    return overlay
