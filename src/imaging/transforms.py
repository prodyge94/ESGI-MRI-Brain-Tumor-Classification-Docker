"""Reusable grayscale image transform helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def resample_filter() -> Any:
    resampling = getattr(Image, "Resampling", None)
    if resampling is not None:
        return resampling.LANCZOS
    return getattr(Image, "LANCZOS", getattr(Image, "BICUBIC", 3))


def resize_image(
    image: Image.Image,
    target_width: int,
    target_height: int,
    strategy: str,
    resample_filter: Any,
) -> Image.Image:
    if strategy == "stretch":
        return image.resize((target_width, target_height), resample_filter)

    src_w, src_h = image.size
    src_ratio = src_w / src_h
    dst_ratio = target_width / target_height

    if strategy == "center_crop":
        if src_ratio > dst_ratio:
            crop_w = int(src_h * dst_ratio)
            left = (src_w - crop_w) // 2
            image = image.crop((left, 0, left + crop_w, src_h))
        else:
            crop_h = int(src_w / dst_ratio)
            top = (src_h - crop_h) // 2
            image = image.crop((0, top, src_w, top + crop_h))
        return image.resize((target_width, target_height), resample_filter)

    resized = image.copy()
    resized.thumbnail((target_width, target_height), resample_filter)
    canvas = Image.new("L", (target_width, target_height), color=0)
    paste_x = (target_width - resized.width) // 2
    paste_y = (target_height - resized.height) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    visited = np.zeros((height, width), dtype=bool)
    stack: list[tuple[int, int]] = []

    def push_if_background(row: int, col: int) -> None:
        if mask[row, col] or visited[row, col]:
            return
        visited[row, col] = True
        stack.append((row, col))

    for col in range(width):
        push_if_background(0, col)
        push_if_background(height - 1, col)
    for row in range(height):
        push_if_background(row, 0)
        push_if_background(row, width - 1)

    while stack:
        row, col = stack.pop()
        for row_offset, col_offset in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            next_row = row + row_offset
            next_col = col + col_offset
            if not (0 <= next_row < height and 0 <= next_col < width):
                continue
            if mask[next_row, next_col] or visited[next_row, next_col]:
                continue
            visited[next_row, next_col] = True
            stack.append((next_row, next_col))

    return mask | (~visited)


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    visited = np.zeros((height, width), dtype=bool)
    largest_component: list[tuple[int, int]] = []

    for start_row in range(height):
        for start_col in range(width):
            if not mask[start_row, start_col] or visited[start_row, start_col]:
                continue

            stack = [(start_row, start_col)]
            component: list[tuple[int, int]] = []
            visited[start_row, start_col] = True

            while stack:
                row, col = stack.pop()
                component.append((row, col))

                for row_offset, col_offset in (
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                ):
                    next_row = row + row_offset
                    next_col = col + col_offset
                    if not (0 <= next_row < height and 0 <= next_col < width):
                        continue
                    if not mask[next_row, next_col] or visited[next_row, next_col]:
                        continue

                    visited[next_row, next_col] = True
                    stack.append((next_row, next_col))

            if len(component) > len(largest_component):
                largest_component = component

    result = np.zeros_like(mask, dtype=bool)
    for row, col in largest_component:
        result[row, col] = True
    return result


def extract_foreground_mask(
    image_array: np.ndarray,
    threshold: int,
) -> np.ndarray | None:
    foreground = image_array > float(threshold)
    if not np.any(foreground):
        return None

    largest_component_mask = largest_connected_component(foreground)
    if not np.any(largest_component_mask):
        return None
    return fill_mask_holes(largest_component_mask)


def crop_to_foreground(
    image_array: np.ndarray,
    foreground_mask: np.ndarray,
    margin_pixels: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    foreground_rows, foreground_cols = np.where(foreground_mask)
    top = max(0, int(foreground_rows.min()) - margin_pixels)
    bottom = min(image_array.shape[0], int(foreground_rows.max()) + margin_pixels + 1)
    left = max(0, int(foreground_cols.min()) - margin_pixels)
    right = min(image_array.shape[1], int(foreground_cols.max()) + margin_pixels + 1)
    return (
        image_array[top:bottom, left:right],
        foreground_mask[top:bottom, left:right],
    )


def normalize_intensity(
    image_array: np.ndarray,
    foreground_mask: np.ndarray | None,
) -> np.ndarray:
    values = (
        image_array[foreground_mask]
        if foreground_mask is not None
        else image_array.reshape(-1)
    )
    if values.size == 0:
        return image_array

    low = float(np.percentile(values, 1))
    high = float(np.percentile(values, 99))
    if high <= low:
        return image_array

    normalized = np.clip((image_array - low) / (high - low), 0.0, 1.0) * 255.0
    return normalized.astype(np.float32)


def prepare_grayscale_image(
    gray_image: Image.Image,
    settings: dict[str, Any],
) -> Image.Image:
    image_array = np.asarray(gray_image, dtype=np.float32)
    foreground_mask = extract_foreground_mask(
        image_array,
        int(settings["foreground_threshold"]),
    )

    if settings["foreground_crop_enabled"] and foreground_mask is not None:
        image_array, foreground_mask = crop_to_foreground(image_array, foreground_mask)

    if settings["intensity_normalization_enabled"]:
        image_array = normalize_intensity(image_array, foreground_mask)

    if settings["foreground_mask_enabled"] and foreground_mask is not None:
        image_array = image_array.copy()
        image_array[~foreground_mask] = 0.0

    return Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8), mode="L")
