#!/usr/bin/env python3

"""Utility Functions for Data Imputation Tasks"""

__all__ = [
    "get_missing_data", "get_random_mask", "get_block_mask", "get_grid_mask",
]

from math import floor, isqrt

import numpy as np


def get_random_mask(shape, *, masking_ratio=0.5, seed=None):
    """
    Returns a Random Mask
    """
    mask = np.zeros(shape, dtype=bool)

    if masking_ratio == 0:
        return  mask
    if masking_ratio == 1:
        return ~mask

    rng = np.random.default_rng(seed)
    mask.put(rng.choice(
        mask.size, size=floor(mask.size * masking_ratio), replace=False), True)
    return mask


def get_block_mask(shape, *, masking_ratio=0.5, seed=None):
    """
    Returns a Block-wise Random Mask
    """
    if len(shape) != 2:
        raise ValueError("Expected 2D Shape!")

    mask = np.zeros(shape, dtype=bool)

    if masking_ratio == 0:
        return  mask
    if masking_ratio == 1:
        return ~mask

    masked_area = floor(mask.size * masking_ratio)
    length = isqrt(masked_area)
    height = masked_area // length

    rng = np.random.default_rng(seed)
    row = rng.integers(shape[0] - length)
    col = rng.integers(shape[1] - height)
    pos = row + (length if row + length < shape[0] else -1)
    rem = masked_area - (length * height)

    mask[row:row+length, col:col+height] = True
    mask[pos, col:col+rem] = True
    return mask


def get_grid_mask(shape, *, masking_ratio=0.5, seed=None):
    """
    Returns a Grid-like Random Mask
    """
    if len(shape) != 2:
        raise ValueError("Expected 2D Shape!")

    mask = np.zeros(shape, dtype=bool)

    if masking_ratio == 0:
        return  mask
    if masking_ratio == 1:
        return ~mask

    rng = np.random.default_rng(seed)

    match masking_ratio:
        case 0.125:
            match rng.integers(2):
                case 0:
                    mask[0::4, 0::4] = True
                    mask[2::4, 2::4] = True
                case 1:
                    mask[0::4, 2::4] = True
                    mask[2::4, 0::4] = True
        case 0.25 :
            match rng.integers(4):
                case 0:
                    mask[0::2, 0::2] = True
                case 1:
                    mask[0::2, 1::2] = True
                case 2:
                    mask[1::2, 0::2] = True
                case 3:
                    mask[1::2, 1::2] = True
        case 0.5  :
            match rng.integers(2):
                case 0:
                    mask[0::2, 0::2] = True
                    mask[1::2, 1::2] = True
                case 1:
                    mask[1::2, 0::2] = True
                    mask[0::2, 1::2] = True
        case 0.75 :
            return ~get_grid_mask(shape, masking_ratio=0.25 , seed=seed)
        case 0.875:
            return ~get_grid_mask(shape, masking_ratio=0.125, seed=seed)
        case _:
            raise NotImplementedError(
                "Supported Masking Ratios: (0, 0.125, 0.25, 0.5, 0.75, 0.875, 1)")
    return mask


def get_missing_data(
    data, *, fill_value=np.nan, strategy="random", missing_ratio=0.5, seed=None,
):
    """
    Returns a Randomly NaN-masked Copy of `data`
    """
    match strategy:
        case "random":
            maskfunc = get_random_mask
        case "block":
            maskfunc = get_block_mask
        case "grid":
            maskfunc = get_grid_mask
        case _:
            raise NotImplementedError("Supported Strategies: random, block, grid")

    rng = np.random.default_rng(seed)
    data = data.copy()
    for sample, child_seed in zip(data, rng.permutation(data.shape[0])):
        mask = maskfunc(sample.shape, masking_ratio=missing_ratio, seed=child_seed)
        sample[mask] = fill_value
    return data
