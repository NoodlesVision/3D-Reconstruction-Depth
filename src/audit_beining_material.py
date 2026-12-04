"""Texture residual statistics used by the forehead acceptance check."""

import cv2
import numpy as np


def masked_comparison(photo, candidates, support, roi):
    """Keep the background and missing mesh out of both sides of each filter."""
    weight = support.astype(np.float32)
    def blurred(a,sigma):
        mass = cv2.GaussianBlur(weight,(0,0),sigma)
        return cv2.GaussianBlur(a*weight[...,None],(0,0),sigma)/np.maximum(mass[...,None],1e-6)
    if not roi.any():
        raise ValueError("No common observed pixels to compare")
    ref = photo.astype(np.float32)
    detail = (blurred(ref,.8)-blurred(ref,2.5))[roi].ravel()
    result = {"pixels": int(roi.sum()), "rgb_mae": [], "band_residual": [], "detail_correlation": []}
    for rgb in candidates:
        value = rgb.astype(np.float32)
        difference = value-ref
        result["rgb_mae"].append(float(np.abs(difference[roi]).mean()))
        result["band_residual"].append(float(np.abs((blurred(difference,2.)-blurred(difference,16.))[roi]).mean()))
        corr = np.corrcoef(detail,(blurred(value,.8)-blurred(value,2.5))[roi].ravel())[0,1]
        if not np.isfinite(corr):
            raise ValueError("No measurable photographic detail in the fixed comparison")
        result["detail_correlation"].append(float(corr))
    return result
