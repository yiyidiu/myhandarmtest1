"""Measure the opening enclosed by opposing fingers in the current color image."""
import cv2
import numpy as np


def visible_pinch_opening(rgb, pixel_points, hand_points, wrist_rotation):
    """Return a same-frame contour observation, or None outside a usable side view."""
    if rgb is None:
        return None
    xy = np.asarray(pixel_points, dtype=float)
    points = np.asarray(hand_points, dtype=float)
    rotation = np.asarray(wrist_rotation, dtype=float)
    if (xy.shape != (21, 2) or points.shape != (21, 3) or rotation.size != 9
            or not np.isfinite(xy).all() or not np.isfinite(points).all()):
        return None
    across = points[5] - points[17]
    width = np.linalg.norm(across)
    if width <= 1e-5:
        return None
    side = (rotation.reshape(3, 3) @ across)[2] / width
    scale = max(np.linalg.norm(xy[9] - xy[0]), np.linalg.norm(xy[5] - xy[17]))
    if abs(side) < .56 or scale < 12:
        return None

    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return None
    low = np.maximum(np.floor(xy.min(axis=0) - .60*scale).astype(int), 0)
    high = np.minimum(np.ceil(xy.max(axis=0) + .60*scale).astype(int), image.shape[1::-1])
    if np.any(high <= low):
        return None
    patch = image[low[1]:high[1], low[0]:high[0]]
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
    saturation = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[:, :, 1]
    chroma = ycrcb[:, :, 1].astype(np.int16) - ycrcb[:, :, 2]
    mask = np.uint8((chroma > 12) & (saturation < 180))*255
    # Close small gaps at the visible pad outlines, in proportion to hand size.
    k = max(3, int(round((.105 if side < 0 else .045)*scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    forward = (xy[9] - xy[0]) / scale
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] < 0:
            continue
        area = cv2.contourArea(contour) / scale**2
        if not .009 < area < .60:
            continue
        moments = cv2.moments(contour)
        center = low + np.array([moments['m10'], moments['m01']]) / moments['m00']
        offset = (center - xy[4]) / scale
        along = offset @ forward
        along_thumb = -.59 < along < .33 if side < 0 else -.43 < along < .04
        if (along_thumb and np.linalg.norm(offset) < .73
                and np.linalg.norm(center - xy[3]) < (.65 if side < 0 else .46)*scale
                and np.linalg.norm(center - xy[0]) > .48*scale):
            return True
    return False
