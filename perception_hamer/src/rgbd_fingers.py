"""Measure named distal pads and finger chains from synchronized colour landmarks and D455 depth."""
from itertools import product

import cv2
import numpy as np
from scipy.spatial import cKDTree
from .rgbd_rigid_tracker import deproject_pixels


TIP = np.array([8, 12, 16, 4])
FIVE_TIPS = np.array([8, 12, 16, 20, 4])
PALM = np.array([0, 5, 9, 13, 17])
PARENT = np.array([0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19])
CHILD = np.arange(1, 21)


def identifiable_chains(xy, primary, depths, projected, primary_depths=None):
    """A named pair needs separated roots or two agreeing, depth-supported distal tracks."""
    chains = xy[5:].reshape(4, 4, 2)
    axis = xy[9]-xy[0]
    # The little finger can occlude the ring finger even on a four-digit robot.
    widths = projected[:-1] if len(projected) == 5 else np.r_[projected[:-1], projected[-2]]
    spacing = np.abs(np.cross(axis/np.linalg.norm(axis), np.diff(chains[:, 0], axis=0)))
    width = np.maximum(widths[:-1], widths[1:])
    total = widths[:-1]+widths[1:]
    resolved = spacing >= width
    if primary is not None:
        # Project the shorter displacement on the longer one. The signed
        # result measures separation supported by both landmark estimates.
        a = np.diff(chains[:, 2:], axis=0)
        primary_chains = primary[5:].reshape(4, 4, 2)
        b = np.diff(primary_chains[:, 2:], axis=0)
        length = np.maximum(np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2))
        contrast = np.sum(a*b, axis=2)/np.maximum(length, 1.e-6)
        apart = np.all(contrast > total[:, None], axis=1)
        thumb_distance = np.minimum(np.linalg.norm(xy[8::4]-xy[4], axis=1),
                                    np.linalg.norm(primary[8::4]-primary[4], axis=1))
        # Include tangency to floating point precision in pixel coordinates.
        close = thumb_distance <= projected[-1]+widths+1.e-9
        support = np.isfinite(depths[8::4])
        z = np.asarray(primary_depths, dtype=float)
        if z.shape == depths.shape:
            # finger_surface_depths samples a 5 x 5 square. Count the
            # second depth witness only where that patch meets this pad.
            delta = np.maximum(np.abs(np.rint(primary[8::4])-xy[8::4])-2., 0.)
            same_pad = np.linalg.norm(delta, axis=1) <= widths
            support |= same_pad & np.isfinite(z[8::4])
            # A distant neighbour may lack tip depth while its last joint
            # has depth in both tracks. It can disambiguate a supported tip
            # only when both distal landmarks agree and are well separated
            # from the other chain. This supplies identity, never aperture.
            joint = np.isfinite(depths[7::4]) & np.isfinite(z[7::4])
            agreement = np.linalg.norm(primary_chains[:, 2:]-chains[:, 2:], axis=2)
            neighbour = joint & (agreement.max(axis=1) <= widths) & ~close
            resolved |= apart & ((support[:-1] & neighbour[1:]) | (neighbour[:-1] & support[1:]))
        # A visible root does not separate two superposed fingertip
        # measurements, especially when they share the thumb silhouette.
        separate = np.linalg.norm(a[:, 1], axis=1) >= total
        # Remote foreshortened tips can still articulate. Two neighbouring
        # tips competing for the thumb patch require disjoint projections.
        clear = ~(close[:-1] | close[1:])
        # Remote tips can be labelled by their separated distal joints
        # when tip ordering agrees and both RGB patches are disjoint.
        joint = np.isfinite(depths[7::4])
        remote = (clear & separate & joint[:-1] & joint[1:]
                  & (contrast[:, 0] > total) & (contrast[:, 1] > width))
        resolved |= (apart | remote) & support[1:] & support[:-1]
        shared = close[:-1] & close[1:]
        distinguishable = (contrast[:, 1] >= width) | (clear & (np.linalg.norm(a[:, 1], axis=1) >= width))
        resolved &= separate | (distinguishable & ~shared)
    return np.r_[True, resolved] & np.r_[resolved, True]


def separation_observed(first, second, origin, skin, depth_m, near_depth):
    """Check for background along the shortest chord of two clipped search patches."""
    if len(first)*len(second) > 16384:
        distance, indices = cKDTree(first).query(second)
        j = distance.argmin()
        a, b = first[indices[j]], second[j]
    else:
        diff = first[:, None]-second[None, :]
        i, j = np.unravel_index(np.sum(diff*diff, axis=-1).argmin(), diff.shape[:2])
        a, b = first[i], second[j]
    chord = np.rint(np.linspace(a, b, int(np.max(np.abs(a-b)))+1)).astype(int)
    u, v = (chord-origin).T
    return bool(np.any(skin[v, u] == 0) or (depth_m is not None and np.any(depth_m[v, u] > near_depth)))


def aperture_bounds(xy, primary, depths, radii, pitch, model_gap, data, model_z=None):
    """Preserve only information supported by the visible part of each finger."""
    n = len(data["gaps_m"])
    tips = np.arange(8, 8+4*n, 4)
    distances = np.linalg.norm(xy[tips]-xy[4], axis=1)
    margin = np.maximum(0., distances*pitch-radii[-1]-radii[:n])
    shared = np.minimum(margin, model_gap).min()
    for k, tip in enumerate(tips):
        if not data["traceable"][k]:
            # Under a label permutation every possible partner must be this
            # far away. It can release a pinch, but cannot select a new one.
            data["gaps_m"][k] = None
            data["bounds_m"][k] = [float(shared), None]
            continue
        lo, hi = data["bounds_m"][k]
        if hi is not None or primary is None:
            continue
        # A common foreground return cannot locate the rear surface. Allow
        # only a nonzero approach estimate when the other projection resolves
        # the two tips and both last joints are independently observed.
        radius = radii[-1]+radii[k]
        extent = np.linalg.norm(primary[tip]-primary[4])*pitch
        if (np.isfinite(depths[[3, tip-1]]).all() and extent > max(radii[-1], radii[k])
                and np.linalg.norm(xy[3]-xy[tip-1])*pitch > radius
                and np.linalg.norm(primary[3]-primary[tip-1])*pitch > radius
                and model_z is not None and abs(model_z[tip]-model_z[4]) < radius):
            upper = max(lo, model_gap[k], extent-radius, pitch)
            data["bounds_m"][k] = [float(lo), float(upper)]
    return data


def open_rgbd_reference(hand):
    data = (hand or {}).get("rgbd_fingers") or {}
    opening = np.asarray(data.get("gaps_m"), dtype=float)
    visible = np.asarray(data.get("traceable"), dtype=bool)
    return (visible.shape in ((3,), (4,)) and visible.all() and opening.shape == visible.shape
            and np.isfinite(opening).all() and np.all(opening > 0.))


def distal_radii(vertices, joints, faces, offsets):
    """Radius of each MANO distal phalanx from its mid-shaft cross section, in metres."""
    radii = []
    for k, tip in enumerate(FIVE_TIPS if len(offsets) == 6 else TIP):
        patch = vertices[np.unique(faces[offsets[k]:offsets[k+1]])] - joints[tip]
        axis = joints[tip] - joints[tip - 1]
        length = np.linalg.norm(axis)
        axis = axis / length
        axial = patch @ axis
        middle = np.abs(axial + .5*length) <= .25*length
        radial = patch[middle] - axial[middle, None]*axis
        if not len(radial):
            raise ValueError("指端网格缺少横截面")
        radii.append(np.sqrt(np.mean(np.sum(radial**2, axis=1))))
    return np.asarray(radii)


def fitted_depths(rays, surface, model):
    """Fit depth along the measured rays with fixed observed bone lengths and a weak MANO depth prior."""
    valid = np.isfinite(surface)
    support = PALM[valid[PALM]]
    if len(support) < 3:
        return None
    prior = model[:, 2] + np.median(surface[support] - model[support, 2])
    z = np.where(valid, surface, prior)
    lengths = np.linalg.norm(model[CHILD] - model[PARENT], axis=1)
    # Surface depth is sampled on skin. Allow a bone's depth to adjust against its length.
    # Missing depth has only the model prior and the two adjoining bones for support.
    weights = valid.astype(float)
    prior_weight = .12
    for _ in range(3):
        xyz = rays * z[:, None]
        bones = xyz[CHILD] - xyz[PARENT]
        norm = np.linalg.norm(bones, axis=1)
        unit = bones / np.maximum(norm[:, None], 1.e-6)
        jac = np.zeros((20, 21))
        jac[np.arange(20), CHILD] = np.sum(unit * rays[CHILD], axis=1)
        jac[np.arange(20), PARENT] = -np.sum(unit * rays[PARENT], axis=1)
        diagonal = weights + prior_weight
        rhs = jac.T @ (norm-lengths) + weights*(z-np.where(valid, surface, z)) + prior_weight*(z-prior)
        z -= np.linalg.solve(jac.T @ jac + np.diag(diagonal), rhs)
    return z


def colour_reference(chroma, xy):
    """Separate the measured palm colour from its local background without filling air gaps."""
    centre = xy[PALM].mean(axis=0)
    palm = np.zeros(chroma.shape[:2], dtype=np.uint8)
    inner = np.rint(.65*xy[PALM] + .35*centre).astype(np.int32)
    cv2.fillConvexPoly(palm, cv2.convexHull(inner), 1)
    if palm.sum() < 6:
        return None
    front = chroma[palm != 0]
    back = np.vstack((chroma[0], chroma[-1], chroma[:, 0], chroma[:, -1]))
    f, b = np.median(front, axis=0), np.median(back, axis=0)
    axis = f-b
    separation = np.linalg.norm(axis)
    if separation <= 1.:
        return None
    axis /= separation
    fspread = np.median(np.abs((front-f) @ axis))
    bspread = np.median(np.abs((back-b) @ axis))
    if separation <= 2*(fspread+bspread+1.):
        return None
    return [f.tolist(), b.tolist()]


def pad_pixels(mask, tip, radius):
    """Skin samples around one distal landmark, connected to its nearest visible skin pixel."""
    x0, y0 = np.maximum(np.floor(tip-radius).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(tip+radius+1).astype(int), mask.shape[::-1])
    if x1 <= x0 or y1 <= y0:
        return None
    y, x = np.mgrid[y0:y1, x0:x1]
    dist = (x-tip[0])**2 + (y-tip[1])**2
    disk = np.uint8((dist <= radius**2) & (mask[y0:y1, x0:x1] != 0))
    if not np.any(disk):
        return None
    _, labels = cv2.connectedComponents(disk, connectivity=8)
    nearest = np.argmin(np.where(disk, dist, np.inf))
    if dist.flat[nearest] > (.5*radius)**2:
        return None
    chosen = labels == labels.flat[nearest]
    return np.column_stack((x[chosen], y[chosen]))


def cell_separation(first, second, units):
    """Metric distance between quantized cells. Bound memory also for close-up, high-resolution hands."""
    if len(first)*len(second) <= 16384:
        delta = np.maximum(np.abs(first[:, None]-second[None, :])-1, 0)*units
        return float(np.sqrt(np.min(np.sum(delta**2, axis=2))))
    # Integer cell coordinates allow the exact box distance to be obtained by
    # querying the centre and adjacent lattice offsets. Work grows with the
    # number of observed pixels, without an all-pairs distance matrix.
    tree = cKDTree(first*units)
    best = np.inf
    for offset in product((-1, 0, 1), repeat=first.shape[1]):
        nearest, _ = tree.query((second+offset)*units)
        best = min(best, nearest.min())
        if best == 0.:
            break
    return float(best)


def measured_pad_gap(patches, centres_px, centre_depths, radii, focal, depth, scale, origin):
    """Minimum separation of distinct visible RGB-D skin cells near two fingertips."""
    pixels = np.unique(np.vstack(patches).astype(int), axis=0)
    u, v = (pixels-origin).T.astype(int)
    z = depth[v, u].astype(float)*scale
    if np.count_nonzero(z) < 6:
        return None
    delta = (pixels[:, None]-centres_px)*centre_depths[None, :, None]/focal
    radial_sq = np.sum(delta**2, axis=2)
    inside = radial_sq <= radii**2
    axial = np.sqrt(np.maximum(radii**2-radial_sq, 0.))
    predicted = centre_depths-axial
    # Assign each return to one visible surface. A common foreground depth
    # cannot supply a second surface sample for an occluded fingertip.
    error = np.where(inside, np.abs(z[:, None]-predicted), np.inf)
    owner = np.argmin(error, axis=1)
    best = error[np.arange(len(owner)), owner]
    sides = [(owner == k) & (best <= radii[k]) & (z > 0) for k in (0, 1)]
    if min(np.count_nonzero(mask) for mask in sides) < 3:
        return None
    a, b = sides
    # One sample represents one camera pixel and a quantized depth cell.
    # Do not dilate the silhouette or close a positive background slit.
    cells = np.column_stack((pixels, depth[v, u].astype(int)))
    return cell_separation(cells[a], cells[b], np.r_[min(centre_depths)/focal, scale])


def _fit_pad(pixels, depths, uv, z, radius, intrinsics, depth_step):
    """Correct the centroid bias of a cropped cap using its visible depth cells."""
    origin = deproject_pixels(uv[None], np.array([z]), intrinsics)[0]
    points = deproject_pixels(pixels, depths, intrinsics)
    centre = origin.copy()
    # Gauss-Newton on signed radial error. Bound work in the camera loop.
    for _ in range(3):
        rel = centre-points
        distance = np.linalg.norm(rel, axis=1)
        valid = np.abs(distance-radius) < radius/2.
        if valid.sum() < 3:
            return z, uv
        normal = rel[valid]/distance[valid, None]
        step, _, rank, _ = np.linalg.lstsq(normal, radius-distance[valid], rcond=None)
        if rank < 3:
            return z, uv
        centre += step
    error = np.abs(np.linalg.norm(points-centre, axis=1)-radius)
    shift_xy = np.linalg.norm(centre[:2]-origin[:2])
    if np.median(error) > depth_step or max(shift_xy, abs(centre[2]-z)) > radius/2.:
        return z, uv
    focal = np.array([intrinsics["fx"], intrinsics["fy"]])
    shift = (centre[:2]/centre[2]-origin[:2]/origin[2])*focal
    return centre[2], uv+shift


def pad_centre_depth(k, patch, xy, centre_pixels, projected, radii, surface, z, model,
                     focal, aligned_depth, depth_scale, origin, palm_depth, intrinsics):
    """Return centre depth, independent support, and the corresponding image point."""
    i = (FIVE_TIPS if len(radii) == 5 else TIP)[k]
    front = surface[i] if np.isfinite(surface[i]) else z[i]
    fallback = (front+radii[k], False, centre_pixels[k])
    if patch is None:
        return fallback
    others = np.arange(len(radii)) != k
    offsets = patch[:, None]-centre_pixels[others]
    distinct = patch[np.all(np.sum(offsets**2, axis=2) > projected[others]**2, axis=1)]
    if len(distinct) < 3:
        return fallback
    if aligned_depth is not None:
        u, v = (distinct-origin).T.astype(int)
        data = aligned_depth[v, u].astype(float)*depth_scale
        valid = (data > .1) & (np.abs(data-palm_depth) < .17)
        # Transport exclusive front-surface pixels to their cap centre.
        lateral = (distinct-centre_pixels[k])*data[:, None]/focal
        axial = np.sqrt(np.maximum(0., radii[k]**2-np.sum(lateral**2, axis=1)))
        samples = (data+axial)[valid]
        if len(samples) >= 3:
            q20, mid, q80 = np.percentile(samples, [20, 50, 80])
            if q80-q20 < .016:
                value, pixel = _fit_pad(distinct[valid], data[valid], centre_pixels[k],
                                       mid, radii[k], intrinsics, depth_scale)
                return value, True, pixel
    # A separately sampled 5x5 depth patch can support a narrow tip whose
    # own surface did not produce enough stereo returns.
    for j in (i, i-1):
        if (np.isfinite(surface[j]) and
                np.all(np.linalg.norm(xy[j]-centre_pixels[others], axis=1) > projected[others]+2.)):
            return surface[j]+(z[i]-z[j])+radii[k], True, centre_pixels[k]
    if np.isfinite(surface[i]):
        for j in (i-1, i-2):
            reach = np.linalg.norm(np.diff(model[j:i+1], axis=0), axis=1).sum()
            if (np.isfinite(surface[j]) and np.linalg.norm(xy[j]-xy[i]) > 5.
                    and abs(surface[i]-surface[j]) <= reach):
                return surface[i]+radii[k], True, centre_pixels[k]
    return fallback


def observe_rgbd_fingers(rgb, pixels, depths, model_camera, rotation, intrinsics, radii, image_origin=(0, 0),
                         colour=None, aligned_depth=None, depth_scale=None, reconstructed_gaps=None, primary_pixels=None,
                         primary_depths=None):
    """Return wrist-local articulation and metric per-pair apertures, with missing observations explicit."""
    xy = np.asarray(pixels, dtype=float)
    surface = np.asarray(depths, dtype=float)
    model = np.asarray(model_camera, dtype=float)
    if (xy.shape != (21, 2) or surface.shape != (21,) or model.shape != (21, 3)
            or not np.isfinite(xy).all() or not np.isfinite(model).all()
            or rgb is None or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3):
        return None
    if aligned_depth is not None and (aligned_depth.shape != rgb.shape[:2] or depth_scale is None
                                      or not np.isfinite(depth_scale) or depth_scale <= 0):
        return None
    focal = np.array([intrinsics['fx'], intrinsics['fy']])
    rays = deproject_pixels(xy, np.ones(21), intrinsics)
    z = fitted_depths(rays, surface, model)
    if z is None or not np.isfinite(z).all() or np.any(z <= 0):
        return None
    anchors = PALM[np.isfinite(surface[PALM])]
    model_depth = model[:, 2] + np.median(surface[anchors]-model[anchors, 2])
    # RGB joints locate the bone in the image. Use anatomical relative depth for the
    # skeleton; D455 returns the nearest skin, not the centre of an occluded joint.
    xyz = rays * model_depth[:, None]
    local = (xyz - xyz[0]) @ np.asarray(rotation).reshape(3, 3)
    # Crop in image coordinates, equally for a native frame or a losslessly cropped one.
    radii = np.asarray(radii, dtype=float)
    if radii.shape not in ((4,), (5,)) or not np.isfinite(radii).all() or (radii <= 0.).any():
        raise ValueError("指腹半径无效")
    tips = FIVE_TIPS if len(radii) == 5 else TIP
    if reconstructed_gaps is not None:
        reconstructed_gaps = np.asarray(reconstructed_gaps, dtype=float)
        if (reconstructed_gaps.shape != (len(tips)-1,) or not np.isfinite(reconstructed_gaps).all()
                or (reconstructed_gaps < 0.).any()):
            raise ValueError("指端重建间隙无效")
    projected = radii * focal.mean() / z[tips]
    long_axis = xy[9]-xy[0]
    palm_length = np.linalg.norm(long_axis)
    if palm_length < 1.:
        return None
    primary = np.asarray(primary_pixels, dtype=float)
    if primary.shape != xy.shape or not np.isfinite(primary).all():
        primary = None
    traceable = identifiable_chains(xy, primary, surface, projected, primary_depths)[:len(tips)-1]
    margin = int(np.ceil(3*projected.max()))
    pixel = xy-np.asarray(image_origin)
    lo = np.maximum(np.floor(pixel.min(axis=0)-margin).astype(int), 0)
    hi = np.minimum(np.ceil(pixel.max(axis=0)+margin+1).astype(int), rgb.shape[1::-1])
    if np.any(hi <= lo):
        return None
    chroma = cv2.cvtColor(rgb[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_RGB2YCrCb)[:, :, 1:].astype(np.float32)
    if colour is None:
        colour = colour_reference(chroma, pixel-lo)
    if colour is None:
        return None
    palette = np.asarray(colour, dtype=np.float32)
    if palette.shape != (2, 2) or not np.isfinite(palette).all():
        return None
    front, back = palette
    mask = np.uint8((chroma-(front+back)*.5) @ (front-back) > 0.)
    depth_roi = None
    if aligned_depth is not None:
        depth_roi = aligned_depth[lo[1]:hi[1], lo[0]:hi[0]].astype(float)*depth_scale
        reach = np.linalg.norm(model-model[0], axis=1).max()
        near = np.abs(depth_roi-model_depth[0]) <= reach
        # Depth may exclude a background return. A nearby surface by itself
        # never turns visibly different background between the pads into skin.
        mask &= np.uint8((depth_roi == 0) | near)
    patches, centre_pixels = [], []
    for k, i in enumerate(tips):
        # Use the same two-pixel allowance as a 5 x 5 depth sample.
        # Only observed skin pixels contribute, including at a clipped rim.
        patch = pad_pixels(mask, pixel[i]-lo, projected[k]+2.)
        if patch is not None:
            patch = patch + lo + np.asarray(image_origin)
        patches.append(patch)
        centre_pixels.append(xy[i] if patch is None else patch.mean(axis=0))
    centre_pixels = np.asarray(centre_pixels)
    depth_observations = [
        pad_centre_depth(k, patch, xy, centre_pixels, projected, radii, surface, z, model,
                         focal, aligned_depth, depth_scale, np.asarray(image_origin), model_depth[0], intrinsics)
        for k, patch in enumerate(patches)
    ]
    centre_depths, supported, fitted = zip(*depth_observations)
    centre_pixels = np.asarray(fitted)
    centres = deproject_pixels(centre_pixels, np.asarray(centre_depths), intrinsics)
    gaps, bounds = [], []
    slit = [False]*(len(tips)-1)
    for k, i in enumerate(tips[:-1]):
        if not traceable[k]:
            gaps.append(None)
            bounds.append([0., None])
            continue
        projected_dist = np.linalg.norm(xy[i]-xy[4])
        min_projected = max(0., projected_dist-projected[k]-projected[-1])*min(z[i], z[4])/focal.max()

        if not (supported[k] and supported[-1]):
            # A partial silhouette can supply only a lower bound. A MANO prior
            # may be used if distinct measured distal chains corroborate it.
            # Fully superposed projected pads do not identify a rear surface.
            known = (projected_dist > abs(projected[k]-projected[-1])+1 and
                     np.isfinite(surface[i-1]) and np.isfinite(surface[3]) and
                     np.linalg.norm(xy[i-1]-xy[3]) > 5.)
            # A missing rear cap with separate anatomical depths cannot
            # turn a single foreground return into a measured zero.
            separated = abs(model_depth[i]-model_depth[4]) > radii[k]+radii[-1]
            if known and reconstructed_gaps is not None and not separated:
                # Endpoint depths can differ from their measured distal knuckles
                # by at most their bone lengths (with the cap extent at either end).
                reaches = np.linalg.norm(model[[i, 4]]-model[[i-1, 3]], axis=1)
                axial_floor = abs(surface[i-1]-surface[3])-reaches.sum()-radii[k]-radii[-1]
                lower = np.hypot(min_projected, max(axial_floor, 0.))
                estimate = max(0., np.linalg.norm(centres[k]-centres[-1])-radii[k]-radii[-1])
                first, last = sorted([float(estimate), float(reconstructed_gaps[k])])
                bounds.append([max(lower, first), max(lower, last)])
            else:
                bounds.append([float(min_projected), None])
            gaps.append(None)
            continue
        sphere_gap = max(0., np.linalg.norm(centres[k]-centres[-1])-radii[k]-radii[-1])
        if projected_dist <= 2.*(projected[k]+projected[-1]):
            # Preserve a directly visible air gap even when the round approximation overlaps.
            visible_gap = cell_separation(patches[k], patches[-1], min(z[i], z[4])/focal)
            if aligned_depth is not None:
                pair = np.array([k, -1])
                observed = measured_pad_gap((patches[k], patches[-1]), centre_pixels[pair],
                                            np.asarray(centre_depths)[pair], radii[pair], focal,
                                            aligned_depth, depth_scale, np.asarray(image_origin))
                if observed is not None:
                    axial_gap = abs(centre_depths[k]-centre_depths[-1])-radii[k]-radii[-1]
                    sphere_gap = max(axial_gap, min(sphere_gap, observed))
        else:
            visible_gap = min_projected
        gap = float(max(sphere_gap, visible_gap))
        # A sub-cell fit residual is consistent with a mesh intersection
        # only where the two visible patches already touch.
        if (aligned_depth is not None and visible_gap == 0. and gap <= .5*depth_scale
                and reconstructed_gaps is not None and reconstructed_gaps[k] == 0.):
            gap = 0.
        if (visible_gap > 0. and reconstructed_gaps is not None
                and projected_dist <= 2.*(projected[k]+projected[-1])):
            slit[k] = separation_observed(
                patches[k], patches[-1], lo+np.asarray(image_origin), mask, depth_roi,
                max(centre_depths[k]+radii[k], centre_depths[-1]+radii[-1]))
            if not slit[k] and gap > reconstructed_gaps[k]:
                gaps.append(None)
                axial = abs(centre_depths[k]-centre_depths[-1])-radii[k]-radii[-1]
                bounds.append([float(max(axial, reconstructed_gaps[k])), gap])
                continue
        gaps.append(gap)
        bounds.append([gap, gap])
    data = dict(points=local.tolist(), gaps_m=gaps, bounds_m=bounds,
                traceable=traceable.tolist(), visible_slit=slit, colour_reference=colour)
    if reconstructed_gaps is not None:
        return aperture_bounds(xy, primary, surface, radii, model_depth[0]/focal.mean(),
                               reconstructed_gaps, data, model_depth)
    return data
