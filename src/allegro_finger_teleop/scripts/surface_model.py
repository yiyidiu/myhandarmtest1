"""Hand morphology and differential kinematics for palm-frame surface tracking."""
import ctypes
from itertools import product
import weakref
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

from retarget import DIGITS, HUMAN, coordinate, matrices, unit


class ConvexPads:
    """Optional convex pad vertices in the respective distal link frames."""

    def __init__(self, library, clouds):
        lib = library if isinstance(library, ctypes.CDLL) else ctypes.CDLL(str(library))
        real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        ptr = ctypes.c_void_p
        lib.fr3_pad_new.argtypes = [real, ctypes.c_int, integer, ctypes.c_int]
        lib.fr3_pad_new.restype = ptr
        lib.fr3_pad_free.argtypes = [ptr]
        lib.fr3_pad_free.restype = None
        self.distance = lib.fr3_pad_gap
        self.distance.argtypes = [ptr, real, ptr, real, real]
        self.distance.restype = ctypes.c_double
        self.pads = []
        for cloud in clouds:
            vertices = np.asarray(cloud, dtype=float)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError("Invalid pad vertices")
            vertices = np.ascontiguousarray(vertices[ConvexHull(vertices).vertices])
            hull = ConvexHull(vertices)
            triangles = hull.simplices.copy()
            a, b, c = vertices[triangles].transpose(1, 0, 2)
            flip = np.sum(np.cross(b-a, c-a)*hull.equations[:, :3], axis=1) < 0.
            triangles[flip] = triangles[flip, ::-1]
            faces = np.ascontiguousarray(np.c_[np.full(len(triangles), 3), triangles], dtype=np.int32)
            handle = lib.fr3_pad_new(vertices, len(vertices), faces, len(faces))
            if not handle:
                raise ValueError("Invalid convex pad geometry")
            weakref.finalize(self, lib.fr3_pad_free, handle)
            self.pads.append(handle)

    def measure(self, origins, rotations, fallback):
        poses = np.column_stack((origins, rotations.reshape(-1, 9)))
        gaps = np.empty(len(poses)-1)
        points = np.empty((len(gaps), 2, 3))
        for i, pad in enumerate(self.pads[:-1]):
            gaps[i] = self.distance(pad, poses[i], self.pads[-1], poses[-1], points[i])
        if not np.isfinite(gaps).all() or not np.isfinite(points).all():
            raise ValueError("Invalid pad distance")
        normals = fallback.copy()
        resolved = np.abs(gaps) > 1.e-8
        # Witness order can flip at tangency. Orient the separating normal
        # from the finger to the thumb using the interior pad centres.
        if resolved.any():
            delta = points[resolved, 1]-points[resolved, 0]
            normal = unit(delta/gaps[resolved, None])
            normal[(normal*fallback[resolved]).sum(axis=1) < 0.] *= -1.
            normals[resolved] = normal
        return gaps, normals, points


def _origin(joint, key):
    node = joint.find("origin")
    return coordinate(node, key) if node is not None else np.zeros(3)


class SurfaceModel:
    """Independent revolute chains in arbitrary controller order, thumb last.

    Each digit declares its human tip number (8, 12, 16, 20 or 4) and distal
    link. Spherical pads and aligned distal boxes can be read from URDF.
    Otherwise specify pad=(centre, radius), shell=(centre, half_extents)
    and normal in link coordinates. For non-spherical pads, supply vertices
    for every digit and the compiled geometry library. All lengths are metres.
    """

    @classmethod
    def allegro(cls, description, names, *, library=None):
        digits = [dict(tip=int(tip), link="algr_lh_" + name + "_ds")
                  for tip, name in zip(HUMAN[:, -1], DIGITS)]
        return cls(description, names, "algr_lh_palm", digits, library=library,
                   flexion_only=[n for n in names if n.endswith(("_mcp", "_pip", "_dip", "_ipl"))])

    def __init__(self, urdf, names, palm, digits, *, library=None, flexion_only=()):
        root = ET.fromstring(urdf)
        nodes = {j.find("child").get("link"): j for j in root.findall("joint")}
        links = {link.get("name"): link for link in root.findall("link")}
        self.names = list(names)
        boxes = [g for g in links[palm].findall("collision") if g.find("geometry/box") is not None]
        self.palm_boxes = None
        if boxes:
            self.palm_boxes = (np.array([_origin(g, "xyz") for g in boxes]),
                               matrices(Rotation.from_euler("xyz", [_origin(g, "rpy") for g in boxes])),
                               np.array([.5*coordinate(g.find("geometry/box"), "size") for g in boxes]))
        self.tips = np.array([row["tip"] for row in digits], dtype=int)
        if (len(digits) < 2 or self.tips[-1] != 4 or len(set(self.tips)) != len(digits)
                or not set(self.tips).issubset({4, 8, 12, 16, 20})):
            raise ValueError("Expected distinct finger chains and the thumb last")
        self.human = self.tips[:, None] + np.arange(-3, 1)
        self.ids = self.tips[:-1]//4 - 2
        chains = []
        for item in digits:
            link = item["link"]
            chain = []
            while link != palm:
                joint = nodes.get(link)
                if joint is None or joint in chain:
                    raise ValueError("Disconnected digit " + link)
                if joint.get("type") != "revolute" or joint.find("mimic") is not None:
                    raise ValueError("Expected independently driven revolute chains")
                chain.insert(0, joint)
                link = joint.find("parent").get("link")
            chains.append(chain)
        labels = [j.get("name") for chain in chains for j in chain]
        if sorted(labels) != sorted(self.names) or len(set(labels)) != len(labels):
            raise ValueError("Finger chains must cover the hand controller exactly")
        f, n = len(chains), len(names)
        depth = max(map(len, chains))
        self.chain_size, self.n = f, n
        self.offset = np.zeros((f, depth, 3))
        self.axes = np.zeros_like(self.offset)
        self.fixed = np.broadcast_to(np.eye(3), (f, depth, 3, 3)).copy()
        self.indices = np.zeros((f, depth), dtype=int)
        self.owner = np.empty(n, dtype=int)
        self.bones = np.zeros((f, 3), dtype=int)
        self.lower, self.upper, self.speed = np.empty((3, n))
        self.pad_offsets, self.normal = np.empty((2, f, 3))
        self.pad_radii = np.empty(f)
        shafts = np.zeros((f, 8))  # centre, axis, radius, half-length in distal link coordinates
        self.body_offsets, self.half_extents = np.empty((2, f, 3))
        self.flexion_only = np.array([self.names.index(j) for j in flexion_only], dtype=int)
        for i, (chain, item) in enumerate(zip(chains, digits)):
            start = depth-len(chain)
            for k, joint in enumerate(chain, start):
                a = self.names.index(joint.get("name"))
                self.indices[i, k], self.owner[a] = a, i
                self.offset[i, k] = _origin(joint, "xyz")
                self.fixed[i, k] = matrices(Rotation.from_euler("xyz", _origin(joint, "rpy")))
                axis = joint.find("axis")
                self.axes[i, k] = unit(coordinate(axis, "xyz")) if axis is not None else [1., 0., 0.]
                limit = joint.find("limit")
                self.lower[a], self.upper[a], self.speed[a] = [
                    float(limit.get(key)) for key in ("lower", "upper", "velocity")]
            # Several axes can share a pivot. Match anatomical joints, not array positions.
            distinct = [start] + [k for k in range(start+1, depth)
                                  if np.linalg.norm(self.offset[i, k]) > 1.e-6]
            if len(distinct) < 3:
                raise ValueError("Three distinct anatomical pivots required for " + item["link"])
            self.bones[i] = [start] + distinct[-2:] if i == f-1 else distinct[-3:]
            collisions = links[item["link"]].findall("collision")
            if "pad" in item:
                self.pad_offsets[i], self.pad_radii[i] = item["pad"]
            else:
                cap, = [c for c in collisions if c.find("geometry/sphere") is not None]
                self.pad_offsets[i] = _origin(cap, "xyz")
                self.pad_radii[i] = float(cap.find("geometry/sphere").get("radius"))
            cylinders = [c for c in collisions if c.find("geometry/cylinder") is not None]
            if len(cylinders) == 1 and "vertices" not in item:
                shaft = cylinders[0]
                body = shaft.find("geometry/cylinder")
                direction = Rotation.from_euler("xyz", _origin(shaft, "rpy")).apply([0., 0., 1.])
                shafts[i] = np.r_[_origin(shaft, "xyz"), direction,
                                  float(body.get("radius")), .5*float(body.get("length"))]
            if "normal" in item:
                self.normal[i] = unit(np.asarray(item["normal"], dtype=float))
            else:
                forward = unit(self.pad_offsets[i])
                self.normal[i] = unit(forward + unit(np.cross(self.axes[i, -1], forward)))
            if "shell" in item:
                self.body_offsets[i], self.half_extents[i] = item["shell"]
            else:
                box, = [c for c in collisions if c.find("geometry/box") is not None]
                if np.any(_origin(box, "rpy")):
                    raise ValueError("Provide aligned shell dimensions for a rotated box")
                self.body_offsets[i] = _origin(box, "xyz")
                self.half_extents[i] = .5*coordinate(box.find("geometry/box"), "size")
        self.shafts = shafts if np.any(shafts[:, 6]) else None
        metrics = np.r_[self.pad_radii, self.half_extents.ravel(), self.speed, self.upper-self.lower]
        if not np.isfinite(metrics).all() or (metrics <= 0.).any():
            raise ValueError("Invalid finger dimensions or motion limits")
        self.mask = (np.arange(n)[None, :, None] == self.indices[:, None, :]).astype(float)
        self.mask *= np.linalg.norm(self.axes, axis=2)[:, None, :]
        self.pivots = np.stack([self.mask*(np.arange(depth) < col[:, None])[:, None, :]
                                for col in self.bones.T], axis=1)
        self.rows = np.arange(f)
        self.surfaces = self.solids = None
        if any("vertices" in d for d in digits):
            if library is None or not all("vertices" in d for d in digits):
                raise ValueError("Provide all convex pads and the geometry library")
            self.surfaces = ConvexPads(library, [d["vertices"] for d in digits])
        elif library is not None:
            # Reuse the same convex distance primitive for hard phalanges.
            signs = np.array(list(product((-1., 1.), repeat=3)))
            corners = self.body_offsets[:, None]+signs*self.half_extents[:, None]
            self.solids = ConvexPads(library, corners)

    def palm_axes(self):
        # Express human palm coordinates in the robot's palm frame. Neutral
        # long fingers define forward, ordered proximal pivots define lateral.
        joints, _, rot, _ = self.forward(np.zeros(self.n), False)
        long = joints[np.argsort(self.ids)]
        forward = unit((long[:, 1]-long[:, 0]).mean(axis=0))
        side = long[-1, 0]-long[0, 0] if len(long) > 1 else rot[0] @ self.axes[0, -1]
        side = unit(side-(side @ forward)*forward)
        return np.stack((np.cross(side, forward), side, forward))

    def forward(self, q, derivatives=True):
        """Bone origins, pad centres, rotations, normals, then their spatial Jacobians."""
        q = np.asarray(q, dtype=float)
        if q.shape != (self.n,) or not np.isfinite(q).all():
            raise ValueError("Invalid robot hand joint positions")
        rot = np.eye(3)
        vectors = self.axes*q[self.indices, None]
        turns = matrices(Rotation.from_rotvec(vectors.reshape(-1, 3))).reshape(self.fixed.shape)
        pos = np.zeros((self.chain_size, 3))
        origins, axes = [], []
        for k in range(self.indices.shape[1]):
            pos = pos + (rot @ self.offset[:, k, :, None])[..., 0]
            origins.append(pos)
            rot = rot @ self.fixed[:, k]
            axes.append((rot @ self.axes[:, k, :, None])[..., 0])
            rot = rot @ turns[:, k]
        all_points = np.stack(origins, axis=1)
        tips = pos+(rot @ self.pad_offsets[..., None])[..., 0]
        bones = all_points[self.rows[:, None], self.bones]
        normal = (rot @ self.normal[..., None])[..., 0]
        if not derivatives:
            return bones, tips, rot, normal
        axes = np.stack(axes, axis=1)
        point_jac = np.cross(axes[:, None], bones[:, :, None]-all_points[:, None])
        jb = np.einsum("fskj,fsnk->fsjn", point_jac, self.pivots)
        jp = np.einsum("fkj,fnk->fjn", np.cross(axes, tips[:, None]-all_points), self.mask)
        jw = np.einsum("fkj,fnk->fjn", axes, self.mask)
        jn = np.einsum("fkj,fnk->fjn", np.cross(axes, normal[:, None]), self.mask)
        return bones, tips, rot, normal, jb, jp, jw, jn
