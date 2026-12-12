"""Exercise the same retargeter on a 22-axis left Shadow Hand URDF.

Usage: python3 check_shadow_surface.py /path/to/shadow_hand_left.urdf
The external model and its OBJ collision meshes are not bundled.
"""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
sys.path.insert(0, str(PACKAGE/"scripts"))
from continuous_hand import ContinuousHand, distances
from surface_model import SurfaceModel


def shadow_model(path):
    xml = ET.parse(path)
    fingers = ("ff", "mf", "rf", "lf", "th")
    names = [f.upper()+"J"+str(j) for f in fingers
             for j in range(5 if f in ("lf", "th") else 4, 0, -1)]
    digits = []
    for tip, name in zip((8, 12, 16, 20, 4), fingers):
        link = name+"distal"
        mesh = xml.find("link[@name='%s']/collision/geometry/mesh" % link)
        lines = (path.parent/mesh.get("filename")).read_text().splitlines()
        vertices = np.array([np.fromstring(line[2:], sep=" ") for line in lines if line.startswith("v ")])
        vertices *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        # Working centres and shell half-widths for the left-hand OBJ model.
        # FCL computes the gap from the vertices, independently of the radius.
        pad = ([0., .00393, .02493], .01062) if tip == 4 else ([0., .00307, .02412], .00881)
        digits.append(dict(tip=tip, link=link, pad=pad, normal=[0., -1., 1.], vertices=vertices,
                           shell=([0., 0., .012], [.007, .007, .007])))
    return SurfaceModel(path.read_text(), names, "palm", digits,
                        library=PROJECT/".build/devel/lib/libfr3_arm_clearance.so")


def observation(hand):
    # Synthetic marker centres with 5 mm radius. No gesture labels.
    gaps = np.maximum(np.linalg.norm(hand[8::4]-hand[4], axis=1)-.010, 0.)
    return dict(distal_surface_gaps_m=gaps,
                rgbd_fingers=dict(points=hand, gaps_m=gaps, traceable=[True]*4))


def approach(digit, gap):
    from test_retarget import human_hand
    from test_fingertip_graph import aim_finger
    hand = human_hand()
    chain = np.arange(5, 9)+4*digit
    lateral = hand[chain[0], 1]
    target = np.array([.046, .6*lateral, .085])
    aim_finger(hand, chain, target)
    aim_finger(hand, np.arange(1, 5), target-[0., 0., .010+gap])
    return hand


def main(path):
    from test_retarget import human_hand
    model = shadow_model(path)
    ref = human_hand()
    opened = np.zeros(model.n)
    for digit in range(4):
        mapping = ContinuousHand(model, opened, ref, observation(ref))
        q = opened.copy()
        for gap in (.005, .001, 0., .001):
            hand = approach(digit, gap)
            data = observation(hand)
            expected = data["distal_surface_gaps_m"][digit]
            for _ in range(35):
                q = mapping.step(hand, data, q, .05, measured=q)
            actual = distances(model, model.forward(q, False))[0]
            print("%s requested %.3f mm, pad gaps in mm %s" %
                  (("index", "middle", "ring", "little")[digit], 1.e3*expected,
                   np.round(1.e3*actual, 3)))
            if (abs(expected-gap) > .0001 or abs(actual[digit]-gap) > .0005 or
                    (gap > 0. and actual[digit] <= 0.) or np.any(np.delete(actual, digit) <= 0.)):
                raise AssertionError("Wrong aperture or unintended pad overlap")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    main(parser.parse_args().urdf)
