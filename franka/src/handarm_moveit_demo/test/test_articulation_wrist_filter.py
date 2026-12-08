#!/usr/bin/env python3
"""A completed finger gesture must not latch subsequent slow wrist motion."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from handarm_moveit_demo.articulation_wrist_filter import ArticulationWristFilter


class ArticulationWristFilterTests(unittest.TestCase):
    def observe(self, filt, sample, angle=0., shift=0.):
        pose = dict(control_reference_token="same-left-hand", observation_valid=True,
                    source_stamp=sample*.08, position=np.array([shift, 0., 0.]),
                    quaternion=Rotation.from_euler("z", angle, degrees=True).as_quat(),
                    finger_tracking_valid=True,
                    finger_flexion=np.full(5, min(max(sample-5, 0)*.08, .8)))
        filt.update(dict(orientation_channel_valid=True, orientation_held=False), pose)
        return pose

    def test_slow_wrist_motion_after_fingers_stop_has_no_deadband(self):
        filt = ArticulationWristFilter()
        for sample in range(24):
            self.observe(filt, sample)
        for sample in range(24, 70):
            angle = (sample-24)*.6
            shift = (sample-24)*.0005
            pose = self.observe(filt, sample, angle, shift)
            actual = Rotation.from_quat(pose["quaternion"]).as_euler("xyz", degrees=True)[2]
            self.assertAlmostEqual(actual, angle)
            self.assertAlmostEqual(pose["position"][0], shift)
            self.assertFalse(filt.holding)

    def test_small_alternating_drift_during_finger_motion_is_still_held(self):
        filt = ArticulationWristFilter()
        for sample in range(10):
            self.observe(filt, sample)
        for sample in range(10, 18):
            pose = self.observe(filt, sample, (-1)**sample*1.0, (-1)**sample*.002)
            np.testing.assert_allclose(pose["position"], 0., atol=1e-10)
            np.testing.assert_allclose(pose["quaternion"], [0., 0., 0., 1.], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
