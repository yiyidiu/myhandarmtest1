"""Ground-truth sphere surfaces photographed by an independent synthetic pinhole camera."""
import unittest

import cv2
import numpy as np

from test_retarget import PROJECT  # Adds the workspace to the Noetic test path.
from perception_hamer.src.rgbd_fingers import cell_separation, identifiable_chains, observe_rgbd_fingers


INTRINSICS = dict(fx=740., fy=740., ppx=155., ppy=120., width=320, height=240,
                  coeffs=[0.]*5, distortion_model='none')
RADII = np.array([.007, .0075, .0073, .0092])
TIPS = np.array([8, 12, 16, 4])


def capture(opening, depth_offset=0., landmark_error_px=0.):
    """Render the visible skin and true nearest surface depth, including occlusion."""
    separation = RADII[0]+RADII[3]+opening
    lateral = np.sqrt(max(0., separation**2-depth_offset**2))
    centres = np.array([[lateral/2, -.023, .600+depth_offset/2], [.043, -.045, .602],
                        [.072, -.034, .600], [-lateral/2, -.023, .600-depth_offset/2]])
    joints = np.zeros((21, 3))
    joints[:, 2] = .61
    joints[0, :2] = [0., .049]
    joints[TIPS] = centres
    slopes = [.45, .06, .06, -.54]
    for tip, centre, slope in zip(TIPS, centres, slopes):
        for step, length in enumerate([.017, .038, .061], 1):
            joints[tip-step] = centre+[slope*length, length, .004*step]
    joints[17:] = [[.080, .04, .610], [.084, .02, .610], [.084, 0., .610], [.084, -.02, .610]]
    uv = 740*joints[:, :2]/joints[:, 2, None]+[155, 120]
    rgb = np.full((240, 320, 3), [115, 117, 118], np.uint8)
    depth = np.full((240, 320), 1600, np.uint16)
    skin = (170, 103, 90)
    hull = cv2.convexHull(np.rint(uv[[0, 5, 9, 13, 17]]).astype(np.int32))
    cv2.fillConvexPoly(rgb, hull, skin)
    cv2.fillConvexPoly(depth, hull, 610)
    for tip in TIPS:
        for joint in (tip-3, tip-2):
            a, b = np.rint(uv[[joint, joint+1]]).astype(int)
            cv2.line(rgb, tuple(a), tuple(b), skin, 6)
            cv2.line(depth, tuple(a), tuple(b), int(1000*joints[joint, 2]), 6)
    y, x = np.mgrid[:240, :320]
    rays = np.stack(((x-155)/740, (y-120)/740, np.ones_like(y)), axis=2)
    aa = np.sum(rays**2, axis=2)
    for centre, radius in zip(centres, RADII):
        bb = rays @ centre
        discriminant = bb**2-aa*(centre@centre-radius**2)
        distance = (bb-np.sqrt(np.maximum(0., discriminant)))/aa
        visible = (discriminant >= 0) & (1000*distance < depth)
        depth[visible] = np.rint(1000*distance[visible]).astype(np.uint16)
        rgb[visible] = skin
    uv[8, 0] -= landmark_error_px
    uv[4, 0] += landmark_error_px
    x, y = np.rint(uv).astype(int).T
    surface = depth[y, x].astype(float)*.001
    surface[surface > 1.] = np.nan
    return rgb, uv, surface, joints, depth


class PadMeasurementTests(unittest.TestCase):
    def measure(self, opening, depth_offset=0., error_px=0.):
        rgb, xy, skin, joints, depth = capture(opening, depth_offset, error_px)
        data = observe_rgbd_fingers(rgb, xy, skin, joints, np.eye(3), INTRINSICS, RADII,
                                    aligned_depth=depth, depth_scale=.001, reconstructed_gaps=np.zeros(3))
        self.assertIsNotNone(data)
        return data

    def test_openings_survive_in_both_directions_and_with_offset_rays(self):
        for amount in (.015, .005, .002, .001, 0., .001, .005):
            for depth_offset, pixel_error in ((0., 2.), (.010, 0.)):
                with self.subTest(opening=amount, depth_offset=depth_offset):
                    gap = self.measure(amount, depth_offset, pixel_error)['gaps_m'][0]
                    self.assertAlmostEqual(gap, amount, delta=.001)
                    self.assertEqual(gap == 0., amount == 0.)

    def test_foreshortened_pads_with_inward_pixel_bias(self):
        # Both near tips drift two pixels toward each other. At an axial
        # offset the projected discs overlap even with a real air gap.
        for gap in (.002, .001, 0., .001, .005):
            data = self.measure(gap, .010, 2.)
            self.assertEqual(data['gaps_m'][0] == 0., gap == 0.)
            self.assertAlmostEqual(data['gaps_m'][0], gap, delta=.001)
        hidden = self.measure(.012, RADII[0]+RADII[3]+.012, 2.)
        self.assertIsNone(hidden['bounds_m'][0][1])

    def test_completely_hidden_rear_pad_cannot_confirm_contact(self):
        actual_opening = .012
        data = self.measure(actual_opening, RADII[0]+RADII[3]+actual_opening)
        self.assertIsNone(data['gaps_m'][0])
        self.assertIsNone(data['bounds_m'][0][1])

    def test_missing_same_frame_landmarks_cannot_drive_the_hand(self):
        rgb, _, skin, joints, depth = capture(.005)
        self.assertIsNone(observe_rgbd_fingers(rgb, None, skin, joints, np.eye(3), INTRINSICS, RADII,
                                               aligned_depth=depth, depth_scale=.001))

    def test_close_background_does_not_fill_a_visible_slit(self):
        rgb, xy, skin, joints, depth = capture(.005, landmark_error_px=2.)
        depth[depth == 1600] = 640  # A board 4 cm behind the fingers.
        data = observe_rgbd_fingers(rgb, xy, skin, joints, np.eye(3), INTRINSICS, RADII,
                                    aligned_depth=depth, depth_scale=.001, reconstructed_gaps=np.zeros(3))
        self.assertGreater(data['gaps_m'][0], .003)
        self.assertTrue(data['visible_slit'][0])

    def test_overlapping_roots_can_be_separated_away_from_the_thumb(self):
        _, xy, _, _, _ = capture(.005)
        xy[5] = xy[9]
        xy[4] = [80., 110.]
        xy[7:9] = [[140., 100.], [140., 80.]]
        xy[11:13] = [[170., 100.], [170., 80.]]
        other = xy.copy()
        # Only the colour image fully resolves the two fingertip discs.
        other[12] = [153., 80.]
        z, radii = np.full(21, .6), RADII*740/.6
        self.assertTrue(identifiable_chains(xy, other, z, radii)[0])
        z[11] = np.nan
        self.assertFalse(identifiable_chains(xy, other, z, radii)[0])
        z[11], other[12, 0] = .6, 127.
        self.assertFalse(identifiable_chains(xy, other, z, radii)[0])
        other[12, 0] = 153.
        xy[4] = xy[8]
        self.assertFalse(identifiable_chains(xy, other, z, radii)[0])

    def test_side_view_needs_concordant_distal_tracks_and_depth(self):
        _, xy, _, _, _ = capture(.0)
        xy[5] = xy[9]  # index and middle roots coincide in the camera
        z = np.full(21, .6)
        radii = RADII*740/.6
        other = xy.copy()
        self.assertTrue(identifiable_chains(xy, other, z, radii)[0])
        other[7:9], other[11:13] = xy[11:13], xy[7:9]
        self.assertFalse(identifiable_chains(xy, other, z, radii)[0])
        z[12] = np.nan
        self.assertFalse(identifiable_chains(xy, xy, z, radii)[0])
        z[12] = .6
        xy[12] = xy[8]
        self.assertFalse(identifiable_chains(xy, xy, z, radii)[0])

    def test_distal_joint_can_identify_a_remote_neighbour_without_its_tip_depth(self):
        _, xy, _, _, _ = capture(.0)
        xy[5] = xy[9]
        radii = RADII*740/.6
        z = np.full(21, .6)
        z[12] = np.nan
        second = z.copy()
        self.assertTrue(identifiable_chains(xy, xy, z, radii, second)[0])
        second[11] = np.nan
        self.assertFalse(identifiable_chains(xy, xy, z, radii, second)[0])
        other = xy.copy()
        other[11] += [0., 2*radii[1]]
        self.assertFalse(identifiable_chains(xy, other, z, radii, z)[0])
        # A knuckle alone cannot identify the finger touching the thumb.
        z[12], z[8] = .6, np.nan
        self.assertFalse(identifiable_chains(xy, xy, z, radii, z)[0])

    def test_shared_foreground_with_two_projections_still_has_no_upper_bound(self):
        rgb, xy, skin, joints, depth = capture(.012, RADII[0]+RADII[3]+.012)
        data = observe_rgbd_fingers(rgb, xy, skin, joints, np.eye(3), INTRINSICS, RADII,
                                    aligned_depth=depth, depth_scale=.001, reconstructed_gaps=np.zeros(3),
                                    primary_pixels=xy, primary_depths=skin)
        self.assertIsNone(data["gaps_m"][0])
        self.assertIsNone(data["bounds_m"][0][1])

    def test_clipped_search_discs_without_visible_slit_preserve_uncertainty(self):
        rgb, xy, skin, joints, depth = capture(.005)
        # Cover only the slit. The same two search discs stay disjoint.
        x, y = np.rint(xy[4]).astype(int)
        last = int(round(xy[8, 0]))
        rgb[y-4:y+5, x:last] = (170, 103, 90)
        depth[y-4:y+5, x:last] = 597
        def measure(rgb, depth, origin):
            return observe_rgbd_fingers(rgb, xy, skin, joints, np.eye(3), INTRINSICS, RADII,
                                        image_origin=origin, aligned_depth=depth, depth_scale=.001,
                                        reconstructed_gaps=np.zeros(3), primary_pixels=xy)
        data = measure(rgb, depth, (0, 0))
        cropped = measure(rgb[12:, 36:], depth[12:, 36:], (36, 12))
        self.assertIsNone(data["gaps_m"][0])
        self.assertEqual(data["bounds_m"][0][0], 0.)
        self.assertGreater(data["bounds_m"][0][1], .0)
        np.testing.assert_allclose(data["bounds_m"], cropped["bounds_m"])

    def test_high_resolution_distance_preserves_pixel_and_depth_units(self):
        y, x = np.mgrid[:15, :15]
        front = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 600)))
        back = front + [17, 0, 5]
        units = np.array([.0008, .0008, .001])
        self.assertAlmostEqual(cell_separation(front, back, units), np.hypot(.0016, .004))


if __name__ == '__main__':
    unittest.main()
