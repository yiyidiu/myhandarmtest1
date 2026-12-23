import unittest

import cv2
import numpy as np

from perception_hamer.src.side_contact_image import visible_pinch_opening


class SideContactImageTest(unittest.TestCase):
    def test_closed_outline_and_open_outline(self):
        xy = np.tile([85., 96.], (21, 1))
        xy[0], xy[9] = [93., 151.], [91., 89.]
        xy[4], xy[3] = [47., 83.], [60., 99.]
        xy[5], xy[17] = [92., 94.], [86., 108.]
        xy[8], xy[12], xy[16], xy[20] = [47., 83.], [101., 40.], [110., 45.], [115., 57.]
        q = np.zeros((21, 3))
        q[5, 2] = .07
        vertices = np.array([[47, 83], [71, 76], [85, 106], [64, 101]], dtype=np.int32)

        def image(closed):
            rgb = np.full((180, 160, 3), 105, dtype=np.uint8)
            cv2.polylines(rgb, [vertices], closed, (160, 102, 82), 5)
            return rgb

        self.assertTrue(visible_pinch_opening(image(True), xy, q, np.eye(3)))
        self.assertFalse(visible_pinch_opening(image(False), xy, q, np.eye(3)))
        self.assertIsNone(visible_pinch_opening(None, xy, q, np.eye(3)))
        self.assertIsNone(visible_pinch_opening(image(True), xy, np.zeros_like(q), np.eye(3)))


if __name__ == '__main__':
    unittest.main()
