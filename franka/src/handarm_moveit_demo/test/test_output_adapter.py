"""Normal following must not inherit the separate boosted-retreat speed cap."""
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from moveit_servo_output_adapter import MoveItServoOutputAdapter
from handarm_moveit_demo.msg import HandCommand


class OutputAdapterSpeedTest(unittest.TestCase):
    def command(self, gain):
        adapter = MoveItServoOutputAdapter.__new__(MoveItServoOutputAdapter)
        adapter.lock = threading.Lock()
        adapter.shaper = Mock(output=np.zeros(6))
        adapter.tick = Mock()
        adapter.geometry_feedback = (dict(
            approved_velocity=[.6, 0., 0., 0., 2.5, 0.], retreat_gain=gain), 100.)
        message = HandCommand()
        message.valid = True
        message.twist.linear.x = .6
        message.twist.angular.y = 2.5
        with patch("moveit_servo_output_adapter.time.monotonic", return_value=100.):
            adapter.command_callback(message)
        return adapter.shaper.update.call_args[0][0]

    def test_normal_feedback_preserves_the_configured_following_request(self):
        np.testing.assert_allclose(self.command(1.), [.6, 0., 0., 0., 2.5, 0.])

    def test_boosted_retreat_keeps_its_conservative_speed_cap(self):
        np.testing.assert_allclose(self.command(2.), [.3, 0., 0., 0., 2., 0.])


if __name__ == "__main__":
    unittest.main()
