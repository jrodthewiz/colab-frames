"""Offline regression checks. No Colab connection, browser or file output."""
import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import zipfile

import frames
from importlib.util import find_spec

needs_cli = unittest.skipUnless(find_spec('colab_cli'), 'install requirements.txt for lifecycle tests')


class FramesTest(unittest.TestCase):
    def setUp(self):
        self.ref = frames.HERE / "reference"
        self.report = json.loads((self.ref / "report.json").read_bytes())
        self.job = frames.inputs(frames.HERE / "orbit.frag", "640x360", "0,0.65,1.3")
        self.job["gpu"] = "T4"

    def archive(self, corrupt=False):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            for index in range(3):
                name = f"frame-{index:02}.png"
                image = (self.ref / name).read_bytes()
                if corrupt and index == 1:
                    image = image[:70] + b"bad" + image[73:]
                z.writestr(name, image)
            z.writestr("report.json", json.dumps(self.report))
        return out.getvalue()

    def test_known_good_pixels(self):
        self.assertTrue(frames.verify(self.archive(), self.job)["reference_match"])

    def test_corruption(self):
        with self.assertRaisesRegex(frames.Failure, "PNG verification"):
            frames.verify(self.archive(corrupt=True), self.job)

    def test_hardware_and_repeat(self):
        for key, bad in [("renderer", "ANGLE (SwiftShader)"), ("renderer", "NVIDIA L4"),
                         ("repeat_equal", False), ("shader_sha256", "old")]:
            with self.subTest(key=key), patch.dict(self.report, {key:bad}):
                with self.assertRaises(frames.Failure):
                    frames.verify(self.archive(), self.job)

    def test_bounds_before_assignment(self):
        for size, times in [("640x360","nan"), ("10x10","0"), ("640x360","0,1,2,3,4,5,6"),
                            ("1920x1080","0,1"), ("640x360","-1"), ("640x360","a")]:
            with self.subTest(size=size,times=times), self.assertRaises(frames.Failure):
                frames.inputs(frames.HERE / "orbit.frag", size, times)

    @needs_cli
    def test_busy_or_no_balance(self):
        client = Mock()
        for units, active in [(10, ["other"]), (0, [])]:
            client.get_consumption_user_info.return_value.paid_compute_units_balance = units
            client.list_assignments.return_value = active
            with self.assertRaises(frames.Failure), contextlib.redirect_stderr(io.StringIO()):
                frames.run(client, Mock(), self.job, "")
        client.assign.assert_not_called()
        client.unassign.assert_not_called()

    @needs_cli
    def test_render_failure_stops_only_owned_endpoint(self):
        client = Mock()
        state = Mock()
        client.get_consumption_user_info.return_value.paid_compute_units_balance = 1
        client.list_assignments.side_effect = [[], [SimpleNamespace(endpoint="someone-else")]]
        client.assign.return_value = SimpleNamespace(endpoint="owned", runtime_proxy_info=
            SimpleNamespace(url="https://example.invalid", token="fixture", expires_at=lambda:None))
        with patch.object(frames, "dispatch", side_effect=TimeoutError), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(TimeoutError):
            frames.run(client, state, self.job, "")
        client.unassign.assert_called_once_with("owned")
        state.store.remove.assert_called_once_with(state.store.add.call_args.args[0].name)

    def test_stop_requires_google_confirmation(self):
        client = Mock()
        client.list_assignments.return_value = [SimpleNamespace(endpoint="owned")]
        with patch.object(frames.time, "sleep"), self.assertRaisesRegex(frames.Failure,"STOP UNCONFIRMED"):
            frames.release(client, "owned")

    @needs_cli
    def test_interrupted_assignment_looks_up_same_notebook(self):
        from colab_cli.client import Assignment
        client = Mock()
        client.list_assignments.side_effect = [[], [SimpleNamespace(endpoint="peer")]]
        client.get_consumption_user_info.return_value.paid_compute_units_balance = 1
        client.assign.side_effect = KeyboardInterrupt
        recovered = Mock(spec=Assignment, endpoint="mine")
        client._get_assignment.return_value = recovered
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            frames.run(client, Mock(), self.job, "")
        client.assign.assert_called_once()
        self.assertEqual(client._get_assignment.call_args.args[0], client.assign.call_args.args[0])
        client.unassign.assert_called_once_with("mine")


if __name__ == "__main__":
    unittest.main()
