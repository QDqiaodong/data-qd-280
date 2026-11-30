import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from demo import OPTIONS, start_interrupted
from device import Device, DeviceBusy, DeviceError


class DeviceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'disk.img'

    def test_each_flush_commits_only_the_submitted_prefix(self):
        with Device(self.path, **OPTIONS) as device:
            first = device.write(0, b'OLD!')
            early = device.read_committed(0)
            barrier1 = device.flush()
            second = device.write(0, b'NEW!')
            midway = device.read_committed(0)
            barrier2 = device.flush()
            self.assertIsNone(first.result(3))
            self.assertEqual(early.result(3), bytes(4))
            self.assertEqual(barrier1.result(3), 1)
            self.assertIsNone(second.result(3))
            self.assertEqual(midway.result(3), b'OLD!')
            self.assertEqual(barrier2.result(3), 2)
        with Device(self.path, **OPTIONS) as device:
            self.assertEqual(device.read_committed(0).result(3), b'NEW!')

    def test_interrupted_child_leaves_only_last_complete_barrier(self):
        with Device(self.path, **OPTIONS) as device:
            device.write(0, b'KEEP').result(3)
            self.assertEqual(device.flush().result(3), 1)
        stable_size = self.path.stat().st_size
        self.assertEqual(start_interrupted(self.path), 17)
        self.assertGreater(self.path.stat().st_size, stable_size)
        with Device(self.path, **OPTIONS) as device:
            self.assertEqual(self.path.stat().st_size, stable_size)
            self.assertEqual(device.read_committed(0).result(3), b'KEEP')
            self.assertEqual(device.read_committed(1).result(3), bytes(4))
            device.write(1, b'BACK').result(3)
            self.assertEqual(device.flush().result(3), 2)
        with Device(self.path, **OPTIONS) as device:
            self.assertEqual(device.read_committed(1).result(3), b'BACK')

    def test_a_flush_in_progress_holds_the_only_async_queue_slot(self):
        staged, resume = Event(), Event()

        def wait_at_fragment(_epoch):
            staged.set()
            if not resume.wait(3):
                raise TimeoutError('test did not release the flush')

        with Device(self.path, **OPTIONS, queue_limit=1, on_fragment=wait_at_fragment) as device:
            device.write(0, b'KEEP').result(3)
            barrier = device.flush()
            try:
                self.assertTrue(staged.wait(3))
                self.assertFalse(barrier.done())
                with self.assertRaises(DeviceBusy):
                    device.write(1, b'NEXT')
            finally:
                resume.set()
            self.assertEqual(barrier.result(3), 1)

    def test_complete_corrupt_frame_is_not_silently_discarded(self):
        with Device(self.path, **OPTIONS) as device:
            device.write(0, b'KEEP').result(3)
            device.flush().result(3)
        data = self.path.read_bytes()
        self.path.write_bytes(data[:-1] + bytes((data[-1] ^ 1,)))
        corrupted = self.path.read_bytes()
        with self.assertRaisesRegex(DeviceError, 'checksum'):
            Device(self.path, **OPTIONS)
        self.assertEqual(self.path.read_bytes(), corrupted)
