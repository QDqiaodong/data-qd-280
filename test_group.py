import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from device import Device, DeviceBusy, DeviceError, DeviceGroup

HERE = Path(__file__).resolve().parent
CHILD = HERE / 'group_test_child.py'
CHILD_TWO = HERE / 'group_test_child_two.py'
CHILD_COMPACT = HERE / 'group_test_child_compact.py'
NAMES = ('east', 'west', 'north', 'cold')
GEOM = dict(sectors=64, sector_size=4)


def wait(predicate, message, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(message)


def seed_legacy(tmp, sectors=64, sector_size=4, frames=1, width=4):
    members = {n: tmp / (n + '.img') for n in NAMES}
    for name in members:
        with Device(members[name], sectors=sectors, sector_size=sector_size) as dev:
            for frame in range(frames):
                base = frame * width
                for i in range(width):
                    body = f'{name}{frame}{i}'.encode()
                    dev.write(base + i, body[:sector_size].ljust(sector_size, b'_')).result(10)
                assert dev.flush().result(10) == frame + 1
    return members


def state_file_bytes(state_dir):
    total = 0
    for root, _dirs, files in os.walk(state_dir):
        for name in files:
            total += (Path(root) / name).stat().st_size
    return total


class GroupConstructionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def _open(self, **overrides):
        members = {n: self.base / (n + '.img') for n in ('a', 'b')}
        opts = dict(sectors=8, sector_size=4, queue_limit=4)
        opts.update(overrides)
        return DeviceGroup(members, state_dir=self.base / 'state', **opts)

    def test_invalid_arguments(self):
        members = {n: self.base / (n + '.img') for n in ('a', 'b')}
        with self.assertRaises(ValueError):
            DeviceGroup({}, state_dir=self.base / 'state', sectors=8, sector_size=4)
        with self.assertRaises(ValueError):
            DeviceGroup({'bad name!': self.base / 'x.img'},
                        state_dir=self.base / 's', sectors=8, sector_size=4)
        with self.assertRaises(ValueError):
            DeviceGroup({'a': self.base / 'x.img', 'b': self.base / 'x.img'},
                        state_dir=self.base / 's', sectors=8, sector_size=4)
        with self.assertRaises(ValueError):
            self._open(sectors=0)
        with self.assertRaises(ValueError):
            self._open(sectors=65537)
        with self.assertRaises(ValueError):
            self._open(sector_size=4097)
        with self.assertRaises(ValueError):
            self._open(queue_limit=65)
        with self.assertRaises(ValueError):
            self._open(on_checkpoint=1)
        with self.assertRaises(ValueError):
            self._open(sector_size=0)

    def test_context_manager_and_close_are_idempotent(self):
        group = self._open()
        group.close()
        group.close()
        with self._open() as again:
            self.assertIsNone(again.write('a', 0, b'AAAA').result(5))

    def test_request_validation(self):
        with self._open() as group:
            with self.assertRaises(ValueError):
                group.write('nope', 0, b'AAAA')
            with self.assertRaises(ValueError):
                group.write('a', 8, b'AAAA')
            with self.assertRaises(ValueError):
                group.write('a', 0, b'AB')
            with self.assertRaises(ValueError):
                group.read_committed('nope', 0)
            with self.assertRaises(ValueError):
                group.read_committed('a', -1)
            with self.assertRaises(ValueError):
                group.flush([])
            with self.assertRaises(ValueError):
                group.flush(['a', 'a'])
            with self.assertRaises(ValueError):
                group.flush(['nope'])
            with self.assertRaises(ValueError):
                group.read_many([])
            with self.assertRaises(ValueError):
                group.read_many([('a', 0)] * 33)
            with self.assertRaises(ValueError):
                group.read_many([('a',)])

    def test_state_directory_is_exclusively_locked(self):
        with self._open():
            with self.assertRaises(DeviceError):
                self._open()


class GroupBarrierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_overlapping_barriers_order_by_member_dependencies(self):
        members = seed_legacy(self.base)
        prepared, release = Event(), Event()

        def checkpoint(stage, names):
            if stage == 'after_prepare' and names == ('east', 'west'):
                prepared.set()
                release.wait(10)

        with DeviceGroup(members, state_dir=self.base / 'state',
                         on_checkpoint=checkpoint, **GEOM) as group:
            group.write('east', 0, b'E001').result(5)
            group.write('west', 0, b'W001').result(5)
            group.write('north', 0, b'N001').result(5)
            first = group.flush(['east', 'west'])
            wait(prepared.is_set, 'first barrier never prepared')
            west_read = group.read_committed('west', 0)
            west_write = group.write('west', 0, b'W002')
            second = group.flush(['west', 'north'])
            north_read = group.read_committed('north', 0)
            group.write('cold', 0, b'C001').result(5)
            cold = group.flush(['cold'])
            self.assertEqual(cold.result(5), {'cold': 2})
            for stuck in (first, second, west_read, north_read, west_write):
                self.assertFalse(stuck.done())
            release.set()
            self.assertIsNone(west_write.result(5))
            self.assertEqual(first.result(5), {'east': 2, 'west': 2})
            self.assertEqual(west_read.result(5), b'W001')
            self.assertEqual(second.result(5), {'west': 3, 'north': 2})
            self.assertEqual(north_read.result(5), b'N001')
            many = group.read_many([('east', 0), ('west', 0),
                                    ('north', 0), ('cold', 0),
                                    ('east', 0)]).result(5)
            self.assertEqual(many, (b'E001', b'W002', b'N001',
                                    b'C001', b'E001'))

    def test_staging_boundary_and_unselected_members(self):
        members = {n: self.base / (n + '.img') for n in NAMES}
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as group:
            for sector in range(32):
                self.assertIsNone(
                    group.write('east', sector, b'%04d' % sector).result(5))
            with self.assertRaises(DeviceBusy):
                group.write('east', 32, b'0032').result(5)
            self.assertIsNone(group.write('east', 0, b'NEW0').result(5))
            self.assertIsNone(group.write('west', 0, b'W000').result(5))
            self.assertEqual(group.flush(['east']).result(5), {'east': 1})
            self.assertEqual(group.read_committed('west', 0).result(5),
                             bytes(4))
            self.assertEqual(group.flush(['west']).result(5), {'west': 1})
            self.assertEqual(group.read_committed('west', 0).result(5), b'W000')
            self.assertEqual(group.read_committed('east', 0).result(5), b'NEW0')

    def test_queued_cancellation_releases_the_slot(self):
        members = {n: self.base / (n + '.img') for n in ('east', 'west')}
        parked, release = Event(), Event()

        def checkpoint(stage, names):
            if stage == 'after_prepare':
                parked.set()
                release.wait(10)

        with DeviceGroup(members, state_dir=self.base / 'state',
                         queue_limit=2, on_checkpoint=checkpoint, **GEOM) as group:
            group.write('east', 0, b'E000').result(5)
            barrier = group.flush(['east'])
            wait(parked.is_set, 'barrier never parked')
            queued = group.read_committed('east', 0)
            self.assertFalse(queued.done())
            with self.assertRaises(DeviceBusy):
                group.read_committed('east', 1)
            self.assertTrue(queued.cancel())
            replacement = group.read_committed('east', 1)
            self.assertFalse(replacement.done())
            release.set()
            self.assertEqual(barrier.result(5), {'east': 1})
            self.assertEqual(replacement.result(5), bytes(4))

    def test_empty_barrier_keeps_epochs_and_skips_callbacks(self):
        members = {n: self.base / (n + '.img') for n in ('east', 'west')}
        events = []

        def checkpoint(stage, names):
            events.append((stage, names))

        with DeviceGroup(members, state_dir=self.base / 'state',
                         on_checkpoint=checkpoint, **GEOM) as group:
            self.assertEqual(group.flush(['east', 'west']).result(5),
                             {'east': 0, 'west': 0})
            group.write('east', 0, b'E001').result(5)
            self.assertEqual(group.flush(['east']).result(5), {'east': 1})
            self.assertEqual(group.flush(['east', 'west']).result(5),
                             {'east': 1, 'west': 0})
        self.assertEqual(events, [('after_prepare', ('east',)),
                                  ('after_decision', ('east',))])

    def test_checkpoint_failure_poisons_only_selected_members(self):
        members = seed_legacy(self.base)

        def checkpoint(stage, names):
            if stage == 'after_prepare' and names == ('east', 'west'):
                raise OSError('simulated checkpoint failure')

        with DeviceGroup(members, state_dir=self.base / 'state',
                         on_checkpoint=checkpoint, **GEOM) as group:
            group.write('east', 0, b'ENEW').result(5)
            group.write('west', 0, b'WNEW').result(5)
            group.write('north', 0, b'NNEW').result(5)
            group.write('cold', 0, b'CNEW').result(5)
            self.assertEqual(group.flush(['cold']).result(5), {'cold': 2})
            prepared = Event()
            original = checkpoint

            def once(stage, names):
                if stage == 'after_prepare' and names == ('east', 'west'):
                    prepared.set()
                original(stage, names)

            group._on_checkpoint = once
            first = group.flush(['east', 'west'])
            wait(prepared.is_set, 'fatal barrier never prepared')
            second = group.flush(['west', 'north'])
            west_read = group.read_committed('west', 0)
            for future in (first, second, west_read):
                with self.assertRaises(DeviceError):
                    future.result(5)
            self.assertEqual(group.flush(['north']).result(5), {'north': 2})
            self.assertEqual(group.read_committed('north', 0).result(5), b'NNEW')
            self.assertEqual(group.read_committed('cold', 0).result(5), b'CNEW')
            with self.assertRaises(DeviceError):
                group.read_committed('east', 0).result(5)
            with self.assertRaises(DeviceError):
                group.flush(['east', 'cold']).result(5)
            self.assertEqual(group.read_committed('cold', 0).result(5), b'CNEW')

        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as group:
            self.assertEqual(group.read_committed('east', 0).result(5), b'east')
            self.assertEqual(group.read_committed('west', 0).result(5), b'west')
            self.assertEqual(group.read_committed('north', 0).result(5), b'NNEW')
            self.assertEqual(group.read_committed('cold', 0).result(5), b'CNEW')
            self.assertEqual(
                group.flush(list(NAMES)).result(5),
                {'east': 1, 'west': 1, 'north': 2, 'cold': 2})
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as group:
            self.assertEqual(group.flush(['east', 'west']).result(5),
                             {'east': 1, 'west': 1})
        for name, body, epoch in (('east', b'east', 1), ('west', b'west', 1),
                                  ('north', b'NNEW', 2), ('cold', b'CNEW', 2)):
            with Device(members[name], **GEOM) as dev:
                self.assertEqual(dev.read_committed(0).result(5), body)
                self.assertEqual(dev.flush().result(5), epoch)
        self.assertLessEqual(state_file_bytes(self.base / 'state'), 64 * 1024)

    def _run_child(self, base, stage, sectors=64, sector_size=4):
        result = subprocess.run(
            [sys.executable, '-I', str(CHILD), stage, str(base),
             str(sectors), str(sector_size)],
            timeout=60, check=False)
        self.assertEqual(result.returncode, 17)

    def test_process_exit_before_and_after_decision(self):
        for stage, east_body, east_epoch in (
                ('after_prepare', b'east', 1),
                ('after_decision', b'ENEW', 2)):
            with self.subTest(stage=stage):
                with TemporaryDirectory() as folder:
                    base = Path(folder)
                    members = seed_legacy(base)
                    self._run_child(base, stage)
                    state = base / 'state'
                    self.assertLessEqual(state_file_bytes(state), 4 * 1024 * 1024)
                    with DeviceGroup(members, state_dir=state, **GEOM) as group:
                        values = group.read_many(
                            [(n, 0) for n in NAMES]).result(5)
                        epochs = group.flush(list(NAMES)).result(5)
                    self.assertEqual(values, (
                        east_body.ljust(4, b'_') if len(east_body) < 4 else east_body,
                        b'WNEW' if stage == 'after_decision' else b'west',
                        b'nort', b'CNEW'))
                    self.assertEqual(epochs, {
                        'east': east_epoch,
                        'west': east_epoch,
                        'north': 1, 'cold': 2})
                    with DeviceGroup(members, state_dir=state, **GEOM) as group:
                        self.assertEqual(
                            group.read_many([(n, 0) for n in NAMES]).result(5),
                            values)
                        self.assertEqual(group.flush(list(NAMES)).result(5), epochs)
                    for name, body, epoch in zip(NAMES, values,
                                                 (epochs[n] for n in NAMES)):
                        with Device(members[name], **GEOM) as dev:
                            self.assertEqual(dev.read_committed(0).result(5), body)
                            self.assertEqual(dev.flush().result(5), epoch)
                    self.assertLessEqual(state_file_bytes(state), 64 * 1024)

    def test_large_legacy_image_needs_no_image_sized_scratch(self):
        sectors, sector_size = 4096, 4096
        for stage in ('after_prepare', 'after_decision'):
            with self.subTest(stage=stage):
                with TemporaryDirectory() as folder:
                    base = Path(folder)
                    members = seed_legacy(base, sectors=sectors,
                                          sector_size=sector_size,
                                          frames=5, width=400)
                    image_size = members['east'].stat().st_size
                    self.assertGreater(image_size, 4 * 1024 * 1024)
                    self._run_child(base, stage, sectors, sector_size)
                    with DeviceGroup(members, state_dir=base / 'state',
                                     sectors=sectors, sector_size=sector_size) as group:
                        epochs = group.flush(list(NAMES)).result(10)
                        east = group.read_committed('east', 0).result(10)
                    if stage == 'after_prepare':
                        self.assertEqual(epochs['east'], 5)
                        self.assertTrue(east.startswith(b'east0'))
                    else:
                        self.assertEqual(epochs['east'], 6)
                        self.assertEqual(east, b'ENEW'.ljust(sector_size, b'_'))
                    self.assertFalse(
                        list(base.glob('*.compact.tmp')))
                    with Device(members['east'], sectors=sectors,
                                sector_size=sector_size) as dev:
                        self.assertEqual(dev.flush().result(10), epochs['east'])
                    self.assertLessEqual(
                        state_file_bytes(base / 'state'), 64 * 1024)

    def test_reopen_with_changed_configuration_is_rejected(self):
        members = seed_legacy(self.base)
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM):
            pass
        with self.assertRaises(DeviceError):
            DeviceGroup(members, state_dir=self.base / 'state',
                        sectors=32, sector_size=4)
        with self.assertRaises(DeviceError):
            DeviceGroup(members, state_dir=self.base / 'state',
                        sectors=64, sector_size=8)

    def test_durable_view_does_not_mix_two_barriers(self):
        members = {n: self.base / (n + '.img') for n in ('east', 'west')}
        parked, release = Event(), Event()

        def checkpoint(stage, names):
            if stage == 'after_prepare':
                parked.set()
                release.wait(10)

        with DeviceGroup(members, state_dir=self.base / 'state',
                         on_checkpoint=checkpoint, **GEOM) as group:
            group.write('east', 0, b'E001').result(5)
            group.write('west', 0, b'W001').result(5)
            barrier = group.flush(['east', 'west'])
            wait(parked.is_set, 'barrier parked')
            reader = group.read_many([('east', 0), ('west', 0)])
            self.assertFalse(reader.done())
            release.set()
            self.assertEqual(barrier.result(5), {'east': 1, 'west': 1})
            self.assertEqual(reader.result(5), (b'E001', b'W001'))

    def test_complete_corrupt_group_frame_is_rejected(self):
        # A process exit at after_prepare leaves a complete, undecided GRP1
        # frame on the images.  Corrupting it must not be treated as an
        # incomplete tail that can be trimmed.
        with TemporaryDirectory() as folder:
            base = Path(folder)
            members = seed_legacy(base)
            self._run_child(base, 'after_prepare')
            east_path = members['east']
            data = east_path.read_bytes()
            self.assertIn(b'GRP1', data)
            corrupted = bytearray(data)
            corrupted[-1] ^= 1
            east_path.write_bytes(corrupted)
            with self.assertRaises(DeviceError):
                DeviceGroup(members, state_dir=base / 'state', **GEOM)
            self.assertEqual(east_path.read_bytes(), bytes(corrupted))

    def test_undecided_prepare_frame_is_discarded_on_reopen(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            members = seed_legacy(base)
            self._run_child(base, 'after_prepare')
            self.assertIn(b'GRP1', members['east'].read_bytes())
            self.assertIn(b'GRP1', members['west'].read_bytes())
            # Reopen reconciles against the absent decision and truncates.
            with DeviceGroup(members, state_dir=base / 'state', **GEOM) as group:
                self.assertEqual(group.read_committed('east', 0).result(5), b'east')
                self.assertEqual(group.read_committed('west', 0).result(5), b'west')
                self.assertEqual(group.flush(['east', 'west']).result(5),
                                 {'east': 1, 'west': 1})
            self.assertNotIn(b'GRP1', members['east'].read_bytes())
            self.assertNotIn(b'GRP1', members['west'].read_bytes())

    def test_decided_frame_survives_a_later_undecided_tail(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            members = {'a': base / 'a.img'}
            with DeviceGroup(members, state_dir=base / 'state',
                             sectors=8, sector_size=4) as group:
                group.write('a', 0, b'ONE0').result(5)
                self.assertEqual(group.flush(['a']).result(5), {'a': 1})
            result = subprocess.run(
                [sys.executable, '-I', str(CHILD_TWO), str(base)],
                timeout=60, check=False)
            self.assertEqual(result.returncode, 17)
            # One decided GRP1 frame (header + trailer) plus one undecided
            # prepare frame (header only).
            self.assertEqual(members['a'].read_bytes().count(b'GRP1'), 3)
            with DeviceGroup(members, state_dir=base / 'state',
                             sectors=8, sector_size=4) as group:
                self.assertEqual(group.flush(['a']).result(5), {'a': 2})
                self.assertEqual(group.read_committed('a', 0).result(5), b'TWO0')
            self.assertNotIn(b'TRE0', members['a'].read_bytes())

    def test_compacted_snapshot_survives_a_later_crash(self):
        # In-run compaction writes a full-state GRP1 snapshot whose epoch jumps
        # ahead; a later crash leaves one more undecided prepare frame on top.
        # Reopen must adopt the snapshot, then reconcile the newer decision.
        with TemporaryDirectory() as folder:
            base = Path(folder)
            members = {'a': base / 'a.img'}
            with DeviceGroup(members, state_dir=base / 'state',
                             sectors=64, sector_size=4) as group:
                group.write('a', 0, b'INIT').result(5)
                self.assertEqual(group.flush(['a']).result(5), {'a': 1})
            result = subprocess.run(
                [sys.executable, '-I', str(CHILD_COMPACT), str(base)],
                timeout=60, check=False)
            self.assertEqual(result.returncode, 17)
            with DeviceGroup(members, state_dir=base / 'state',
                             sectors=64, sector_size=4) as group:
                self.assertEqual(group.flush(['a']).result(5), {'a': 8})
                self.assertEqual(
                    group.read_many([('a', i) for i in range(7)]).result(5),
                    tuple(b'%04d' % i for i in range(7)))
                self.assertEqual(group.read_committed('a', 6).result(5), b'0006')
            with Device(members['a'], sectors=64, sector_size=4) as legacy:
                self.assertEqual(legacy.flush().result(5), 8)
                self.assertEqual(legacy.read_committed(6).result(5), b'0006')


if __name__ == '__main__':
    unittest.main()
