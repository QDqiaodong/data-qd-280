import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from device import (Device, DeviceBusy, DeviceError, DeviceGroup,
                    MirrorNotReady)

HERE = Path(__file__).resolve().parent
CHILD_MIRROR = HERE / 'group_test_child_mirror.py'
GEOM = dict(sectors=64, sector_size=4)


def wait(predicate, message, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(message)


def state_file_bytes(state_dir):
    total = 0
    for root, _dirs, files in os.walk(state_dir):
        for name in files:
            total += (Path(root) / name).stat().st_size
    return total


def seed_members(base, names=('east', 'west'), writes=None):
    members = {name: base / (name + '.img') for name in names}
    for name in names:
        with Device(members[name], **GEOM) as dev:
            for sector, body in (writes or {}).get(name, {}).items():
                dev.write(sector, body).result(5)
            dev.flush().result(5)
    return members


def drain(handle, limit=32):
    seen = []
    while True:
        batch = handle.read_next(limit)
        if not batch:
            return seen
        seen.extend(batch)


class MirrorConstructionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def _open(self, **overrides):
        members = {n: self.base / (n + '.img') for n in ('east', 'west')}
        opts = dict(GEOM)
        opts.update(overrides)
        return DeviceGroup(members, state_dir=self.base / 'state', **opts)

    def test_mirror_argument_validation(self):
        with self.assertRaises(ValueError):
            self._open(mirror='east')
        with self.assertRaises(ValueError):
            self._open(mirror=('east',))
        with self.assertRaises(ValueError):
            self._open(mirror=('east', self.base / 'm.img', 'extra'))
        with self.assertRaises(ValueError):
            self._open(mirror=('nope', self.base / 'm.img'))
        with self.assertRaises(ValueError):
            self._open(mirror=(1, self.base / 'm.img'))
        with self.assertRaises(ValueError):
            self._open(mirror=('east', ''))
        with self.assertRaises(ValueError):
            self._open(mirror=('east', self.base / 'east.img'))
        with self.assertRaises(ValueError):
            self._open(mirror=('east', self.base / 'state'))
        with self.assertRaises(ValueError):
            self._open(mirror=('east', self.base / 'state' / 'm.img'))
        with self.assertRaises(ValueError):
            self._open(mirror=('east', self.base / 'm.img'),
                       on_mirror_checkpoint=1)

    def test_mirror_request_validation(self):
        with self._open(mirror=('east', self.base / 'm.img')) as group:
            with self.assertRaises(ValueError):
                group.rebuild_mirror('west')
            with self.assertRaises(ValueError):
                group.rebuild_mirror('nope')
            with self.assertRaises(ValueError):
                group.rebuild_mirror('east', limit=0)
            with self.assertRaises(ValueError):
                group.rebuild_mirror('east', limit=33)
            with self.assertRaises(ValueError):
                group.rebuild_mirror('east', limit=True)
            with self.assertRaises(ValueError):
                group.rebuild_mirror('east', limit=2.0)
            with self.assertRaises(ValueError):
                group.read_mirror('west', 0)
            with self.assertRaises(ValueError):
                group.read_mirror('nope', 0)
            with self.assertRaises(ValueError):
                group.read_mirror('east', 64)
            with self.assertRaises(ValueError):
                group.read_mirror('east', -1)
            with self.assertRaises(ValueError):
                group.flush(['east'], require_mirror=1)
            with self.assertRaises(ValueError):
                group.flush(['east'], require_mirror='yes')
            with self.assertRaises(ValueError):
                group.flush(['west'], require_mirror=True)
            with self.assertRaises(ValueError):
                group.flush(['east', 'west', 'east'], require_mirror=True)
        plain_members = {n: self.base / 'plain' / (n + '.img')
                         for n in ('east', 'west')}
        with DeviceGroup(plain_members, state_dir=self.base / 'plain-state',
                         **GEOM) as group:
            with self.assertRaises(ValueError):
                group.flush(['east'], require_mirror=True)
            with self.assertRaises(ValueError):
                group.rebuild_mirror('east')
            with self.assertRaises(ValueError):
                group.read_mirror('east', 0)

    def test_first_enable_lifecycle_and_config_matching(self):
        members = {n: self.base / (n + '.img') for n in ('east', 'west')}
        # The group may already have history when the mirror is enabled.
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as group:
            group.write('east', 0, b'E0__').result(5)
            self.assertEqual(group.flush(['east']).result(5), {'east': 1})
        mirror_path = self.base / 'east.mirror'
        opts = dict(GEOM, mirror=('east', mirror_path))
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            self.assertEqual(group.read_committed('east', 0).result(5), b'E0__')
            self.assertEqual(mirror_path.stat().st_size, 64 * 4)
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 0).result(5)
            self.assertEqual(group.rebuild_mirror('east', limit=1).result(5),
                             {'copied': 1, 'remaining': 63})
        # Reopening with the same mirror configuration works.
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0__')
        # A different mirror configuration is not silently accepted.
        with self.assertRaises(DeviceError):
            DeviceGroup(members, state_dir=self.base / 'state',
                        mirror=('east', self.base / 'other.mirror'), **GEOM)
        with self.assertRaises(DeviceError):
            DeviceGroup(members, state_dir=self.base / 'state',
                        mirror=('west', mirror_path), **GEOM)
        with self.assertRaises(DeviceError):
            DeviceGroup(members, state_dir=self.base / 'state', **GEOM)
        # First enable requires the mirror path to not exist yet.
        with DeviceGroup(members, state_dir=self.base / 's2', **GEOM):
            pass
        (self.base / 'exists.mirror').write_bytes(b'')
        with self.assertRaises(DeviceError):
            DeviceGroup(members, state_dir=self.base / 's2',
                        mirror=('east', self.base / 'exists.mirror'), **GEOM)
        self.assertLessEqual(state_file_bytes(self.base / 'state'), 64 * 1024)


class MirrorRebuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_rebuild_progress_survives_reopen_and_barrier_admission(self):
        members = seed_members(self.base, writes={
            'east': {0: b'E0__', 1: b'E1__'},
            'west': {0: b'W0__'},
        })
        mirror_path = self.base / 'east.mirror'
        opts = dict(GEOM, mirror=('east', mirror_path))
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            # Unconfirmed sectors fail even though the image is all zero.
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 0).result(5)
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 63).result(5)
            self.assertEqual(mirror_path.stat().st_size, 64 * 4)
            step = group.rebuild_mirror('east', limit=2).result(5)
            self.assertEqual(step, {'copied': 2, 'remaining': 62})
        # Confirmed progress survives a clean close and reopen.
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0__')
            self.assertEqual(group.read_mirror('east', 1).result(5), b'E1__')
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 2).result(5)
            # Rebuild and empty barriers never advance an epoch.
            self.assertEqual(group.flush(['east']).result(5), {'east': 1})
            # An empty dual-copy barrier is refused by the same admission
            # rule while the mirror lags.
            with self.assertRaises(MirrorNotReady):
                group.flush(['east'], require_mirror=True).result(5)
            # A dual-copy barrier is refused while the mirror lags.
            group.write('east', 0, b'E0N_').result(5)
            group.write('west', 0, b'W0N_').result(5)
            with self.assertRaises(MirrorNotReady):
                group.flush(['east', 'west'], require_mirror=True).result(5)
            # The refusal consumed nothing: committed values and epochs stay.
            self.assertEqual(group.read_committed('east', 0).result(5), b'E0__')
            self.assertEqual(group.read_committed('west', 0).result(5), b'W0__')
            handle = group.begin_backup(['east', 'west']).result(5)
            self.assertEqual(handle.epochs, {'east': 1, 'west': 1})
            handle.close()
            # The staged writes commit through an ordinary barrier as-is.
            self.assertEqual(group.flush(['east', 'west']).result(5),
                             {'east': 2, 'west': 2})
            self.assertEqual(group.read_committed('east', 0).result(5), b'E0N_')
            self.assertEqual(group.read_committed('west', 0).result(5), b'W0N_')

    def test_rebuild_pauses_without_blocking_foreground(self):
        members = seed_members(self.base, writes={
            'east': {i: b'E%d__' % i for i in range(4)},
            'west': {0: b'W0__'},
        })
        mirror_path = self.base / 'east.mirror'
        captured, release = Event(), Event()
        state = {'park': False, 'fail': False}
        calls = []

        def mirror_checkpoint(stage, member, sectors):
            calls.append((stage, member, sectors))
            if state['fail']:
                state['fail'] = False
                raise OSError('simulated mirror checkpoint failure')
            if state['park'] and stage == 'after_capture':
                captured.set()
                release.wait(10)

        opts = dict(GEOM, mirror=('east', mirror_path), queue_limit=1,
                    on_mirror_checkpoint=mirror_checkpoint)
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            # Confirm sectors 0 and 1; the next step parks after capture.
            self.assertEqual(group.rebuild_mirror('east', limit=2).result(5),
                             {'copied': 2, 'remaining': 62})
            state['park'] = True
            parked = group.rebuild_mirror('east', limit=2)
            wait(captured.is_set, 'rebuild never captured its batch')
            # The callback reports the captured batch for the mirrored member.
            self.assertEqual(calls[-1], ('after_capture', 'east', (2, 3)))
            # The parked step holds the rebuild slot, not a queue slot.
            with self.assertRaises(DeviceBusy):
                group.rebuild_mirror('east')
            # Foreground reads, writes and an ordinary barrier finish first,
            # even with a single request queue slot.
            group.write('east', 1, b'E1N_').result(5)   # confirmed address
            group.write('east', 2, b'E2N_').result(5)   # just-captured address
            group.write('west', 0, b'W1__').result(5)
            self.assertEqual(group.flush(['east', 'west']).result(5),
                             {'east': 2, 'west': 2})
            self.assertEqual(group.read_committed('east', 2).result(5), b'E2N_')
            self.assertFalse(parked.done())
            # The unchanged confirmed address is still served from the mirror.
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0__')
            # Changed addresses must not serve stale bytes.
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 1).result(5)
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 2).result(5)
            release.set()
            # The captured old value of sector 2 must not become readable:
            # only the untouched captured sector 3 is confirmed by this step
            # (sector 1 was evicted by the barrier, so 62 remain).
            self.assertEqual(parked.result(5), {'copied': 1, 'remaining': 62})
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 2).result(5)
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 1).result(5)
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0__')
            self.assertEqual(group.read_mirror('east', 3).result(5), b'E3__')
            # Finish the rebuild in small batches.
            while True:
                step = group.rebuild_mirror('east', limit=2).result(5)
                if step['remaining'] == 0:
                    break
            self.assertEqual(group.rebuild_mirror('east').result(5),
                             {'copied': 0, 'remaining': 0})
            # The mirror now serves the new committed bytes from the image.
            self.assertEqual(group.read_mirror('east', 1).result(5), b'E1N_')
            self.assertEqual(group.read_mirror('east', 2).result(5), b'E2N_')
            raw = mirror_path.read_bytes()
            self.assertEqual(raw[0:4], b'E0__')
            self.assertEqual(raw[4:8], b'E1N_')
            self.assertEqual(raw[8:12], b'E2N_')
            self.assertEqual(raw[12:16], b'E3__')
            # Group backups still deliver their own slice of the group.
            handle = group.begin_backup(['east', 'west']).result(5)
            seen = {(m, s): body for m, s, body in drain(handle)}
            self.assertEqual(len(seen), 2 * 64)
            self.assertEqual(seen[('east', 1)], b'E1N_')
            self.assertEqual(seen[('east', 2)], b'E2N_')
            self.assertEqual(seen[('west', 0)], b'W1__')
            # With the mirror caught up, a dual-copy barrier commits and the
            # mirror is immediately readable with the new values.
            group.write('east', 1, b'E1X_').result(5)
            group.write('west', 1, b'W1X_').result(5)
            self.assertEqual(
                group.flush(['east', 'west'], require_mirror=True).result(5),
                {'east': 3, 'west': 3})
            self.assertEqual(group.read_mirror('east', 1).result(5), b'E1X_')
            self.assertEqual(mirror_path.read_bytes()[4:8], b'E1X_')
            # An empty dual-copy barrier is admitted and moves nothing.
            self.assertEqual(
                group.flush(['east', 'west'], require_mirror=True).result(5),
                {'east': 3, 'west': 3})
            # A rebuild checkpoint failure fails the step alone.
            group.write('east', 4, b'E4N_').result(5)
            self.assertEqual(group.flush(['east']).result(5), {'east': 4})
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 4).result(5)
            state['fail'] = True
            with self.assertRaises(DeviceError):
                group.rebuild_mirror('east', limit=2).result(5)
            # Confirmed ranges stay readable and the group stays usable.
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0__')
            group.write('west', 2, b'W2__').result(5)
            self.assertEqual(group.flush(['west']).result(5), {'west': 4})
            step = group.rebuild_mirror('east', limit=2).result(5)
            self.assertEqual(step, {'copied': 1, 'remaining': 0})
            self.assertEqual(group.read_mirror('east', 4).result(5), b'E4N_')
        self.assertLessEqual(state_file_bytes(self.base / 'state'), 64 * 1024)

    def test_rebuild_skips_sectors_dirty_from_parked_barrier(self):
        members = seed_members(self.base, writes={'east': {0: b'E0__'}})
        mirror_path = self.base / 'east.mirror'
        prepared, release = Event(), Event()

        def checkpoint(stage, names):
            if stage == 'after_prepare':
                prepared.set()
                release.wait(10)

        opts = dict(GEOM, mirror=('east', mirror_path),
                    on_checkpoint=checkpoint)
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            while group.rebuild_mirror('east', limit=4).result(5)['remaining']:
                pass
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0__')
            group.write('east', 0, b'E0N_').result(5)
            barrier = group.flush(['east'])
            wait(prepared.is_set, 'barrier never parked')
            # A mirror read queues behind the parked barrier like any other
            # request on the source member.
            queued_read = group.read_mirror('east', 0)
            self.assertFalse(queued_read.done())
            # The sector is already evicted but the barrier has not published
            # yet: a rebuild step must not confirm it from the old value.
            self.assertEqual(group.rebuild_mirror('east', limit=1).result(5),
                             {'copied': 0, 'remaining': 1})
            release.set()
            self.assertEqual(barrier.result(5), {'east': 2})
            with self.assertRaises(MirrorNotReady):
                queued_read.result(5)
            # Once the barrier publishes, the next step confirms the new value.
            self.assertEqual(group.rebuild_mirror('east', limit=1).result(5),
                             {'copied': 1, 'remaining': 0})
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0N_')

    def test_require_mirror_without_staged_mirror_member(self):
        members = seed_members(self.base, writes={
            'east': {0: b'E0__'},
            'west': {0: b'W0__'},
        })
        mirror_path = self.base / 'east.mirror'
        opts = dict(GEOM, mirror=('east', mirror_path))
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            while group.rebuild_mirror('east', limit=4).result(5)['remaining']:
                pass
            # Only west has staged writes: the barrier is admitted, commits
            # west and leaves the mirror untouched and confirmed.
            group.write('west', 0, b'W1__').result(5)
            self.assertEqual(
                group.flush(['east', 'west'], require_mirror=True).result(5),
                {'east': 1, 'west': 2})
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0__')
            self.assertEqual(group.read_committed('west', 0).result(5), b'W1__')
            self.assertFalse((self.base / 'state' / 'mirror.journal').exists())

    def test_ordinary_barrier_eviction_is_durable(self):
        members = seed_members(self.base, writes={
            'east': {0: b'E0__', 1: b'E1__'},
        })
        mirror_path = self.base / 'east.mirror'
        opts = dict(GEOM, mirror=('east', mirror_path))
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            while group.rebuild_mirror('east', limit=4).result(5)['remaining']:
                pass
            group.write('east', 0, b'E0N_').result(5)
            self.assertEqual(group.flush(['east']).result(5), {'east': 2})
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 0).result(5)
            self.assertEqual(group.read_mirror('east', 1).result(5), b'E1__')
        # The eviction survives a clean close and reopen.
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 0).result(5)
            self.assertEqual(group.read_mirror('east', 1).result(5), b'E1__')
            step = group.rebuild_mirror('east', limit=1).result(5)
            self.assertEqual(step, {'copied': 1, 'remaining': 0})
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0N_')

    def test_close_waits_for_inflight_rebuild(self):
        members = seed_members(self.base, writes={'east': {0: b'E0__'}})
        mirror_path = self.base / 'east.mirror'
        captured, release = Event(), Event()

        def mirror_checkpoint(stage, member, sectors):
            captured.set()
            release.wait(10)

        opts = dict(GEOM, mirror=('east', mirror_path),
                    on_mirror_checkpoint=mirror_checkpoint)
        group = DeviceGroup(members, state_dir=self.base / 'state', **opts)
        try:
            parked = group.rebuild_mirror('east', limit=2)
            wait(captured.is_set, 'rebuild never captured its batch')
            closer = Thread(target=group.close)
            closer.start()
            time.sleep(0.1)
            self.assertTrue(closer.is_alive())
            release.set()
            closer.join(10)
            self.assertFalse(closer.is_alive())
            self.assertEqual(parked.result(5), {'copied': 2, 'remaining': 62})
        finally:
            release.set()
            group.close()
        opts = dict(GEOM, mirror=('east', mirror_path))
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            self.assertEqual(group.read_mirror('east', 0).result(5), b'E0__')
            self.assertEqual(group.read_mirror('east', 1).result(5), bytes(4))
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 2).result(5)


class MirrorBarrierFailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_require_mirror_failure_uses_reopen_semantics(self):
        members = seed_members(self.base, names=('east', 'west', 'cold'), writes={
            'east': {0: b'E0__'},
            'west': {0: b'W0__'},
            'cold': {0: b'C0__'},
        })
        mirror_path = self.base / 'east.mirror'
        state = {'armed': False}

        def checkpoint(stage, names):
            if state['armed'] and stage == 'after_decision' \
                    and names == ('east', 'west'):
                raise OSError('simulated checkpoint failure')

        opts = dict(GEOM, mirror=('east', mirror_path),
                    on_checkpoint=checkpoint)
        with DeviceGroup(members, state_dir=self.base / 'state', **opts) as group:
            while group.rebuild_mirror('east', limit=4).result(5)['remaining']:
                pass
            group.write('east', 0, b'E0N_').result(5)
            group.write('west', 0, b'W0N_').result(5)
            state['armed'] = True
            with self.assertRaises(DeviceError):
                group.flush(['east', 'west'], require_mirror=True).result(5)
            # The admitted barrier's failure poisons the selected members.
            with self.assertRaises(DeviceError):
                group.read_committed('east', 0).result(5)
            with self.assertRaises(DeviceError):
                group.read_mirror('east', 0).result(5)
            # Non-selected members keep independent service.
            group.write('cold', 1, b'C1__').result(5)
            self.assertEqual(group.flush(['cold']).result(5), {'cold': 2})
            self.assertEqual(group.read_committed('cold', 0).result(5), b'C0__')
            self.assertEqual(group.read_committed('cold', 1).result(5), b'C1__')
        with DeviceGroup(members, state_dir=self.base / 'state',
                         **dict(GEOM, mirror=('east', mirror_path))) as group:
            east = group.read_committed('east', 0).result(5)
            west = group.read_committed('west', 0).result(5)
            # The mirror never contradicts the recovered committed view.
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 0).result(5)
            step = group.rebuild_mirror('east', limit=4).result(5)
            self.assertEqual(step['remaining'], 0)
            self.assertEqual(group.read_mirror('east', 0).result(5), east)
            epochs = group.flush(['east', 'west', 'cold']).result(5)
            self.assertEqual(epochs, {'east': 2, 'west': 2, 'cold': 2})
            self.assertEqual(group.read_committed('west', 0).result(5), west)
            self.assertEqual(group.read_committed('cold', 1).result(5), b'C1__')


class MirrorProcessExitTests(unittest.TestCase):
    def _run_child(self, base, stage):
        result = subprocess.run(
            [sys.executable, '-I', str(CHILD_MIRROR), stage, str(base),
             str(GEOM['sectors']), str(GEOM['sector_size'])],
            timeout=60, check=False)
        self.assertEqual(result.returncode, 17)

    def test_require_mirror_barrier_process_exit(self):
        for stage, decided in (('after_prepare', False),
                               ('after_decision', True)):
            with self.subTest(stage=stage):
                with TemporaryDirectory() as folder:
                    base = Path(folder)
                    self._run_child(base, stage)
                    state = base / 'state'
                    members = {n: base / (n + '.img')
                               for n in ('east', 'west', 'cold')}
                    mirror_path = base / 'east.mirror'
                    self.assertEqual(mirror_path.stat().st_size, 64 * 4)
                    self.assertLessEqual(state_file_bytes(state),
                                         4 * 1024 * 1024)
                    opts = dict(GEOM, mirror=('east', mirror_path))
                    east0 = b'E0N_' if decided else b'E0__'
                    east1 = b'E1N_' if decided else b'E1__'
                    west0 = b'W0N_' if decided else b'W0__'
                    epoch = 2 if decided else 1
                    # Reopen twice; the recovered view must be identical.
                    for _ in range(2):
                        with DeviceGroup(members, state_dir=state,
                                         **opts) as group:
                            values = group.read_many(
                                [('east', 0), ('east', 1),
                                 ('west', 0), ('cold', 0)]).result(5)
                            self.assertEqual(values,
                                             (east0, east1, west0, b'C0__'))
                            self.assertEqual(
                                group.read_mirror('east', 0).result(5), east0)
                            self.assertEqual(
                                group.read_mirror('east', 1).result(5), east1)
                            epochs = group.flush(['east', 'west', 'cold']
                                                 ).result(5)
                            self.assertEqual(epochs, {'east': epoch,
                                                      'west': epoch,
                                                      'cold': 1})
                            # An empty dual-copy barrier is admitted and
                            # advances nothing.
                            self.assertEqual(
                                group.flush(['east', 'west'],
                                            require_mirror=True).result(5),
                                {'east': epoch, 'west': epoch})
                        raw = mirror_path.read_bytes()
                        self.assertEqual(raw[0:4], east0)
                        self.assertEqual(raw[4:8], east1)
                    self.assertLessEqual(state_file_bytes(state), 64 * 1024)
                    # The original Device entry still opens the members.
                    with Device(members['east'], **GEOM) as dev:
                        self.assertEqual(dev.read_committed(0).result(5), east0)
                        self.assertEqual(dev.flush().result(5), epoch)
                    with Device(members['west'], **GEOM) as dev:
                        self.assertEqual(dev.read_committed(0).result(5), west0)
                        self.assertEqual(dev.flush().result(5), epoch)
                    with Device(members['cold'], **GEOM) as dev:
                        self.assertEqual(dev.read_committed(0).result(5), b'C0__')
                        self.assertEqual(dev.flush().result(5), 1)


if __name__ == '__main__':
    unittest.main()
