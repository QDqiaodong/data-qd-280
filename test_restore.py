"""Acceptance and regression tests for the online cross-member patch restore
(``DeviceGroup.begin_restore`` / restore handle ``push`` / ``commit``).

The scenarios mirror the task acceptance:

* an east/west patch larger than the 32-sector staging limit, with a paused
  producer while the foreground commits one non-patch sector and stages
  another, followed by cross-member atomic publication, all-zero overrides,
  single epoch steps, backup slice retention and ordinary-staging flush;
* the A->B->A conflict and the staging-only conflict, with bytes/epochs
  unchanged across the refusal;
* digest and count failures reported as ``RestoreInvalid`` without touching
  any committed byte;
* the 4 MiB memory peak and auxiliary-file length bounds;
* real child-process exits at both restore checkpoints, with a disjoint cold
  barrier confirmed while the restore callback is parked, then reopen and
  repeated-reopen reconciliation;
* before-decision ``OSError`` keeping the group serviceable and a fresh
  handle re-receiving, and the tail-quota retry plus mirror non-involvement.
"""
import gc
import hashlib
import os
import subprocess
import sys
import time
import tracemalloc
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from device import (Device, DeviceBusy, DeviceError, DeviceGroup,
                    RestoreConflict, RestoreInvalid, TailQuotaExceeded,
                    MirrorNotReady)

HERE = Path(__file__).resolve().parent
CHILD_RESTORE = HERE / 'group_test_child_restore.py'
GEOM = dict(sectors=64, sector_size=4)
NAMES = ('east', 'west', 'cold')


def wait(predicate, message, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(message)


def body(text, size=4):
    return text.encode().ljust(size, b'_')[:size]


def patch_digest(records):
    hasher = hashlib.sha256()
    for member, sector, payload in records:
        name = member.encode('ascii')
        hasher.update(bytes([len(name)]))
        hasher.update(name)
        hasher.update(sector.to_bytes(4, 'big'))
        hasher.update(payload)
    return hasher.digest()


def make_members(base, names=NAMES):
    return {name: base / (name + '.img') for name in names}


def state_bytes(state_dir):
    total = 0
    for root, _dirs, files in os.walk(state_dir):
        for name in files:
            total += (Path(root) / name).stat().st_size
    return total


def aux_files(base):
    return sorted(p for p in base.rglob('restore-*') if p.is_file())


class RestoreConstructionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def _open(self, **overrides):
        opts = dict(GEOM)
        opts.update(overrides)
        return DeviceGroup(make_members(self.base, ('east', 'west')),
                           state_dir=self.base / 'state', **opts)

    def test_begin_restore_argument_validation(self):
        with self._open() as group:
            good_digest = b'0' * 32
            for bad_counts in ({}, {'east': 0}, {'east': -1},
                               {'east': 65}, {'east': 1.0},
                               {'east': True}, {'unknown': 1}):
                with self.assertRaises(ValueError):
                    group.begin_restore(bad_counts, good_digest)
            with self.assertRaises(ValueError):
                group.begin_restore({'east': 1}, b'0' * 31)
            with self.assertRaises(ValueError):
                group.begin_restore({'east': 1}, '0' * 32)
            with self.assertRaises(ValueError):
                group.begin_restore({'east': 1}, b'0' * 32 + b'x')

    def test_push_argument_validation(self):
        with self._open() as group:
            handle = group.begin_restore(
                {'east': 2}, patch_digest([('east', 0, body('a')),
                                           ('east', 1, body('b'))])).result(5)
            with self.assertRaises(ValueError):
                handle.push([])
            with self.assertRaises(ValueError):
                handle.push([('east', 0, body('a'))] * 33)

    def test_single_unfinished_restore_slot(self):
        with self._open() as group:
            holder = group.begin_restore(
                {'east': 1}, patch_digest([('east', 0, body('h'))])).result(5)
            busy = group.begin_restore(
                {'west': 1}, patch_digest([('west', 0, body('w'))]))
            with self.assertRaises(DeviceBusy):
                busy.result(5)
            holder.close()
            again = group.begin_restore(
                {'west': 1}, patch_digest([('west', 0, body('w'))])).result(5)
            again.close()

    def test_closed_handle_rejects_further_operations(self):
        with self._open() as group:
            handle = group.begin_restore(
                {'east': 1}, patch_digest([('east', 0, body('a'))])).result(5)
            handle.close()
            handle.close()  # idempotent
            with self.assertRaises(DeviceError):
                handle.push([('east', 0, body('a'))])
            with self.assertRaises(DeviceError):
                handle.commit().result(5)


class RestoreReceptionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_push_time_validation_terminates_the_reception(self):
        members = make_members(self.base, ('east', 'west'))
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as g:
            valid = [('east', 0, body('a')), ('east', 1, body('b'))]
            bad_batches = [
                [('nope', 0, body('x'))],
                [('east', 64, body('x'))],
                [('east', 0, b'AB')],
                [('east', 1, body('x')), ('east', 1, body('y'))],
                [('east', 2, body('x')), ('east', 1, body('y'))],
            ]
            for bad in bad_batches:
                handle = g.begin_restore(
                    {'east': 1}, patch_digest(valid[:1])).result(5)
                with self.assertRaises((RestoreInvalid, ValueError)):
                    handle.push(bad)
                with self.assertRaises(DeviceError):
                    handle.commit().result(5)
            # Exceeding the declared per-member count terminates reception.
            handle = g.begin_restore(
                {'east': 1}, patch_digest(valid[:1])).result(5)
            handle.push(valid[:1])
            with self.assertRaises(RestoreInvalid):
                handle.push([('east', 1, body('extra'))])
            with self.assertRaises(DeviceError):
                handle.commit().result(5)
            # No committed byte or epoch changed and the slot is reusable.
            self.assertEqual(g.read_committed('east', 0).result(5), bytes(4))
            self.assertEqual(g.flush(['east']).result(5), {'east': 0})
            fresh = g.begin_restore(
                {'east': 1}, patch_digest(valid[:1])).result(5)
            fresh.push(valid[:1])
            self.assertEqual(fresh.commit().result(5), {'east': 1})

    def test_digest_and_count_failures_are_commit_time_restore_invalid(self):
        members = make_members(self.base, ('east', 'west'))
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as g:
            good = [('east', 0, body('a')), ('east', 1, body('b'))]
            # Wrong digest, otherwise well-formed.
            handle = g.begin_restore({'east': 2},
                                     patch_digest(good)[:-1] + b'X').result(5)
            handle.push(good)
            with self.assertRaises(RestoreInvalid):
                handle.commit().result(5)
            self.assertEqual(g.read_committed('east', 0).result(5), bytes(4))
            self.assertEqual(g.flush(['east']).result(5), {'east': 0})

            # Missing one declared record.
            handle2 = g.begin_restore({'east': 2}, patch_digest(good)).result(5)
            handle2.push(good[:1])
            with self.assertRaises(RestoreInvalid):
                handle2.commit().result(5)
            self.assertEqual(g.flush(['east']).result(5), {'east': 0})
            self.assertEqual(aux_files(self.base), [])

    def test_explicit_all_zero_record_is_a_valid_override(self):
        members = make_members(self.base, ('east',))
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as g:
            g.write('east', 0, body('OLD')).result(5)
            self.assertEqual(g.flush(['east']).result(5), {'east': 1})
            records = [('east', 0, bytes(4))]
            handle = g.begin_restore({'east': 1},
                                     patch_digest(records)).result(5)
            handle.push(records)
            self.assertEqual(handle.commit().result(5), {'east': 2})
            self.assertEqual(g.read_committed('east', 0).result(5), bytes(4))


class RestoreAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_large_patch_with_foreground_interleaving_and_backup(self):
        members = make_members(self.base, ('east', 'west'))
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as g:
            records = [('east', s, body(f'E{s:02d}')) for s in range(20)]
            records += [('west', s, body(f'W{s:02d}')) for s in range(20)]
            records[5] = ('east', 5, bytes(4))   # explicit all-zero override
            counts = {'east': 20, 'west': 20}
            handle = g.begin_restore(counts, patch_digest(records)).result(5)

            # A two-disk backup established before the restore keeps its slice.
            backup = g.begin_backup(['east', 'west'],
                                    reserve_sectors=32).result(5)
            self.assertEqual(backup.epochs, {'east': 0, 'west': 0})

            # Pause the producer after the first batch.
            handle.push(records[:8])
            # Foreground: commit one non-patch sector, stage another.
            g.write('east', 30, body('FG30')).result(5)
            self.assertEqual(g.flush(['east']).result(5), {'east': 1})
            g.write('east', 31, body('STG31')).result(5)

            # Finish delivery in batches and publish the whole patch at once.
            for i in range(8, len(records), 32):
                handle.push(records[i:i + 32])
            epochs = handle.commit().result(5)
            self.assertEqual(epochs, {'east': 2, 'west': 1})

            # First/last targets, the zero override and foreground committed
            # value are all visible through one cross-member read_many.
            values = g.read_many([
                ('east', 0), ('east', 19), ('east', 5), ('east', 30),
                ('west', 0), ('west', 19),
            ]).result(5)
            self.assertEqual(values, (
                body('E00'), body('E19'), bytes(4), body('FG30'),
                body('W00'), body('W19')))

            # Ordinary staging on a non-patch address survives and flushes.
            self.assertEqual(g.flush(['east']).result(5), {'east': 3})
            self.assertEqual(g.read_committed('east', 31).result(5),
                             body('STG31'))

            # The pre-restore backup still delivers the old (all-zero) slice.
            seen = {}
            while True:
                batch = backup.read_next(32)
                if not batch:
                    break
                for member, sector, payload in batch:
                    seen[(member, sector)] = payload
            self.assertEqual(len(seen), 2 * GEOM['sectors'])
            self.assertEqual(seen[('east', 0)], bytes(4))
            self.assertEqual(seen[('west', 0)], bytes(4))
            backup.close()
        self.assertEqual(aux_files(self.base), [])

    def test_published_write_after_origin_conflicts_even_when_restored(self):
        members = make_members(self.base, ('east', 'west'))
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as g:
            records = [('east', 0, body('PATCH')), ('west', 0, body('WPATCH'))]
            handle = g.begin_restore(
                {'east': 1, 'west': 1}, patch_digest(records)).result(5)
            # A -> B -> A on a target address after the starting point.
            for value in (body('A'), body('B'), body('A')):
                g.write('east', 0, value).result(5)
                g.flush(['east']).result(5)
            handle.push(records)
            with self.assertRaises(RestoreConflict):
                handle.commit().result(5)
            # Bytes and epochs on both members are untouched by the refusal.
            self.assertEqual(g.read_committed('east', 0).result(5), body('A'))
            self.assertEqual(g.read_committed('west', 0).result(5), bytes(4))
            self.assertEqual(g.flush(['east', 'west']).result(5),
                             {'east': 3, 'west': 0})
            self.assertEqual(aux_files(self.base), [])

    def test_staging_only_target_address_conflicts(self):
        members = make_members(self.base, ('east',))
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as g:
            records = [('east', 2, body('R2'))]
            handle = g.begin_restore({'east': 1},
                                     patch_digest(records)).result(5)
            handle.push(records)
            g.write('east', 2, body('STAGE')).result(5)
            with self.assertRaises(RestoreConflict):
                handle.commit().result(5)
            # The ordinary staging is preserved and still committable.
            self.assertEqual(g.flush(['east']).result(5), {'east': 1})
            self.assertEqual(g.read_committed('east', 2).result(5),
                             body('STAGE'))

    def test_other_address_barrier_advances_epoch_without_conflict(self):
        members = make_members(self.base, ('east', 'west'))
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as g:
            records = [('east', 0, body('R0')), ('west', 0, body('R1'))]
            handle = g.begin_restore(
                {'east': 1, 'west': 1}, patch_digest(records)).result(5)
            g.write('east', 9, body('OTHER')).result(5)
            self.assertEqual(g.flush(['east']).result(5), {'east': 1})
            handle.push(records)
            self.assertEqual(handle.commit().result(5),
                             {'east': 2, 'west': 1})
            self.assertEqual(g.read_committed('east', 9).result(5),
                             body('OTHER'))
            self.assertEqual(g.read_committed('east', 0).result(5), body('R0'))

    def test_modified_payload_reports_digest_invalid_without_touching_bytes(self):
        members = make_members(self.base, ('east', 'west'))
        with DeviceGroup(members, state_dir=self.base / 'state', **GEOM) as g:
            g.write('east', 0, body('KEEP')).result(5)
            g.flush(['east']).result(5)
            records = [('east', 0, body('GOOD')), ('west', 0, body('W'))]
            # Digest computed over the intended patch; push a changed body.
            handle = g.begin_restore(
                {'east': 1, 'west': 1}, patch_digest(records)).result(5)
            tampered = [('east', 0, body('EVIL')), ('west', 0, body('W'))]
            handle.push(tampered)
            with self.assertRaises(RestoreInvalid):
                handle.commit().result(5)
            self.assertEqual(g.read_committed('east', 0).result(5), body('KEEP'))
            self.assertEqual(g.flush(['east', 'west']).result(5),
                             {'east': 1, 'west': 0})

    def test_memory_and_auxiliary_bounds_for_four_mib_patch(self):
        sector_size = 4096
        count = 1024  # exactly 4 MiB of payload
        members = {'east': self.base / 'east.img'}
        parked, release = Event(), Event()

        def checkpoint(stage, names):
            if stage == 'after_prepare':
                parked.set()
                release.wait(30)

        group = DeviceGroup(members, state_dir=self.base / 'state',
                            sectors=2048, sector_size=sector_size,
                            on_restore_checkpoint=checkpoint)
        self.addCleanup(group.close)

        def record(i):
            return ('east', i,
                    f'sec{i:04d}'.encode().ljust(sector_size, b'_')
                    [:sector_size])

        # The digest is computed up front without retaining any payload; the
        # measurement below starts before the first pushed batch and only the
        # producer's current 32-record batch is ever resident.
        digest = patch_digest(record(i) for i in range(count))
        handle = group.begin_restore({'east': count}, digest).result(30)

        gc.collect()
        tracemalloc.start(25)
        try:
            current, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            for i in range(0, count, 32):
                handle.push([record(j) for j in range(i, min(i + 32, count))])
            commit = handle.commit()
            wait(parked.is_set, 'restore never reached after_prepare')
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak - current, 1024 * 1024)

        spool = next(self.base.glob('restore-*.spool'))
        expected = count * (1 + len('east') + 4 + sector_size)
        self.assertEqual(spool.stat().st_size, expected)
        self.assertLessEqual(spool.stat().st_size,
                             expected + 128 * 1024)
        release.set()
        self.assertEqual(commit.result(30), {'east': 1})
        group.close()
        self.assertEqual(aux_files(self.base), [])


class RestoreProcessExitTests(unittest.TestCase):
    def _run_child(self, stage):
        result = subprocess.run(
            [sys.executable, '-I', str(CHILD_RESTORE), stage, str(self.base),
             str(GEOM['sectors']), str(GEOM['sector_size'])],
            timeout=60, check=False, capture_output=True, text=True)
        self.assertEqual(result.returncode, 17, result.stderr)

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def _open(self):
        return DeviceGroup(make_members(self.base),
                           state_dir=self.base / 'state', **GEOM)

    def test_exit_at_both_checkpoints_reconciles_on_reopen(self):
        for stage, decided in (('after_prepare', False),
                               ('after_decision', True)):
            with self.subTest(stage=stage):
                with TemporaryDirectory() as folder:
                    base = Path(folder)
                    self.base = base
                    self._run_child(stage)
                    members = make_members(base)
                    if decided:
                        expected = (body('ENEW'), body('EONE'),
                                    body('WNEW'), bytes(4), body('CCOL'))
                        epochs = {'east': 2, 'west': 2, 'cold': 1}
                    else:
                        expected = (body('EOLD'), bytes(4),
                                    body('WOLD'), bytes(4), body('CCOL'))
                        epochs = {'east': 1, 'west': 1, 'cold': 1}
                    with self._open() as group:
                        values = group.read_many([
                            ('east', 0), ('east', 1), ('west', 0),
                            ('west', 2), ('cold', 0)]).result(10)
                        self.assertEqual(values, expected)
                        self.assertEqual(
                            group.flush(list(NAMES)).result(10), epochs)
                    # Reopening again never republishes the restore.
                    with self._open() as group:
                        self.assertEqual(
                            group.flush(list(NAMES)).result(10), epochs)
                    # A clean shutdown leaves plain BLK1 images for Device.
                    for name in NAMES:
                        with Device(members[name], **GEOM) as dev:
                            self.assertEqual(dev.flush().result(10),
                                             epochs[name])
                    self.assertEqual(aux_files(base), [])
                    self.assertFalse(
                        (base / 'state' / 'restore.journal').exists())
                    self.assertLessEqual(state_bytes(base / 'state'),
                                         64 * 1024)


class RestoreCheckpointFailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_before_decision_oserror_keeps_group_serviceable(self):
        def checkpoint(stage, names):
            if stage == 'after_prepare' and names == ('east', 'west'):
                raise OSError('simulated before-decision failure')

        with DeviceGroup(make_members(self.base),
                         state_dir=self.base / 'state',
                         on_restore_checkpoint=checkpoint, **GEOM) as group:
            group.write('east', 0, body('OLD')).result(5)
            group.flush(['east', 'west']).result(5)
            records = [('east', 1, body('E1')), ('west', 1, body('W1'))]
            handle = group.begin_restore(
                {'east': 1, 'west': 1}, patch_digest(records)).result(5)
            handle.push(records)
            with self.assertRaises(DeviceError):
                handle.commit().result(5)
            # Old committed bytes and epochs survive; members stay serviceable.
            self.assertEqual(group.read_committed('east', 0).result(5),
                             body('OLD'))
            self.assertEqual(group.flush(['east', 'west']).result(5),
                             {'east': 1, 'west': 0})
            # Ordinary staging still commits in the same open group.
            group.write('east', 2, body('STG')).result(5)
            self.assertEqual(group.flush(['east']).result(5), {'east': 2})
            # A fresh handle can receive a new patch.
            fresh = group.begin_restore(
                {'cold': 1}, patch_digest([('cold', 0, body('CC'))])).result(5)
            fresh.push([('cold', 0, body('CC'))])
            self.assertEqual(fresh.commit().result(5), {'cold': 1})
        self.assertEqual(aux_files(self.base), [])

    def test_after_decision_oserror_poisons_until_reopen_finishes(self):
        def checkpoint(stage, names):
            if stage == 'after_decision' and names == ('east', 'west'):
                raise OSError('simulated after-decision failure')

        with DeviceGroup(make_members(self.base),
                         state_dir=self.base / 'state',
                         on_restore_checkpoint=checkpoint, **GEOM) as group:
            records = [('east', 1, body('NE1')), ('west', 1, body('NW1'))]
            handle = group.begin_restore(
                {'east': 1, 'west': 1}, patch_digest(records)).result(5)
            handle.push(records)
            with self.assertRaises(DeviceError):
                handle.commit().result(5)
            with self.assertRaises(DeviceError):
                group.read_committed('east', 1).result(5)
            # The disjoint member keeps serving.
            group.write('cold', 0, body('COLD')).result(5)
            self.assertEqual(group.flush(['cold']).result(5), {'cold': 1})

        with DeviceGroup(make_members(self.base),
                         state_dir=self.base / 'state', **GEOM) as reopened:
            self.assertEqual(
                reopened.read_many([('east', 1), ('west', 1),
                                    ('cold', 0)]).result(10),
                (body('NE1'), body('NW1'), body('COLD')))
            self.assertEqual(
                reopened.flush(list(NAMES)).result(10),
                {'east': 1, 'west': 1, 'cold': 1})
        self.assertEqual(aux_files(self.base), [])


class RestoreQuotaAndMirrorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_tail_quota_refusal_is_retryable_with_the_same_handle(self):
        sector_size = 4096
        limit = 27000
        members = {'east': self.base / 'east.img'}
        with DeviceGroup(members, state_dir=self.base / 'state',
                         sectors=16, sector_size=sector_size,
                         tail_quota=('east', limit)) as group:
            for i in range(3):
                group.write('east', 0, body(f'E{i}0', sector_size)).result(5)
                group.write('east', 1, body(f'E{i}1', sector_size)).result(5)
                group.flush(['east']).result(5)
            meter_before = group._quota['meter']
            records = [('east', 2, body('R2', sector_size)),
                       ('east', 3, body('R3', sector_size))]
            need = 88 + 2 * (4 + sector_size)
            self.assertGreater(meter_before + need, limit)
            handle = group.begin_restore(
                {'east': 2}, patch_digest(records)).result(5)
            handle.push(records)
            with self.assertRaises(TailQuotaExceeded):
                handle.commit().result(5)
            # Refusal moved the meter and no epoch; the handle stays active.
            self.assertEqual(group._quota['meter'], meter_before)
            self.assertEqual(handle._state, 'active')

            # Reclaim compacts the retained history; the SAME handle retries
            # without re-sending any batch.
            reclaim = group.reclaim_member('east').result(10)
            self.assertLess(reclaim['after'], reclaim['before'])
            self.assertLessEqual(group._quota['meter'] + need, limit)
            self.assertEqual(handle.commit().result(5), {'east': 4})
            self.assertEqual(group.read_committed('east', 2).result(5),
                             body('R2', sector_size))
            self.assertEqual(group.read_committed('east', 3).result(5),
                             body('R3', sector_size))
            # The older committed value is preserved through the compaction.
            self.assertEqual(group.read_committed('east', 0).result(5),
                             body('E20', sector_size))
        self.assertEqual(aux_files(self.base), [])

    def test_mirrored_restore_keeps_uninvolved_addresses_readable(self):
        sector_size = 4
        members = {'east': self.base / 'east.img',
                   'west': self.base / 'west.img'}
        mirror_path = self.base / 'east.mirror'
        with DeviceGroup(members, state_dir=self.base / 'state',
                         sectors=64, sector_size=sector_size,
                         mirror=('east', mirror_path)) as group:
            for sector in (0, 1, 2):
                group.write('east', sector, body(f'E{sector}')).result(5)
            group.write('west', 0, body('W0')).result(5)
            group.flush(['east', 'west']).result(5)
            while group.rebuild_mirror('east', limit=4).result(10)['remaining']:
                pass
            records = [('east', 0, body('R0')), ('east', 1, body('R1')),
                       ('west', 0, body('RW0'))]
            handle = group.begin_restore(
                {'east': 2, 'west': 1}, patch_digest(records)).result(5)
            handle.push(records)
            self.assertEqual(handle.commit().result(5),
                             {'east': 2, 'west': 2})
            with self.assertRaises(MirrorNotReady):
                group.read_mirror('east', 0).result(5)
            # The uninvolved address stays confirmed and mirror-readable.
            self.assertEqual(group.read_mirror('east', 2).result(5), body('E2'))
            while group.rebuild_mirror('east', limit=4).result(10)['remaining']:
                pass
            self.assertEqual(group.read_mirror('east', 0).result(5), body('R0'))
            self.assertEqual(group.read_mirror('east', 2).result(5), body('E2'))


if __name__ == '__main__':
    unittest.main()
