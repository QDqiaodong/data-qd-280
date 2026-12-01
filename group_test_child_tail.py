"""Helper used by the tail-quota process-exit acceptance tests.

Invoked as ``python group_test_child_tail.py STAGE BASE SECTORS SECTOR_SIZE``.

The parent seeds ``east.img`` with a valid legacy ``BLK1`` prefix first.  This
child opens the group with the same tail quota, builds the same write pressure
as the in-process acceptance scenario (five barriers rewriting east sectors
0 and 1), confirms an independent cold barrier, and then starts an explicit
east reclaim.  The reclaim checkpoint exits the process with status 17 at the
requested stage:

* ``before_commit`` -- the complete candidate is staged but the reclaim
  decision journal is not written yet; the original tail must survive.
* ``after_commit``  -- the decision journal is durable but the main image has
  not been shortened yet; reopen must complete the decided shortening.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import DeviceGroup  # noqa: E402

STAGE = sys.argv[1]
BASE = Path(sys.argv[2])
SECTORS = int(sys.argv[3])
SECTOR_SIZE = int(sys.argv[4])
QUOTA_LIMIT = 45056
NAMES = ('east', 'west', 'cold')


def reclaim_checkpoint(stage, member):
    if member == 'east' and stage == STAGE:
        os._exit(17)


def body(prefix, i=0):
    return f'{prefix}{i}'.encode().ljust(SECTOR_SIZE, b'_')[:SECTOR_SIZE]


def main():
    members = {n: BASE / (n + '.img') for n in NAMES}
    with DeviceGroup(members, state_dir=BASE / 'state',
                     sectors=SECTORS, sector_size=SECTOR_SIZE,
                     tail_quota=('east', QUOTA_LIMIT),
                     on_reclaim_checkpoint=reclaim_checkpoint) as group:
        for i in range(5):
            group.write('east', 0, body(f'E{i}0', i)).result(10)
            group.write('east', 1, body(f'E{i}1', i)).result(10)
            group.flush(['east']).result(10)
        # A disjoint member's barrier must succeed before the exit.
        group.write('cold', 0, body('CCOLD')).result(10)
        group.flush(['cold']).result(10)
        # The reclaim future never returns in this process: the checkpoint
        # callback terminates it at STAGE.
        group.reclaim_member('east').result(10)
    sys.exit(0)


if __name__ == '__main__':
    main()
