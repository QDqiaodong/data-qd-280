"""Helper for the mirror process-exit tests: run one dual-copy barrier.

Invoked as ``python group_test_child_mirror.py STAGE BASE SECTORS SECTOR_SIZE``.
Seeds east/west committed values, fully rebuilds the east mirror in small
steps, stages new east/west values, confirms a disjoint cold barrier, then
starts a require_mirror east/west barrier and exits the process with status
17 at the requested checkpoint.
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
NAMES = ('east', 'west', 'cold')

armed = {'ready': False}


def checkpoint(stage, names):
    if armed['ready'] and names == ('east', 'west') and stage == STAGE:
        os._exit(17)


def body(text):
    return text.encode().ljust(SECTOR_SIZE, b'_')[:SECTOR_SIZE]


def main():
    members = {n: BASE / (n + '.img') for n in NAMES}
    with DeviceGroup(members, state_dir=BASE / 'state',
                     sectors=SECTORS, sector_size=SECTOR_SIZE,
                     mirror=('east', BASE / 'east.mirror'),
                     on_checkpoint=checkpoint) as group:
        group.write('east', 0, body('E0')).result(10)
        group.write('east', 1, body('E1')).result(10)
        group.write('west', 0, body('W0')).result(10)
        group.flush(['east', 'west']).result(10)
        while True:
            step = group.rebuild_mirror('east', limit=2).result(10)
            if step['remaining'] == 0:
                break
        group.write('east', 0, body('E0N')).result(10)
        group.write('east', 1, body('E1N')).result(10)
        group.write('west', 0, body('W0N')).result(10)
        group.write('cold', 0, body('C0')).result(10)
        group.flush(['cold']).result(10)
        armed['ready'] = True
        group.flush(['east', 'west'], require_mirror=True).result(10)
    sys.exit(0)


if __name__ == '__main__':
    main()
