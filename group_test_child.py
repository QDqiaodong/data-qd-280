"""Helper used by the process-exit tests: run one fatal group barrier.

Invoked as ``python group_test_child.py STAGE BASE SECTORS SECTOR_SIZE``.
Stages an east/west barrier and exits the process with status 17 at the
requested checkpoint.  A disjoint cold barrier is confirmed first.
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
NAMES = ('east', 'west', 'north', 'cold')


def checkpoint(stage, names):
    if names == ('east', 'west') and stage == STAGE:
        os._exit(17)


def main():
    members = {n: BASE / (n + '.img') for n in NAMES}
    with DeviceGroup(members, state_dir=BASE / 'state',
                     sectors=SECTORS, sector_size=SECTOR_SIZE,
                     on_checkpoint=checkpoint) as group:
        group.write('east', 0, b'ENEW'.ljust(SECTOR_SIZE, b'_')).result(10)
        group.write('west', 0, b'WNEW'.ljust(SECTOR_SIZE, b'_')).result(10)
        group.write('cold', 0, b'CNEW'.ljust(SECTOR_SIZE, b'_')).result(10)
        group.flush(['cold']).result(10)
        group.flush(['east', 'west']).result(10)
    sys.exit(0)


if __name__ == '__main__':
    main()
