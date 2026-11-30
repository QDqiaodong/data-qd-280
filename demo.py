import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from device import Device


OPTIONS = dict(sectors=4, sector_size=4)


def interrupt(_epoch):
    os._exit(17)


def start_interrupted(path):
    return subprocess.run([sys.executable, __file__, 'interrupt', str(path)], timeout=5, check=False).returncode


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'interrupt':
        with Device(sys.argv[2], **OPTIONS, on_fragment=interrupt) as device:
            device.write(0, b'LOST').result(3)
            device.write(1, b'NEW!').result(3)
            device.flush().result(3)
        sys.exit(1)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'disk.img'
        with Device(path, **OPTIONS) as device:
            device.write(0, b'KEEP').result(3)
            print('Barrier confirmed:', device.flush().result(3))
        print('Interrupted process:', start_interrupted(path))
        with Device(path, **OPTIONS) as recovered:
            print('Committed:', recovered.read_committed(0).result(3), recovered.read_committed(1).result(3).hex())
