"""The GPU's numbers from one long-running nvidia-smi, read line by line.

Under WSL2 every nvidia-smi that starts and exits leaves its allocations in the Windows driver's non-paged pool (tag NVRM)
until the machine restarts: measured 2026-11-07 on driver 591.59, 15–23 allocations and 5.9–8.4 KB per launch, none given
back, while one `nvidia-smi -lms` grows nothing as it runs. A run sampling every 0.5 s and an open web page together left
about 70 MB an hour (7 GB in a week of generating, with the games stuttering). So a sample never starts a process.
"""
import os
import subprocess
import threading


def visible_gpu():
    """The card this process's CUDA uses when CUDA_VISIBLE_DEVICES names it by UUID (the web page's jobs), else the first:
    nvidia-smi reports every card whatever that variable says, and its numbering can differ from CUDA's."""
    first = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    return first if first.startswith('GPU-') else '0'


class Stream:
    """One nvidia-smi sampling `fields` of one GPU every `ms`; latest() is its newest line. If this process dies the pipe
    closes and nvidia-smi ends with it."""

    def __init__(self, fields, ms, gpu):
        self.gpu = gpu
        self._line = None
        self._first = threading.Event()
        try:
            self._p = subprocess.Popen(['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits', '-lms', str(ms), '-i', gpu],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except OSError:
            self._p = None
            self._first.set()
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self._p.stdout:
            self._line = line.strip()
            self._first.set()
        self._first.set()

    def alive(self):
        return self._p is not None and self._p.poll() is None

    def latest(self, wait=5):
        """The newest line; at the start waits up to `wait` s for the first. None when nvidia-smi says nothing."""
        self._first.wait(wait)
        return self._line

    def stop(self):
        if self._p is None:
            return
        self._p.terminate()
        try:
            self._p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._p.kill()
            self._p.wait()
