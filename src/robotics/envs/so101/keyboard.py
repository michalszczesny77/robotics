import os
import select
import sys
import termios
import tty

JOG_KEYS = {
    "q": ("shoulder_pan", 1),
    "a": ("shoulder_pan", -1),
    "w": ("shoulder_lift", 1),
    "s": ("shoulder_lift", -1),
    "e": ("elbow_flex", 1),
    "d": ("elbow_flex", -1),
    "r": ("wrist_flex", 1),
    "f": ("wrist_flex", -1),
    "t": ("wrist_roll", 1),
    "g": ("wrist_roll", -1),
    "y": ("gripper", 1),
    "h": ("gripper", -1),
}
HOLD_KEY = " "
EXIT_KEY = "x"

HELP_TEXT = (
    "Jog keys: q/a shoulder_pan, w/s shoulder_lift, e/d elbow_flex, r/f wrist_flex, "
    "t/g wrist_roll, y/h gripper (+/-). Space = hold here, x = exit, Ctrl+C = stop."
)


class KeySource:
    def __init__(self, fd: int | None = None):
        self.fd = sys.stdin.fileno() if fd is None else fd
        self._saved = None

    def __enter__(self):
        self._saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc_info):
        if self._saved is not None:
            termios.tcsetattr(self.fd, termios.TCSAFLUSH, self._saved)
            self._saved = None
        return False

    def read_keys(self) -> list[str]:
        keys = []
        while select.select([self.fd], [], [], 0)[0]:
            data = os.read(self.fd, 64)
            if not data:
                break
            keys.extend(data.decode(errors="ignore"))
        return keys
