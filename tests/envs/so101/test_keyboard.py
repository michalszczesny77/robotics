import os
import pty
import termios

import pytest

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.keyboard import EXIT_KEY, HOLD_KEY, JOG_KEYS, KeySource


def test_jog_keys_cover_every_joint_both_directions():
    pairs = set(JOG_KEYS.values())
    assert pairs == {(joint, d) for joint in JOINTS for d in (1, -1)}
    assert len(JOG_KEYS) == 12
    assert HOLD_KEY not in JOG_KEYS and EXIT_KEY not in JOG_KEYS


@pytest.mark.parametrize(
    "key, expected",
    [("q", ("shoulder_pan", 1)), ("a", ("shoulder_pan", -1)), ("y", ("gripper", 1))],
)
def test_jog_key_examples(key, expected):
    assert JOG_KEYS[key] == expected


@pytest.fixture
def pty_pair():
    master, slave = pty.openpty()
    yield master, slave
    os.close(master)
    os.close(slave)


def test_key_source_reads_available_chars_without_blocking(pty_pair):
    master, slave = pty_pair
    with KeySource(slave) as keys:
        assert keys.read_keys() == []
        os.write(master, b"qa x")
        assert keys.read_keys() == ["q", "a", " ", "x"]
        assert keys.read_keys() == []


def test_key_source_cbreak_and_restore(pty_pair):
    _, slave = pty_pair
    before = termios.tcgetattr(slave)
    with KeySource(slave):
        lflag = termios.tcgetattr(slave)[3]
        assert not lflag & termios.ICANON
        assert not lflag & termios.ECHO
    assert termios.tcgetattr(slave) == before


def test_key_source_restores_on_exception(pty_pair):
    _, slave = pty_pair
    before = termios.tcgetattr(slave)
    with pytest.raises(RuntimeError), KeySource(slave):
        raise RuntimeError("boom")
    assert termios.tcgetattr(slave) == before
