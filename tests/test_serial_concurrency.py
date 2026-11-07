"""Concurrency proof for the single serial lock (TCK-1010).

OpenCat has no command ids: the firmware echoes the token it accepted, so two
overlapping writers can consume each other's ACK and report success for the wrong
command. `SerialBackend._write` holds one asyncio lock for the whole
write-and-await-echo transaction; this test drives a joint move and a skill at the
same time against a fake port and asserts the port never sees a second command's
bytes inside the first command's transaction.
"""

from __future__ import annotations

import asyncio
import threading
import time

from app.backends.serial_backend import SerialBackend


class _FakePort:
    """Records every write and echo in order; the echo is the token of the bytes written."""

    is_open = True

    def __init__(self, echo_delay: float = 0.05):
        self.echo_delay = echo_delay
        self.events: list[tuple[str, bytes]] = []
        self._pending: list[bytes] = []
        self._lock = threading.Lock()

    def reset_input_buffer(self) -> None:
        return None

    def write(self, chunk: bytes) -> None:
        with self._lock:
            self._pending.append(bytes(chunk))
            self.events.append(("write", bytes(chunk)))

    def flush(self) -> None:
        return None

    def readline(self) -> bytes:
        # Slow enough that an unlocked implementation would interleave the other
        # command's writes while this one is waiting for its echo.
        time.sleep(self.echo_delay)
        with self._lock:
            if not self._pending:
                return b""
            token = b"".join(self._pending)[:1]
            self._pending.clear()
            self.events.append(("echo", token))
            return token


def test_concurrent_move_and_skill_serialize_on_the_single_lock():
    port = _FakePort()
    backend = SerialBackend("/dev/fake", 115200)
    backend._serial = port

    async def both():
        return await asyncio.gather(
            backend.move_joints([(8, -40), (9, -45)], simultaneous=True),
            backend.run_skill("sit"),
        )

    move_res, skill_res = asyncio.run(both())

    # Each caller got its OWN ACK, not the other's: the tokens differ ('i' vs 'k').
    assert move_res.ok and move_res.response == "i"
    assert skill_res.ok and skill_res.response == "k"
    assert move_res.sent.startswith("i")
    assert skill_res.sent.startswith("ksit")

    # Rebuild the transactions from the port's event log. A transaction opens on a
    # write and closes on the matching echo; anything written inside an open
    # transaction must carry the same token.
    transactions: list[dict] = []
    current: dict | None = None
    for kind, payload in port.events:
        if kind == "write":
            token = payload[:1]
            if current is None:
                current = {"token": token, "chunks": [payload]}
            else:
                assert current["token"] == token, (
                    f"command {token!r} wrote inside command {current['token']!r}'s transaction"
                )
                current["chunks"].append(payload)
        else:  # echo
            assert current is not None, "echo arrived with no transaction open"
            assert current["token"] == payload, "echo did not belong to the open transaction"
            transactions.append(current)
            current = None
    assert current is None, "a transaction never received its echo"

    assert len(transactions) == 2
    assert {t["token"] for t in transactions} == {b"i", b"k"}
    # No write happened after an echo closed its transaction without opening a new one.
    assert [kind for kind, _ in port.events].count("echo") == 2


def test_second_command_waits_for_the_first_to_finish():
    port = _FakePort(echo_delay=0.15)
    backend = SerialBackend("/dev/fake", 115200)
    backend._serial = port

    async def sequenced():
        first = asyncio.create_task(backend.move_joints([(8, -40)], simultaneous=True))
        await asyncio.sleep(0.02)  # let the first task take the lock and block in readline
        second = asyncio.create_task(backend.run_skill("sit"))
        return await asyncio.gather(first, second)

    move_res, skill_res = asyncio.run(sequenced())
    assert (move_res.response, skill_res.response) == ("i", "k")
    kinds = [kind for kind, _ in port.events]
    # The skill's bytes cannot appear before the move's echo.
    first_echo = kinds.index("echo")
    first_skill_write = next(i for i, (kind, payload) in enumerate(port.events)
                             if kind == "write" and payload[:1] == b"k")
    assert first_skill_write > first_echo
