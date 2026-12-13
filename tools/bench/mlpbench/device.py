"""Serial device driver over an injectable line transport.

Robustness rules (ruling R14, Task 8/9 hardware findings):
- Opening the port resets the ESP32; ROM bootloader bytes (115200 baud, so
  garbage at 921600) precede the first reply and can be glued to it. `connect`
  retries HELLO until a well-formed INFO + OK arrives within `boot_timeout_s`.
- Timeouts are per line (inactivity), never per command: a long batch is silent
  for tens of seconds.
- Replies can stall in the CP2102 / host USB path: the tail of a reply is only
  delivered once the device sends more bytes. A blank line does not help (the
  device does not answer it), so after `nudge_after` seconds of silence the
  driver sends one `HELLO` per command. Its INFO/OK reply follows the current
  reply and releases the stuck tail; it is skipped as leading noise by the next
  command (every reader skips lines until one that can start its reply).
"""
from __future__ import annotations

import sys
import time
from typing import Callable, Protocol

from .protocol import (DeviceError, DeviceInfo, ProtocolError, RunResult, format_check,
                       format_run, parse_check, parse_hello, parse_info_line, parse_run)


class Transport(Protocol):
    def write_line(self, line: str) -> None: ...
    def read_line(self, timeout: float) -> str | None: ...  # None = nothing within timeout
    def close(self) -> None: ...


class SerialTransport:
    """pyserial transport. Lines end in '\\n'; bytes decode with errors='replace'."""

    POLL_S = 0.05

    def __init__(self, port: str, baud: int):
        import serial

        self.ser = serial.Serial(port, baud, timeout=self.POLL_S)
        self.buf = bytearray()

    def write_line(self, line: str) -> None:
        self.ser.write((line + "\n").encode("ascii"))
        self.ser.flush()

    def read_line(self, timeout: float) -> str | None:
        deadline = time.monotonic() + timeout
        while True:
            i = self.buf.find(b"\n")
            if i >= 0:
                raw = bytes(self.buf[:i])
                del self.buf[:i + 1]
                return raw.decode("ascii", errors="replace").rstrip("\r")
            if time.monotonic() >= deadline:
                return None
            # read() returns after >= 1 byte or POLL_S; in_waiting grabs the rest
            data = self.ser.read(max(1, self.ser.in_waiting))
            if data:
                self.buf += data

    def close(self) -> None:
        self.ser.close()


def _starts_run(line: str) -> bool:
    return line == "B 0" or line.startswith(("NOFIT ", "UNSUPPORTED", "ERR"))


def _starts_check(line: str) -> bool:
    return line.startswith(("Y 0 ", "ERR"))


def _starts_hello(line: str) -> bool:
    return line.startswith(("INFO ", "ERR"))


class Device:
    def __init__(self, transport: Transport, boot_timeout_s: float = 5.0,
                 nudge_after_s: float = 2.0, log: Callable[[str], None] | None = None):
        self.t = transport
        self.boot_timeout_s = boot_timeout_s
        self.nudge_after_s = nudge_after_s
        self.log = log or (lambda msg: print(msg, file=sys.stderr))
        self.info: DeviceInfo | None = None
        self.nudges = 0          # HELLO nudges sent after silence (R14)
        self.skipped_lines = 0   # stray lines skipped before a reply started

    @classmethod
    def open(cls, port: str, baud: int, boot_timeout_s: float = 5.0, **kw) -> "Device":
        dev = cls(SerialTransport(port, baud), boot_timeout_s=boot_timeout_s, **kw)
        dev.connect()
        return dev

    def close(self) -> None:
        self.t.close()

    # ------------------------------------------------------------------ low level

    def drain(self, quiet_s: float = 0.2, max_s: float = 3.0) -> list[str]:
        """Read and discard until `quiet_s` passes with no line."""
        got, end = [], time.monotonic() + max_s
        while time.monotonic() < end:
            line = self.t.read_line(quiet_s)
            if line is None:
                break
            got.append(line)
        return got

    def resync(self, line_timeout: float, hello_every: float | None = None) -> int:
        """Re-establish reply framing after a failed command; returns lines discarded.

        Sends HELLO and discards everything until an INFO line followed by OK. The
        firmware runs commands one at a time, in order, so that reply can only
        arrive after any earlier command (e.g. a RUN the host gave up on while the
        device was still busy) has finished and printed its whole reply. Without
        this, a late `B 0` would be taken as the start of the retry's reply and
        every later reply would be shifted by one config.

        HELLO is re-sent after `hello_every` s of silence (a reply held in the USB
        bridge, or a HELLO lost while the device rebooted); extra INFO/OK pairs are
        skipped later as leading noise. Raises ProtocolError after `line_timeout`
        s without any line.
        """
        hello_every = self.nudge_after_s if hello_every is None else hello_every
        self.t.write_line("HELLO")
        now = time.monotonic()
        last = last_hello = now
        discarded = 0
        info: DeviceInfo | None = None
        while True:
            now = time.monotonic()
            silent = now - last
            if silent >= line_timeout:
                raise ProtocolError(f"resync: no line for {line_timeout:.1f} s "
                                    f"({discarded} lines discarded)")
            wait = min(line_timeout - silent, max(hello_every - (now - last_hello), 0.0))
            line = self.t.read_line(wait)
            if line is None:
                if time.monotonic() - last_hello >= hello_every:
                    self.t.write_line("HELLO")
                    last_hello = time.monotonic()
                continue
            last = time.monotonic()
            if info is not None and line == "OK":
                self.info = info
                if discarded:
                    self.log(f"[device] resync: discarded {discarded} stale lines")
                return discarded
            info = None
            discarded += 1
            k = line.find("INFO ")
            if k >= 0:
                try:
                    info = parse_info_line(line[k:])
                    discarded -= 1  # our own reply, not stale data
                except ProtocolError:
                    info = None

    def connect(self) -> DeviceInfo:
        """HELLO until a well-formed INFO + OK, absorbing reset/boot noise."""
        deadline = time.monotonic() + self.boot_timeout_s
        attempts = 0
        while True:
            attempts += 1
            self.t.write_line("HELLO")
            info = None
            wait_end = min(deadline, time.monotonic() + 1.0)
            while True:
                left = wait_end - time.monotonic()
                line = self.t.read_line(max(left, 0.0))
                if line is None:
                    break
                if info is not None and line == "OK":
                    self.drain(0.2)  # duplicate replies from earlier HELLOs
                    self.info = info
                    return info
                info = None
                k = line.find("INFO ")
                if k >= 0:  # boot bytes may be glued to the front of the line
                    try:
                        info = parse_info_line(line[k:])
                    except ProtocolError:
                        info = None
                if time.monotonic() >= wait_end:
                    break
            if time.monotonic() >= deadline:
                raise ProtocolError(f"no valid HELLO reply within {self.boot_timeout_s:.1f} s "
                                    f"({attempts} attempts)")

    def send(self, line: str, *, first: Callable[[str], bool] | None = None,
             line_timeout: float = 10.0, nudge_after: float | None = None) -> list[str]:
        """Send one command; return its reply lines up to and including OK or ERR.

        Lines before the first one accepted by `first` are skipped (stale nudge
        replies, noise). Raises ProtocolError after `line_timeout` s without a line.
        """
        nudge_after = self.nudge_after_s if nudge_after is None else nudge_after
        self.t.write_line(line)
        reply: list[str] = []
        nudged = False
        last = time.monotonic()
        while True:
            now = time.monotonic()
            silent = now - last
            if silent >= line_timeout:
                raise ProtocolError(f"timeout: no line for {line_timeout:.1f} s after "
                                    f"{len(reply)} reply lines to {line!r}")
            wait = line_timeout - silent
            if not nudged:
                wait = min(wait, max(nudge_after - silent, 0.0))
            got = self.t.read_line(wait)
            if got is None:
                if not nudged and time.monotonic() - last >= nudge_after:
                    nudged = True
                    self.nudges += 1
                    self.log(f"[device] {nudge_after:.1f} s silent after {len(reply)} lines "
                             f"of {line.split()[0]}: nudging with HELLO")
                    self.t.write_line("HELLO")
                continue
            last = time.monotonic()
            if not reply and first is not None and not first(got):
                self.skipped_lines += 1
                continue
            reply.append(got)
            if got == "OK" or got.startswith("ERR"):
                return reply

    # ------------------------------------------------------------------ commands

    def hello(self, line_timeout: float = 5.0) -> DeviceInfo:
        self.info = parse_hello(self.send("HELLO", first=_starts_hello,
                                          line_timeout=line_timeout))
        return self.info

    def check(self, rc, n_out: int, n_check: int = 16, line_timeout: float = 10.0):
        """CHECK <hidden> <kernel> <activation>; `rc` is a RunConfig (or anything
        with hidden/kernel/activation). Returns float32 (n_check, n_out)."""
        lines = self.send(format_check(rc.hidden, rc.kernel, rc.activation),
                          first=_starts_check, line_timeout=line_timeout)
        return parse_check(lines, n_out, n_check)

    def run(self, rc, *, samples: int, batch: int, warmup: int = 0,
            line_timeout: float = 30.0, nudge_after: float | None = None) -> RunResult:
        """RUN a RunConfig (or a preformatted RUN line) and parse it strictly."""
        line = rc if isinstance(rc, str) else format_run(rc, None, samples=samples,
                                                         batch=batch, warmup=warmup)
        lines = self.send(line, first=_starts_run, line_timeout=line_timeout,
                          nudge_after=nudge_after)
        return parse_run(lines, samples, batch)


__all__ = ["Device", "DeviceError", "ProtocolError", "SerialTransport", "Transport"]
