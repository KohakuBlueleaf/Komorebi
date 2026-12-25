"""A card a process left without closing (killed, or ended with the X280 runtime open).
Its programs still run on the X280: the next open ends them as that process would have.
A mesh's link routers are ended by the driver as the process dies (RouterEnds). The
card's driver file is here too."""

import fcntl
import os
import struct
import time

from komorebi.bench.power import driver_number
from komorebi.device import mock
from komorebi.errors import CardNotReady
from komorebi.session import process

NOC_WRITE_AT_CLOSE, NOC_READ, NOC_WRITE = (0xFA << 8 | n for n in (14, 18, 19))
TIMEOUT = 5.0  # seconds a stopped program has to return
RESET_REQUIRED = "reset-required"  # in an X280 open's refusal of such a card

# The X280 tiles a session uses, by hardware index, and the register that holds a tile
# in reset (bit 4 + index: released), on Blackhole.
TILES = {0: (8, 3), 1: (8, 9)}
ARC, RESET = (8, 0), 0x80030014


class DriverFile:
    """The driver's file of card `card` (as this process numbers them). A context
    manager; the file is open from here to close(). `held`: opened after a session;
    the driver then leaves the card's power state, and so the X280's clock."""

    def __init__(self, card, held=False):
        # O_APPEND: the driver's word for a file that asks for power itself. Opening
        # any other sets the clocks anew, the X280's to 800 MHz.
        flags = os.O_RDWR | (os.O_APPEND if held else 0)
        self.file = os.open(f"/dev/tenstorrent/{driver_number(card)}", flags)

    def _io(self, request, tile, address, value=0):
        """One 4- or 8-byte access over the NoC, by the driver."""
        width = 4 if tile == ARC else 8
        words = bytearray(
            struct.pack("<IIHHBB2xQQ", 32, 0, *tile, 0, width, address, value)
        )
        fcntl.ioctl(self.file, request, words)
        return struct.unpack_from("<Q", words, 24)[0]

    def read(self, tile, address):
        """The 8 bytes (4 of the ARC tile) at `address` of `tile` (x, y)."""
        return self._io(NOC_READ, tile, address)

    def write(self, tile, address, value):
        """Writes 8 bytes at `address` of `tile` (x, y)."""
        self._io(NOC_WRITE, tile, address, value)

    def write_at_close(self, tile, address, word):
        """The 4 bytes the driver writes when this file closes, a killed process's too
        and before its memory is unmapped; tile None: nothing after all."""
        x, y = tile or (0, 0)
        words = struct.pack(
            "<IIBBBxIQQ", 32, 0, tile is not None, x, y, 0, address, word
        )
        fcntl.ioctl(self.file, NOC_WRITE_AT_CLOSE, words)

    def close(self):
        """Closes the file (once)."""
        if self.file is not None:
            os.close(self.file)
            self.file = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class RouterEnds:
    """The words the driver writes when this process dies, which end the link routers of
    an open mesh as the runtime's close does. `cards`: the mesh's, by its columns."""

    def __init__(self, mesh, cards):
        self.files = []
        for column, card in enumerate(cards):
            for x, y, address, word in mesh.device(column).router_ends():
                try:
                    file = DriverFile(card, held=True)  # one word a file
                    file.write_at_close((x, y), address, word)
                except OSError:  # a driver without the call: a kill leaves routers
                    return
                self.files.append(file)

    def close(self):
        """After the mesh's own close, which ended the routers: nothing left to write.
        (Closing a driver's file sets the clocks anew.)"""
        for file in self.files:
            file.write_at_close(None, 0, 0)
            file.close()
        self.files = []


def ended_said(card):
    """The line of an open that ended what was left on `card` (take_back)."""
    return (
        f"komorebi: card {card}: ended the X280 programs that a process gone without "
        "closing left running"
    )


def left_running(*cards):
    """What an open says of cards with programs left running that it could not end."""
    named = ",".join(map(str, cards))
    return (
        f"no live process holds card{'s' if len(cards) > 1 else ''} {named}: an "
        "earlier process left the dispatcher running (killed, or ended with the X280 "
        "runtime open): " + process.reset(cards[0], named=named)
    )


def take_back(card, module):
    """Ends what a process that is gone left running on `card`'s X280: whether there
    was any. Nothing while a live process holds the card. For a card this process has
    not opened, whose programs are not its own. `module`: the native host module."""
    if (
        mock.active()
        or os.environ.get(process.MOCK)
        or not hasattr(module, "hart_words")  # built without the X280
        or process.card_arch(card) != "blackhole"
        or process.chip_holder(card) is not None
    ):
        return False
    words = module.hart_words()
    try:
        with DriverFile(card) as file:
            left = _left(file, words)
            for tile in reversed(left):  # the thread before its dispatcher
                _end(file, tile, words, card)
    except OSError:  # a driver without the NoC calls: the X280's open says what is left
        return False
    return bool(left)


def _left(file, words):
    """The tiles whose four cores run, or ran to their end, a program of the runtime's
    protocol."""
    released = file.read(ARC, RESET)
    left = []
    for index, tile in TILES.items():
        if not released >> 4 + index & 1:  # in reset nothing of it can be read
            continue
        phases = _records(file, tile, words["PHASE"])
        ran = _records(file, tile, words["RAN"])
        if set(phases) <= {words["RUNNING"], words["RETURNED"]} and ran == _records(
            file, tile, words["RUN"]
        ):
            left.append(tile)
    return left


def _records(file, tile, first):
    """The word at `first` of each of the four cores' records, 64 bytes a core."""
    return [file.read(tile, first + 64 * core) for core in range(4)]


def _end(file, tile, words, card):
    """Stops the program on `tile` and takes its cores back to idle."""
    for step, phase in (("STOP", "RETURNED"), ("RETURN_ACK", "IDLE")):
        for core in range(4):
            file.write(tile, words["COMMAND"] + 64 * core, words[step])
        until = time.monotonic() + TIMEOUT
        while (seen := _records(file, tile, words["PHASE"])) != [words[phase]] * 4:
            if time.monotonic() > until:
                raise CardNotReady(
                    f"{left_running(card)} (its X280 at {tile} did not stop within "
                    f"{TIMEOUT:g} s: phases {[hex(one) for one in seen]})",
                    card=card,
                )
            time.sleep(0.001)
