"""KM_GUARD's page bound on a card with no tensor table (km_extent.hpp): the session's
DRAM tensors as a sorted list in each core's L1, after its control block; a page call
past its tensor's last page is refused by name. Over islands the table's entry says."""

import contextlib
import gc
import weakref

import numpy as np

# The most tensors a list holds unless the session says (Session.page_bounds): 12
# bytes of every core's L1 each.
MOST = 1024
LINE = 64  # a list entry counts a tensor's bytes in 64-byte lines
_once = None  # inside collected(): whether its one collection is made; else None


@contextlib.contextmanager
def collected():
    """For a block that drops none of a session's tensors (a load, a class's make):
    it asks for the live ones several times and collects at most once."""
    global _once
    before, _once = _once, bool(_once)
    try:
        yield
    finally:
        _once = before


class Registry:
    """The DRAM tensors a session made and still holds, without keeping them alive."""

    def __init__(self):
        self._tensors = weakref.WeakValueDictionary()
        self._made = 0

    def add(self, tensor):
        if tensor.in_dram:
            self._tensors[self._made] = tensor
            self._made += 1

    def at(self, address):
        """The tensor made at `address` and not freed, else None (no collection)."""
        found = [t for t in list(self._tensors.values()) if not getattr(t, "freed", 0)]
        found = [t for t in found if t.address == address]  # a freed one has none
        return found[-1] if found else None

    def live(self):
        """The tensors still alive and not freed (a freed one has no address), after
        a collection: a tensor only a reference cycle holds is not counted, so a
        class's room and the load's list do not depend on when Python collects."""
        global _once
        if self._tensors and not _once:  # none: a collection adds no tensor
            gc.collect()
            _once = None if _once is None else True
        return [t for t in self._tensors.values() if not getattr(t, "freed", False)]


def listed(tensors, most, banks):
    """(the list's words: count, then address, lines and lines in each of `banks` DRAM
    banks a tensor, by address, padded to 16 bytes; the tensors listed; those left
    unchecked past `most`)."""
    entries = {}
    for tensor in tensors:
        bytes_ = tensor.pages * tensor.aligned_page_bytes
        bank = -(-tensor.pages // banks) * tensor.aligned_page_bytes
        if tensor.aligned_page_bytes % LINE == 0 and bytes_ > 0 and tensor.address:
            # the last at an address
            entries[tensor.address] = (tensor, bytes_ // LINE, bank // LINE)
    ordered = sorted(entries.items())
    kept, left = ordered[:most], [entry[0] for _, entry in ordered[most:]]
    words = [len(kept)]
    for address, (_, lines, bank_lines) in kept:
        words += [address, lines, bank_lines]
    words += [0] * (-len(words) % 4)
    return np.array(words, np.uint32), [entry[0] for _, entry in kept], left


def unchecked_says(left, most):
    """The load's log line for tensors past the list (None: none)."""
    if not left:
        return None
    named = ", ".join(f"{t.shape} {t.dtype} at {t.address:#x}" for t in left[:4])
    more = f" and {len(left) - 4} more" if len(left) > 4 else ""
    return (
        f"page bounds: {len(left)} DRAM tensors past the list's {most} are not "
        f"checked: {named}{more} (Session.page_bounds = n lists more, 12 B of L1 each)"
    )
