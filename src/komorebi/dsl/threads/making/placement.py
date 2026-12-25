"""Where a made program's state lives: each index's rank and place there, the rows the
host writes and reads, the rule as the generated C++ has it."""

import numpy as np

from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import BLOCK, F32, Array, place_of
from komorebi.errors import ProgramError

PLACE_BITS = 20  # km_threads.hpp kPlaceBits


class Placement:
    """State `name` over `ranks` ranks: `rule` a front.Place, `copies` how many groups
    of ranks hold it whole (a home: one)."""

    def __init__(self, program, name, placed, count, rule, copies, ranks):
        self.name, self.kind, self.count = name, placed.type, count
        self.everywhere = placed.kind == "everywhere"
        self.rule, self.copies = rule, copies
        self.group = ranks // copies
        self.ranks = ranks
        said = f"{program}: place of {name}"
        index = np.arange(count)
        if self.everywhere:
            self.owner, self.place, self.part = np.zeros(count, int), index, count
            self.cxx = "km::Whole"
            return
        if rule.kind == "block":
            self.part = -(-count // self.group)
            self.owner, self.place = np.divmod(index, self.part)
        elif rule.kind == "cyclic":
            self.part = -(-count // self.group)
            self.place, self.owner = np.divmod(index, self.group)
        else:
            self.owner = np.asarray(rule.table)
            if len(self.owner) != count:
                raise ProgramError(
                    f"{said}: a list of {len(self.owner)} ranks, and {name} has "
                    f"{count} indices; give one for each"
                )
            if self.owner.min() < 0 or self.owner.max() >= self.group:
                raise ProgramError(
                    f"{said}: a rank outside 0 to {self.group - 1} in the list"
                )
            order = np.argsort(self.owner, kind="stable")
            held = np.bincount(self.owner, minlength=self.group)
            starts = np.cumsum(held) - held
            self.place = np.empty(count, int)
            self.place[order] = index - np.repeat(starts, held)
            self.part = int(held.max())
        if self.part >> PLACE_BITS:
            raise ProgramError(
                f"{said}: {self.part:,} indices on one rank, {(1 << PLACE_BITS) - 1:,} "
                "at most; spread it over more ranks"
            )
        self.cxx = {
            "block": f"km::Block<{count}u, {self.group}u>",
            "cyclic": f"km::Cyclic<{count}u, {self.group}u>",
            "table": "km::Table",
        }[rule.kind]

    @property
    def width(self):
        """Words of an element."""
        return self.kind.bytes // 4

    @property
    def dtype(self):
        kind = self.kind.element if isinstance(self.kind, Array) else self.kind
        return np.float32 if kind is F32 else np.uint32

    @property
    def shape(self):
        """The state's shape on the host: the indices, then an array's elements."""
        return (self.count, *([self.width] if isinstance(self.kind, Array) else []))

    def table(self):
        """The rule's words (a table): rank above, place below."""
        return (self.owner << PLACE_BITS | self.place).astype(np.uint32)

    def rows(self, values):
        """[ranks, part x width] words of the state's `values`."""
        values = np.asarray(values)
        if values.shape != self.shape:
            raise ProgramError(
                f"{self.name}: an array of shape {self.shape}, got {values.shape}"
            )
        fitted = values.astype(self.dtype)
        words = fitted.view(np.uint32).reshape(self.count, self.width)
        if self.everywhere:
            return np.tile(words.reshape(1, -1), (self.ranks, 1))
        rows = np.zeros((self.ranks, self.part, self.width), np.uint32)
        for copy in range(self.copies):
            rows[self.owner + copy * self.group, self.place] = words
        return rows.reshape(self.ranks, -1)

    def values(self, rows):
        """The state's values from the ranks' rows."""
        rows = np.asarray(rows).reshape(-1, self.part, self.width)
        words = np.ascontiguousarray(rows[self.owner, self.place]).astype(np.uint32)
        return words.view(self.dtype).reshape(self.shape)


def placements(name, owner, ranks, place, copies):
    """{state: Placement} of a made program, in the class's order: `place` and `copies`
    the make's, by state."""
    for given, what, kinds in (
        (place, "place", ("home", "copies")),
        (copies, "copies", ("copies",)),
    ):
        for state in given:
            if state not in owner.placed or owner.placed[state].kind not in kinds:
                said = " or ".join(f"km.{spelling(kind)}" for kind in kinds)
                have = [n for n, each in owner.placed.items() if each.kind in kinds]
                raise ProgramError(
                    f"{name}: {what} of {state!r}: name a {said} of the class "
                    f"({', '.join(have) or 'it has none'})"
                )
    made = {}
    for state, placed in owner.placed.items():
        held = copies.get(state, 1)
        if not isinstance(held, int) or not 1 <= held <= ranks:
            raise ProgramError(f"{name}: copies of {state}: 1 to {ranks}, got {held!r}")
        count = owner.count(state)
        rule = place_of(name, state, place.get(state, BLOCK))
        made[state] = Placement(name, state, placed, count, rule, held, ranks)
    return made
