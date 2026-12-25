"""The two segments of examples/35_threads/path.py's thread run five ways on one core:
as threads are compiled today, with the core's own float instructions, in pack's vector
registers and in the lanes of the vector unit. See README.md."""

import argparse
import os
import secrets
import sys
from pathlib import Path

os.environ.setdefault("TT_METAL_SLOW_DISPATCH_MODE", "1")

import numpy as np

import komorebi as km

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "examples" / "35_threads"))

import path as program  # noqa: E402
import path_reference as reference  # noqa: E402

# layout.hpp's
LANES, PACKETS, FRAME, CELLS = 32, 32, 32, 4096
RAYS = LANES * PACKETS
RANDOM, ORIGIN, WAY, CARRIED, LIGHT, CELL, FAR = 2, 3, 6, 9, 12, 16, 17
STEP_WORDS, SCATTER_WORDS, FIRST_WAY = 2, 13, 16
STEP_OUT = 2 * PACKETS * 4
SCATTER_OUT = STEP_OUT + RAYS * STEP_WORDS
WAY_WORDS = SCATTER_OUT + RAYS * SCATTER_WORDS
WAYS = (
    "software float (threads today)",
    "float instructions, library divide and root",
    "float instructions, Newton divide and root",
    "pack's vector registers",
    "the vector unit's 32 lanes",
    "float instructions, the exact divide and root of a thread",
)
STRIDES = np.array([1, 16, 256])


def rays(cells, width=64, samples=4):
    """Rays as path.py's threads hold them when they come to a cell, and when they have
    met a ball: two dicts of arrays."""
    sample = np.arange(width * width * samples)
    random = reference.mix((sample + 1).astype(np.uint32))
    way = reference.ahead(sample % (width * width), width, random, np.float32)
    eye = np.float32([program.EYE_X, program.EYE_Y, program.EYE_Z])
    origin = np.tile(eye, (len(sample), 1))
    carried, light = np.ones_like(origin), np.zeros_like(origin)
    walkers, hitters = [], []
    for _ in range(program.Paths.BOUNCES.default):
        cell = np.floor(origin).astype(np.int64)
        far = np.full(len(origin), np.inf, np.float32)
        left = np.arange(len(origin))
        while len(left):
            number = cell[left] @ STRIDES
            walkers.append({"origin": origin[left], "way": way[left], "cell": number})
            far[left] = reference.meet(cells[number], origin[left], way[left])
            left = left[np.isinf(far[left])]
            cell[left] = reference.next_cell(cell[left], origin[left], way[left], 16)
            left = left[((cell[left] >= 0) & (cell[left] < 16)).all(axis=-1)]
        met = np.isfinite(far)
        state = {
            "random": random[met], "origin": origin[met], "way": way[met],
            "carried": carried[met], "light": light[met],
            "cell": cell[met] @ STRIDES, "far": far[met],
        }  # fmt: skip
        hitters.append(state)
        after = scattered(cells, state, np.float32)
        random, origin, way, carried, light = (
            after[name] for name in ("random", "origin", "way", "carried", "light")
        )
    return [
        {name: np.concatenate([each[name] for each in part]) for name in part[0]}
        for part in (walkers, hitters)
    ]


def scattered(cells, state, real):
    """What path.py's thread holds after a ball is met."""
    sphere = cells[state["cell"]].astype(real)
    origin, way, carried, light, far = (
        state[name].astype(real)
        for name in ("origin", "way", "carried", "light", "far")
    )
    point = origin + far[:, None] * way
    random = reference.mix(state["random"])
    return {
        "random": random,
        "origin": point,
        "way": reference.scatter(point, sphere, random.copy(), real),
        "carried": carried * sphere[:, 4:7],
        "light": light + carried * sphere[:, 7:8],
    }


def walked(cells, state, real):
    """(how far each ray's ball is, 1e30 for none; the cell it is in then)."""
    origin, way = state["origin"].astype(real), state["way"].astype(real)
    far = reference.meet(cells[state["cell"]].astype(real), origin, way)
    at = np.stack([state["cell"] // stride % 16 for stride in STRIDES], -1)
    after = reference.next_cell(at, origin, way, 16)
    inside = ((after >= 0) & (after < 16)).all(axis=-1)
    after = np.where(inside, after @ STRIDES, CELLS)
    met = np.isfinite(far)
    return np.where(met, far, 1e30), np.where(met, state["cell"], after)


def frames(state):
    """The messages' words."""
    words = np.zeros((RAYS, FRAME), np.uint32)
    places = {"origin": ORIGIN, "way": WAY, "carried": CARRIED, "light": LIGHT}
    for name, place in places.items():
        if name in state:
            words[:, place : place + 3] = state[name].astype(np.float32).view(np.uint32)
    words[:, CELL] = state["cell"]
    if "far" in state:
        words[:, FAR] = state["far"].astype(np.float32).view(np.uint32)
        words[:, RANDOM] = state["random"]
    return words


def ran(session, words, own_float):
    """One build of the kernel on core (0, 0): its output words, whether it ended, and
    the 2.75 its own conversion made an int."""
    nonce = secrets.randbits(32) | 1
    out_words = FIRST_WAY + len(WAYS) * WAY_WORDS + RAYS * FRAME
    given = session.tensor(words.reshape(1, -1), "uint32")
    taken = session.tensor(np.zeros((1, out_words), np.uint32), "uint32")
    core, launch = [(0, 0, 0, 0)], session.launch()
    for index, count in ((0, words.size), (16, out_words)):
        launch.cb(core, index, "float32", 4 * count, 4 * count)
    kernels = str(HERE / "kernels")
    launch.kernel(
        f"{kernels}/reader.cpp", core, 1, given.accessor_args(), [], [],
        [(0, 0, [given.address])],
    )  # fmt: skip
    launch.kernel(
        f"{kernels}/writer.cpp", core, 0, taken.accessor_args(), [], [],
        [(0, 0, [taken.address])],
    )  # fmt: skip
    launch.kernel(
        f"{kernels}/lanes.cpp", core, 2, [], [], [], [(0, 0, [nonce])],
        math_fidelity="HiFi4",
        flags=[("fp32_dest_acc_en", True), ("enable_trisc2_rvv", own_float)],
    )  # fmt: skip
    launch.run()
    session.device.finish()
    out = taken.read().reshape(-1)
    return out[FIRST_WAY:].copy(), int(out[0]) == nonce, int(out[1])


def errors(got, wanted):
    """(rms, largest) difference."""
    off = got.astype(np.float64) - wanted
    return np.sqrt((off**2).mean()), abs(off).max()


def judged(cells, walkers, hitters, block, name):
    """Prints a way's times and its results against numpy's."""
    times = block[: 2 * PACKETS * 4].reshape(2, PACKETS, 4)
    step = block[STEP_OUT:SCATTER_OUT].reshape(RAYS, STEP_WORDS)
    scatter = block[SCATTER_OUT:WAY_WORDS].reshape(RAYS, SCATTER_WORDS)
    print(f"\n{name}")
    split = times[0, 0, 0] != 0
    for segment, rows in zip(("cell step", "scatter"), times, strict=True):
        if split:
            parts = np.diff(rows[:, :3].astype(np.int64), axis=1, prepend=0)
            load, work, store = np.median(parts, axis=0)
            total = np.median(rows[:, 2])
            text = f"{load:.0f} load + {work:.0f} lanes + {store:.0f} store"
            if segment == "scatter":
                text += f"; {rows[:, 3].mean():.1f} tries a packet"
        else:
            total, text = np.median(rows[:, 3]), ""
        if total > 1:
            print(
                f"  {segment}: {total:,.0f} cycles for 32 rays, "
                f"{total / 32:,.1f} a ray {text}"
            )
    for real in (np.float32, np.float64):
        far, cell = walked(cells, walkers, real)
        got = step[:, 0].copy().view(np.float32)
        met = (got < 1e30) & (far < 1e30)
        print(
            f"  against {real.__name__}: {((got < 1e30) != (far < 1e30)).sum()} of "
            f"{RAYS} rays another answer, {(step[:, 1] != cell).sum()} another cell; "
            "distance off by {:.1e} rms, {:.1e} at most".format(
                *errors(got[met], far[met])
            )
        )
        if times[1, 0, 2] == 0 and times[1, 0, 3] == 1:
            continue  # a way without the scattering
        after = scattered(cells, hitters, real)
        lines = []
        for part, first in (("origin", 1), ("way", 4), ("carried", 7), ("light", 10)):
            got = scatter[:, first : first + 3].copy().view(np.float32)
            lines.append("{} {:.1e}, {:.1e}".format(part, *errors(got, after[part])))
        print(
            f"    scatter: {(scatter[:, 0] != after['random']).sum()} other random "
            f"words; off by (rms, most) {'; '.join(lines)}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    cells = program.scene()
    rng = np.random.default_rng(args.seed)
    parts = []
    for part in rays(cells):
        chosen = rng.choice(len(part["cell"]), RAYS, replace=False)
        parts.append({name: values[chosen] for name, values in part.items()})
    walkers, hitters = parts
    words = np.concatenate(
        [
            cells.view(np.uint32).ravel(),
            frames(walkers).ravel(),
            frames(hitters).ravel(),
        ]
    )
    with km.Session(log=lambda line: print(line, file=sys.stderr)) as session:
        blocks, whole, _ = ran(session, words, False)
        others, more, cut = ran(session, words, True)
    blocks = blocks[: len(WAYS) * WAY_WORDS].reshape(len(WAYS), WAY_WORDS)
    others = others[: len(WAYS) * WAY_WORDS].reshape(len(WAYS), WAY_WORDS)
    for way in (1, 2, 3, 5):  # the build with float instructions
        blocks[way] = others[way]
    if not (whole and more):
        sys.exit("lanes.py: a kernel did not end (no card: its reads are zeros)")
    for name, block in zip(WAYS, blocks, strict=True):
        judged(cells, walkers, hitters, block, name)
    print(f"\nint(2.75) by the core's own conversion: {cut}")


if __name__ == "__main__":
    main()
