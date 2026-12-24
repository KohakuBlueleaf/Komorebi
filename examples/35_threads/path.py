"""Plain path tracing: one path a thread, one loop over its bounces. The scene is a grid
of cells spread over the cores, and a path goes where its next cell is. See README.md.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import path_reference

import komorebi as km

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from reference import png  # the repository's

FAR = 1e30
SIDE = 16  # cells along each axis, each of side 1
CELLS = SIDE * SIDE * SIDE
OUTSIDE = CELLS
EYE_X, EYE_Y, EYE_Z = 8.01, 8.01, 0.01  # looking along z
RADIUS, COLOUR, GLOW, SPHERE = 3, 4, 7, 8  # a cell's floats: centre, radius, ...


def step(random: km.u32) -> km.u32:
    """The next of a sequence of 32-bit words (xorshift)."""
    random ^= random << 13
    random ^= random >> 17
    random ^= random << 5
    return random


def mix(random: km.u32) -> km.u32:
    """Another sequence's first word: every bit hangs on every bit of `random`."""
    random ^= random >> 16
    random *= 0x7FEB352D
    random ^= random >> 15
    random *= 0x846CA68B
    random ^= random >> 16
    return random


def part(random: km.u32) -> km.fp32:
    """A word as a float from 0 to 1."""
    return (random >> 8) / 16777216.0


def dot(a: km.Floats[3], b: km.Floats[3]) -> km.fp32:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def along(origin: km.Floats[3], way: km.Floats[3], far: km.fp32) -> km.Floats[3]:
    """The point `far` along the ray."""
    return km.Floats[3](
        origin[0] + far * way[0], origin[1] + far * way[1], origin[2] + far * way[2]
    )


def unit(a: km.Floats[3]) -> km.Floats[3]:
    size = 1.0 / math.sqrt(dot(a, a))
    return km.Floats[3](a[0] * size, a[1] * size, a[2] * size)


def ahead(pixel: km.u32, width: km.u32, random: km.u32) -> km.Floats[3]:
    """The way from the eye through a point of the pixel."""
    x = (pixel % width + part(random)) / width - 0.5
    y = (pixel // width + part(step(random))) / width - 0.5
    return unit(km.Floats[3](x, y, 0.8))


def cell_of(point: km.Floats[3]) -> km.u32:
    return int(point[0]) + SIDE * (int(point[1]) + SIDE * int(point[2]))


def next_cell(cell: km.u32, origin: km.Floats[3], way: km.Floats[3]) -> km.u32:
    """The cell the ray enters after `cell`; OUTSIDE when it leaves the grid."""
    nearest = FAR
    after = OUTSIDE
    stride = 1
    for axis in range(3):
        at = cell // stride % SIDE
        if way[axis] > 0.0:
            far = (at + 1 - origin[axis]) / way[axis]
            if far < nearest:
                nearest = far
                after = cell + stride if at + 1 < SIDE else OUTSIDE
        elif way[axis] < 0.0:
            far = (at - origin[axis]) / way[axis]
            if far < nearest:
                nearest = far
                after = cell - stride if at > 0 else OUTSIDE
        stride *= SIDE
    return after


def meet(sphere: km.Floats[SPHERE], origin: km.Floats[3], way: km.Floats[3]) -> km.fp32:
    """How far along the ray the cell's sphere is, FAR when it is not met."""
    if sphere[RADIUS] == 0.0:
        return FAR
    off = km.Floats[3](
        origin[0] - sphere[0], origin[1] - sphere[1], origin[2] - sphere[2]
    )
    half = dot(off, way)
    inside = half * half - dot(off, off) + sphere[RADIUS] * sphere[RADIUS]
    if inside <= 0.0:
        return FAR
    far = -half - math.sqrt(inside)
    return far if far > 0.001 else FAR


def scatter(
    point: km.Floats[3], sphere: km.Floats[SPHERE], random: km.u32
) -> km.Floats[3]:
    """A way off a matte surface: its normal plus a point of the unit sphere."""
    size = 2.0
    ball = km.Floats[3](0.0, 0.0, 0.0)
    while size > 1.0 or size < 0.0001:
        for axis in range(3):
            random = step(random)
            ball[axis] = 2.0 * part(random) - 1.0
        size = dot(ball, ball)
    size = 1.0 / math.sqrt(size)
    for axis in range(3):
        normal = (point[axis] - sphere[axis]) / sphere[RADIUS]
        ball[axis] = ball[axis] * size + normal * 1.0001
    return unit(ball)


class Paths(km.Program):
    """A sphere in some of the cells, light from the sky and from the spheres' glow."""

    WIDTH = km.constant(256)
    PIXELS = km.constant(65536)
    BOUNCES = km.constant(8)
    cells: km.Copies[km.Floats[SPHERE], CELLS]
    film: km.Home[km.Floats[3], PIXELS] = km.home(merge=km.add)

    @km.thread
    def path(self, sample: km.u32):
        pixel = sample % self.PIXELS
        random = mix(sample + 1)
        origin = km.Floats[3](EYE_X, EYE_Y, EYE_Z)
        way = ahead(pixel, self.WIDTH, random)
        carried = km.Floats[3](1.0, 1.0, 1.0)
        light = km.Floats[3](0.0, 0.0, 0.0)
        for _ in range(self.BOUNCES):
            cell = cell_of(origin)
            far = FAR
            while cell != OUTSIDE:
                km.go(self.cells[cell])
                far = meet(self.cells[cell], origin, way)
                if far < FAR:
                    break
                cell = next_cell(cell, origin, way)
            if cell == OUTSIDE:
                sky = 0.5 + 0.5 * way[1]
                light = along(light, carried, sky)
                break
            km.go(self.cells[cell])  # there already: the walk ended in it
            sphere: km.Floats[SPHERE] = self.cells[cell]
            light = along(light, carried, sphere[GLOW])
            for axis in range(3):
                carried[axis] *= sphere[COLOUR + axis]
            origin = along(origin, way, far)
            random = mix(random)
            way = scatter(origin, sphere, random)
        km.emit(self.film[pixel], light)


def scene(seed=1):
    """The cells: a floor of balls, one in seven of the cells above it with a ball of
    its own size and colour, some of them glowing, and none about the eye."""
    rng = np.random.default_rng(seed)
    z, y, x = np.indices((SIDE, SIDE, SIDE)).reshape(3, -1)
    corner = np.stack([x, y, z], -1)
    floor = y == 4
    near = (abs(x - 7.5) < 2) & (abs(y - 7.5) < 3) & (z < 3)
    ball = (y > 4) & (y < 13) & (rng.random(CELLS) < 1 / 7) & ~near
    radius = rng.uniform(0.2, 0.48, CELLS)
    middle = (
        corner + radius[:, None] + rng.random((CELLS, 3)) * (1 - 2 * radius)[:, None]
    )
    cells = np.zeros((CELLS, SPHERE), np.float32)
    cells[ball, :RADIUS] = middle[ball]
    cells[ball, RADIUS] = radius[ball] - 0.001
    cells[ball, COLOUR:GLOW] = rng.uniform(0.25, 0.95, (CELLS, 3))[ball]
    cells[ball & (rng.random(CELLS) < 1 / 6), GLOW] = 3
    cells[floor, :RADIUS] = corner[floor] + 0.5
    cells[floor, RADIUS] = 0.499
    cells[floor, COLOUR:GLOW] = np.where((x + z)[floor, None] % 2, 0.8, 0.4)
    return cells


def log(line):
    print(line, file=sys.stderr)


def film(program, samples):
    """(the film of `samples` paths a pixel, the microseconds of its run)."""
    program.film.write(np.zeros(program.film.placement.shape))
    event = program.run(Paths.path, program.film.placement.count * samples)
    return program.film.read(), event.microseconds


def parted(lights, exact):
    """How many paths end more than a step of an 8-bit picture from `exact`'s."""
    return int((abs(lights - exact).max(axis=-1) > 1 / 256).sum())


def judge(cells, single, picture, samples, bounces):
    """Whether the films of one path a pixel and of `samples` are right, and the cells
    a path sees. README.md says where the bounds come from."""
    pixels, width = len(single), math.isqrt(len(single))

    def trace(real, samples):
        eye = EYE_X, EYE_Y, EYE_Z
        return path_reference.trace(cells, eye, width, samples, bounces, real, SIDE)

    exact, _ = trace(np.float64, 1)
    card, host = parted(single, exact), parted(trace(np.float32, 1)[0], exact)
    most = host + 4 * math.sqrt(card + host)
    print(
        f"one path a pixel: {card} of {pixels:,} end elsewhere than in fp64 "
        f"({100 * card / pixels:.2f} %; numpy's fp32: {host}, at most {most:.0f})"
    )
    lights, seen = trace(np.float64, samples)
    lights = lights.reshape(samples, pixels, 3)
    off = picture / samples - lights.mean(axis=0)
    error = math.sqrt((off**2).mean())
    level = off.mean(axis=1)
    level = level.mean() / max(level.std() / math.sqrt(pixels), 1e-12)
    right = card <= most and abs(level) <= 4
    if samples > 1:
        noise = math.sqrt(lights.var(axis=0, ddof=1).mean() / samples)
        bound = noise * math.sqrt(2 * most / pixels)
        right = right and error <= bound
        print(
            f"{samples} paths a pixel: error {error:.5f} (rms, at most {bound:.5f}), "
            f"the picture's noise {noise:.5f}; mean light {lights.mean():.5f}, the "
            f"card's off by {off.mean():+.1e}, {level:+.1f} standard errors"
        )
    return right, seen / (pixels * samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, help="cores (default: all whole groups)")
    parser.add_argument("--width", type=int, default=128, help="the picture's, square")
    parser.add_argument("--samples", type=int, default=16, help="paths a pixel")
    parser.add_argument("--bounces", type=int, default=8)
    parser.add_argument(
        "--group", type=int, default=8, help="cores that hold one copy of the scene"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--png", type=Path, help="where to write the picture")
    args = parser.parse_args()
    print(Paths.report())
    cells, times = scene(), []
    with km.Session(log=log) as session:
        ranks = args.ranks or (session.ranks - 2) // args.group * args.group
        copies = max(ranks // args.group, 1)
        program = Paths(
            session,
            ranks=ranks,
            copies={"cells": copies},
            place={"film": km.cyclic},
            WIDTH=args.width,
            PIXELS=args.width**2,
            BOUNCES=args.bounces,
            cells=cells,
        )
        single, _ = film(program, 1)
        for _ in range(args.repeat):
            picture, time = film(program, args.samples)
            times.append(time)
        busy = program.busy.mean()
    if args.png:
        rows = (picture / args.samples).reshape(args.width, args.width, 3)[::-1]
        png.write_png(args.png, png.to_srgb8(rows))
    right, seen = judge(cells, single, picture, args.samples, args.bounces)
    paths, time = args.width**2 * args.samples, np.median(times)
    print(
        f"{ranks} ranks, {copies} of the scene, {paths:,} paths of {seen:.1f} cells: "
        f"{'right' if right else 'NOT right'}, median {time / 1000:,.1f} ms "
        f"({args.repeat} runs)\n{paths / time:.2f} million paths and "
        f"{paths * seen / time:.1f} million cells a second, cores busy "
        f"{100 * busy:.0f} %"
    )
    sys.exit(0 if right else 1)


if __name__ == "__main__":
    main()
