"""path.py's algorithm in numpy, all paths at once: the same random words, floats of the
type asked for. See README.md."""

import numpy as np

MIX = (16, 0x7FEB352D), (15, 0x846CA68B)
CHUNK = 1 << 18  # paths at once


def mix(x):
    for shift, factor in MIX:
        x = (x ^ x >> np.uint32(shift)) * np.uint32(factor)
    return x ^ x >> np.uint32(16)


def step(x):
    x = x ^ x << np.uint32(13)
    x = x ^ x >> np.uint32(17)
    return x ^ x << np.uint32(5)


def dot(a, b):
    return (a * b).sum(axis=-1)


def unit(a):
    return a / np.sqrt(dot(a, a))[..., None]


def part(random, real):
    return (random >> np.uint32(8)).astype(real) / real(1 << 24)


def ahead(pixel, width, random, real):
    """The ways from the eye through a point of each pixel."""
    x = (pixel % width).astype(real) + part(random, real)
    y = (pixel // width).astype(real) + part(step(random), real)
    half, deep = real(0.5), np.full(len(pixel), 0.8, real)
    return unit(np.stack([x / real(width) - half, y / real(width) - half, deep], -1))


def meet(sphere, origin, way):
    """How far along each ray its sphere is, infinity when it is not met."""
    off = origin - sphere[:, :3]
    half = dot(off, way)
    inside = half * half - dot(off, off) + sphere[:, 3] ** 2
    far = -half - np.sqrt(np.maximum(inside, 0))
    met = (sphere[:, 3] > 0) & (inside > 0) & (far > 0.001)
    return np.where(met, far, np.inf)


def next_cell(cell, origin, way, side):
    """The cell (x, y, z) each ray enters after `cell`."""
    wall = cell + (way > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        far = np.where(way != 0, (wall.astype(way.dtype) - origin) / way, np.inf)
    axis = far.argmin(axis=-1)
    after, rows = cell.copy(), np.arange(len(cell))
    after[rows, axis] += np.where(way[rows, axis] > 0, 1, -1)
    return after


def scatter(point, sphere, random, real):
    """Ways off matte surfaces: the normal plus a point of the unit sphere."""
    ball = np.zeros_like(point)
    left = np.arange(len(point))
    while len(left):
        for axis in range(3):
            random[left] = step(random[left])
            ball[left, axis] = real(2) * part(random[left], real) - real(1)
        size = dot(ball[left], ball[left])
        left = left[(size > 1) | (size < 0.0001)]
    normal = (point - sphere[:, :3]) / sphere[:, 3:4]
    return unit(unit(ball) + normal * real(1.0001))


def walk(cells, origin, way, side):
    """(how far each ray's first sphere is, its cell's number, the cells it saw)."""
    cell = np.floor(origin).astype(np.int64)
    far, seen = np.full(len(origin), np.inf, origin.dtype), 0
    left = np.arange(len(origin))
    strides = np.array([1, side, side * side])
    while len(left):
        seen += len(left)
        far[left] = meet(cells[cell[left] @ strides], origin[left], way[left])
        left = left[np.isinf(far[left])]
        cell[left] = next_cell(cell[left], origin[left], way[left], side)
        left = left[((cell[left] >= 0) & (cell[left] < side)).all(axis=-1)]
    return far, cell @ strides, seen


def trace(cells, eye, width, samples, bounces, real, side):
    """(each path's light [paths, 3], the cells all of them saw), for `samples` paths a
    pixel of a picture `width` wide and high, in floats of type `real`."""
    cells = cells.astype(real)
    lights, seen = [], 0
    for first in range(0, width * width * samples, CHUNK):
        last = min(first + CHUNK, width * width * samples)
        light, more = some(
            cells, eye, width, bounces, real, side, np.arange(first, last)
        )
        lights.append(light)
        seen += more
    return np.concatenate(lights), seen


def some(cells, eye, width, bounces, real, side, sample):
    """trace() of the paths numbered `sample`."""
    random = mix((sample + 1).astype(np.uint32))
    way = ahead(sample % (width * width), width, random, real)
    origin = np.tile(np.asarray(eye, real), (len(sample), 1))
    light, carried = np.zeros_like(origin), np.ones_like(origin)
    on, seen = np.arange(len(sample)), 0  # the paths still on their way
    for _ in range(bounces):
        far, cell, more = walk(cells, origin, way, side)
        seen += more
        out = np.isinf(far)
        sky = real(0.5) + real(0.5) * way[out, 1]
        light[on[out]] += carried[out] * sky[:, None]
        met = ~out
        on, far, sphere = on[met], far[met], cells[cell[met]]
        light[on] += carried[met] * sphere[:, 7:8]
        carried = carried[met] * sphere[:, 4:7]
        origin = origin[met] + far[:, None] * way[met]
        random = mix(random[met])
        way = scatter(origin, sphere, random.copy(), real)
    return light, seen
