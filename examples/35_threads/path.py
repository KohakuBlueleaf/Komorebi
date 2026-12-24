"""Plain path tracing: one path a thread, one loop over its bounces. The scene is a grid
of cells spread over the cores, and a path goes where its next cell is. See README.md.
"""

import math

import komorebi as km

FAR = 1e30
WORD = 0xFFFFFFFF
SIDE = 16  # cells along each axis, each of side 1
CELLS = SIDE * SIDE * SIDE
OUTSIDE = CELLS
RADIUS, COLOUR, GLOW, SPHERE = 3, 4, 7, 8  # a cell's floats: centre, radius, ...


def step(random: km.u32) -> km.u32:
    """The next of a sequence of 32-bit words (xorshift)."""
    random ^= random << 13 & WORD
    random ^= random >> 17
    random ^= random << 5 & WORD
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
    cells: km.Home[km.Floats[SPHERE], CELLS]
    film: km.Home[km.Floats[3], PIXELS] = km.home(merge=km.add)

    @km.thread
    def path(self, sample: km.u32, samples: km.u32):
        pixel = sample // samples
        random = step(sample * 2 + 1)
        origin: km.Floats[3] = km.Floats[3](SIDE / 2 + 0.01, SIDE / 2 + 0.01, 0.01)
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
            random = step(random)
            way = scatter(origin, sphere, random)
        km.emit(self.film[pixel], light)


if __name__ == "__main__":
    print(Paths.report())
