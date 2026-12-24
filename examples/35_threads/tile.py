"""A renderer's tile: five steps, each where the last one left its planes; the shadow is
another thread's, and the core takes other tiles while one waits for it. See README.md.

    python tile.py --ranks 2 12 64 --apart    # the shadows on cores of their own
"""

import argparse
import sys

import numpy as np

import komorebi as km


@km.tile_function
def covered(x, y):
    """How far inside the unit disc each point is."""
    return km.relu(1.0 - x * x - y * y)


@km.tile_function
def lit(depth, surface, shadow):
    return km.sqrt(depth) * surface * shadow


@km.tile_function
def toned(light):
    return light / (1.0 + light)


class Screen(km.Program):
    TILES = km.constant(64)
    rays: km.Everywhere[km.Tiles[2], TILES]  # each tile's x and y
    paint: km.Everywhere[km.Tiles[1], TILES]
    display: km.Home[km.Tiles[1], TILES]

    def visibility(self, t: km.u32) -> km.Tiles[1]:
        return covered(self.rays[t][0], self.rays[t][1])

    def material(self, t: km.u32, depth: km.Tiles[1]) -> km.Tiles[1]:
        return self.paint[t] * depth

    @km.thread
    def shadow(self, t: km.u32):
        km.send(self.tile[t], self.visibility((t + 1) % self.TILES))

    @km.thread
    def tile(self, t: km.u32):
        depth = self.visibility(t)
        surface = self.material(t, depth)
        shadow: km.Tiles[1] = km.wait(self.shadow[t])
        light: km.Tiles[1] = lit(depth, surface, shadow)
        km.emit(self.display[t], toned(light))


def expected(rays, paint):
    """The picture in float64."""
    rays, paint = rays.astype(np.float64), paint.astype(np.float64)
    depth = np.maximum(1.0 - rays[:, 0] ** 2 - rays[:, 1] ** 2, 0.0)[:, None]
    light = np.sqrt(depth) * (paint * depth) * np.roll(depth, -1, axis=0)
    return light / (1.0 + light)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 12, 64])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--apart", action="store_true", help="shadows on the last half of the ranks"
    )
    args = parser.parse_args()
    rng, tiles = np.random.default_rng(1), Screen.TILES.default
    rays = rng.uniform(-1, 1, (tiles, 2, 32, 32)).astype(np.float32)
    paint = rng.uniform(0, 1, (tiles, 1, 32, 32)).astype(np.float32)
    want, right = expected(rays, paint), True
    with km.Session() as session:
        for ranks in args.ranks:
            place = None
            if args.apart:
                half = ranks // 2
                place = {"tile": range(half), "shadow": range(half, ranks)}
            program = Screen(session, ranks=ranks, place=place, rays=rays, paint=paint)
            both = [Screen.tile, Screen.shadow]
            times = [program.run(both, tiles).microseconds for _ in range(args.repeat)]
            error = np.abs(program.display.read() - want).max()
            right &= bool(error < 1e-5)
            print(
                f"{ranks} ranks: {np.median(times):.1f} us, largest error {error:.1e}"
            )
        print(program.report())
    print("right" if right else "NOT right")
    sys.exit(0 if right else 1)


if __name__ == "__main__":
    main()
