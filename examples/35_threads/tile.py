"""A renderer's tile: five steps, each where the last one left its planes; the shadow is
another thread's, and the core takes other tiles while one waits for it. See README.md.
"""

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


if __name__ == "__main__":
    print(Screen.report())
