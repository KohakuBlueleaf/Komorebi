"""A matrix product split over K: each thread adds its share of the blocks, then the
shares are added up a tree of the threads. See README.md."""

import komorebi as km


class Split(km.Program):
    """Y = X W: one row of tiles of X, WIDTH columns of tiles of W."""

    K_TILES = km.constant(64)
    WIDTH = km.constant(7)
    BLOCK = km.constant(2)  # K tiles of a block
    y: km.Home[km.Tiles[WIDTH], 1]

    @km.tile_function(fidelity="HiFi4")
    def times(x, w):
        return x @ w

    @km.thread
    def product(self, j: km.u32, n: km.u32, x: km.Tensor, w: km.Tensor):
        first = j * self.K_TILES // n
        last = (j + 1) * self.K_TILES // n
        part = km.tile.zeros(km.fp32, self.WIDTH)
        for xb, wb in zip(
            km.Stream(x.tiles[0:1, first:last], block=self.BLOCK),
            km.Stream(
                w.tiles[first:last, 0 : self.WIDTH], block=self.BLOCK * self.WIDTH
            ),
        ):
            part += self.times(xb, wb)
        step = 1
        while step < n:
            if j & step:
                km.send(self.product[j - step], part)  # to the one that adds mine
                return
            if j + step < n:
                part += km.wait(self.product[j + step])
            step *= 2
        km.emit(self.y[0], part)


if __name__ == "__main__":
    print(Split.report())
