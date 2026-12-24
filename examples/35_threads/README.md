# 35 threads

Five programs written as threads: one piece of work, straight, in five words
(`km.go`, `km.emit`, `km.send`, `km.wait`, `km.ask`). The compiler cuts a thread where it
must meet another core; `report()` prints each cut: the line, the word, where to, what
travels or stays there and its bytes.

| Program | The work | Its threads |
|---|---|---|
| [lookup.py](lookup.py) | example 14's: keys followed through a table spread over the cores | go to a key's slot, to a value, and on |
| [selfplay.py](selfplay.py) with [connect.py](connect.py) | connect four against itself | a game keeps its tree and asks what a position is worth |
| [product.py](product.py) | a matrix product split over K | one a rank, their shares added up a tree |
| [tile.py](tile.py) | a renderer's tile in five steps | its planes stay, one wait for its shadow |
| [path.py](path.py) | plain path tracing in a grid of cells | one a path, one loop over its bounces |

```
python lookup.py     # the cuts of its thread
```
