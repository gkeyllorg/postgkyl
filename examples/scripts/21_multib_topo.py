"""Inspect and plot a six-block topology, including its periodic core."""

import matplotlib.pyplot as plt
import postgkyl as pg
from _example_paths import TEST_DATA, prepare_output_dir

DATA = TEST_DATA / "generated"
OUTPUT = prepare_output_dir()

path = DATA / "topology_asdex-block_topo.gkyl"
data = pg.load(path)
assert data.topology.num_blocks == 6
assert data.topology.connections[5][1] == ((5, 1, 3), (5, 1, 1))
figure = pg.multib_topo(path=str(path),
                        print=True,
                        plot=True,
                        no_show=True,
                        saveas=str(OUTPUT / "21_multib_topo.png"))
assert len(figure.axes[0].patches) == 13
plt.close(figure)
