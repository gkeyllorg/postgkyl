"""postgkyl's gk_balance and its budget between output frames (gk_balance_intervals), run in the pgkyl environment
viewer.json names (the viewer does not import postgkyl), saved to an .npz the viewer reads.

    <pgkyl's python> pgkyl_balance.py '<json: {"budgets": {tag: {"species": [...], "quantity": ...}, ...},
    "edges": [the frames' times, ...], balance keyword arguments}>' OUT

OUT holds, for each budget's tag: '<tag>__<term>' at the diagnostics' samples (budget_rates' terms: time, source,
outflow, gain, residual, between_blocks, round_off), and over the intervals between the edges '<tag>__over_time' (their
middles), '<tag>__over_imbalance', and the shares of it '<tag>__over_between_blocks' and '<tag>__over_round_off'.
Nothing here computes: each array is postgkyl's own."""
import json
import sys

import matplotlib

matplotlib.use(
    'Agg')  # balance() draws its figure, which the viewer does not show
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from postgkyl.diagnostics.gk.balance import balance  # noqa: E402
from postgkyl.diagnostics.gk.budgets import budget_rates, interval_budget  # noqa: E402


def main(spec, out):
  spec = json.loads(spec)
  budgets, edges = spec.pop('budgets'), spec.pop('edges')
  arrays = {}
  for tag, budget in budgets.items():
    fig, traces = balance(**spec, **budget)
    plt.close(fig)
    rates = budget_rates(traces)
    arrays |= {f'{tag}__{term}': v for term, v in rates.items()}
    del rates['gain']
    over = interval_budget(**rates,
                           frame_times=edges,
                           quantity=budget['quantity'])
    arrays |= {
        f'{tag}__over_time': over.midpoints,
        f'{tag}__over_imbalance': over.imbalance,
        f'{tag}__over_between_blocks': over.share(over.between_blocks),
        f'{tag}__over_round_off': over.share(over.round_off)
    }
  np.savez(out, **arrays)


if __name__ == '__main__':
  main(*sys.argv[1:])
