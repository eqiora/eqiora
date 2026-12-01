"""Check the distinction between an order used and the next order proposed."""
from types import SimpleNamespace

import numpy as np

from check_time_method import accepted_step_trace


def test_orders_and_step_sizes_describe_the_accepted_attempt():
    # The second attempt is rejected. The last accepted step uses BDF2
    # (alpha_s = -3/2) and proposes returning to order one.
    header = SimpleNamespace(accepted=[True, False, True], t=[0.25, 0.25, 0.375],
                             k=[2, 2, 1], h=[0.25, 0.125, 0.25])
    trace = SimpleNamespace(header=header, alphas=[-1, -1.5, -1.5], cj=[4, 6, 12])
    times, sizes, orders, _ = accepted_step_trace(trace)
    np.testing.assert_array_equal(times, [0.25, 0.375])
    np.testing.assert_array_equal(sizes, [0.25, 0.125])
    np.testing.assert_array_equal(orders, [1, 2])
