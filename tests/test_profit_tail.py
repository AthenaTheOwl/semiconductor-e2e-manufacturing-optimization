import numpy as np
import pytest

from src.model import SimulationOutput


@pytest.mark.parametrize(("profits", "expected"), [
    ([100] * 49 + [-800], -260),  # Worst 2.5 draws: -800, 100, half of 100.
    ([10, 40], 10),              # The tail fits inside one draw.
    (list(range(1, 41)), 1.5),   # Exactly two draws.
])
def test_cvar_uses_bottom_five_percent_of_profit(profits, expected):
    zeros = np.zeros(len(profits))
    output = SimulationOutput(profits=np.array(profits), costs=zeros, revenues=zeros, total_dies=zeros, demand=1)
    assert output.cvar_95 == pytest.approx(expected)
