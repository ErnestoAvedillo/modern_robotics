"""Tests for the mass and inertia of the platform read from the URDF."""
import json
from pathlib import Path

import numpy as np
import pytest

from build_bot import build_bot
from inertia import split_G

CODE = Path(__file__).resolve().parent.parent / "code"


@pytest.fixture(scope="module")
def bot():
    config = json.loads((CODE / "youBot.json").read_text())
    return build_bot(config, CODE)


def test_platform_mass_includes_wheels_but_not_the_moving_arm(bot):
    """Chassis 22, wheels and casters 2, plate 1, arm base 0.845,
    laser 0.16 (kg)"""
    mass, _, _ = split_G(bot.platform.G)
    assert mass == pytest.approx(26.005)


def test_platform_inertia_is_symmetric_and_positive(bot):
    G = bot.platform.G
    np.testing.assert_allclose(G, G.T, atol=1e-12)
    assert np.linalg.eigvalsh(G).min() > 0


def test_centre_of_mass_is_on_the_middle_plane(bot):
    """The robot is symmetric: left and right weigh the same"""
    _, com, _ = split_G(bot.platform.G)
    assert com[1] == pytest.approx(0, abs=1e-3)
