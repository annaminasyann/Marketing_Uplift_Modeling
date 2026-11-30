import pytest

from uplift.data import CampaignConfig, simulate_campaign


@pytest.fixture(scope="session")
def campaign():
    return simulate_campaign(CampaignConfig(n=20_000, seed=11))
