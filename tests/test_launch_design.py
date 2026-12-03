"""A/A simulation checks clustering rather than invented online outcomes. Agent-written 2026-10-30."""
import pytest

from esci_search.launch_design import simulate_aa


def test_seeded_clustered_aa_exposes_naive_inflation():
    result = simulate_aa(replicates=200,users_per_arm=1000,sessions_per_user=8,rho=.3,seed=0)
    assert result == simulate_aa(replicates=200,users_per_arm=1000,sessions_per_user=8,rho=.3,seed=0)
    assert result["naive"]["false_positive_rate"] > result["user_delta"]["false_positive_rate"] + .05
    assert result["synthetic"] is True
    assert result["assumptions"]["conversion_probability"] == .05
    assert result["sample_sizes"]["relative_mde_2pct"]["clustered_sessions_per_arm"] > result["sample_sizes"]["relative_mde_2pct"]["iid_sessions_per_arm"]


def test_invalid_simulation_inputs_are_refused():
    for kwargs in ({"rho":1.}, {"users_per_arm":1}, {"replicates":0}, {"conversion_probability":0.}):
        with pytest.raises(ValueError):
            simulate_aa(**kwargs)
