import numpy as np
from cpgnet.synthetic import make_synthetic_batch

def test_generator_is_reproducible_and_includes_missingness():
    a=make_synthetic_batch(seed=9); b=make_synthetic_batch(seed=9)
    assert np.allclose(a.latent_biomass_proxy,b.latent_biomass_proxy)
    assert np.isnan(a.observations).any()
    assert a.anomaly_mask.shape==a.dt_days.shape
    assert a.management_event_mask.any() and (~a.forcing_mask).any()

def test_generator_rejects_invalid_arguments():
    try: make_synthetic_batch(steps=2)
    except ValueError: pass
    else: raise AssertionError("steps < 3 must fail")
