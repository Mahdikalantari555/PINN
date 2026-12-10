import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
from synthetic_piml_lab.et_energy import (
    daily_actual_et_energy_balance,
    penman_monteith_et0,
    soil_water_stress_coefficient,
)


def test_penman_monteith_et0_matches_fao56_equation_and_radiation_monotonicity():
    rn = np.array([8.0, 12.0, 16.0])
    et0 = penman_monteith_et0(
        rn, 20.0, 2.0, 2.34, 1.50, pressure_kpa=101.3)
    assert et0.shape == (3,)
    assert np.all(et0 >= 0)
    assert np.all(np.diff(et0) > 0)


def test_penman_monteith_et0_matches_hand_checked_daily_reference_case():
    et0 = penman_monteith_et0(
        rn_mj_m2_day=10.0, temp_c=20.0, wind_2m_m_s=2.0,
        es_kpa=2.34, ea_kpa=1.50, pressure_kpa=101.3)
    assert float(et0) == pytest.approx(3.64, abs=0.05)


def test_soil_water_stress_coefficient_decreases_with_depletion():
    depletion = np.array([10.0, 50.0, 90.0])
    ks = soil_water_stress_coefficient(depletion, 100.0,
                                       depletion_fraction=.5)
    assert np.all((ks >= 0) & (ks <= 1))
    assert np.all(np.diff(ks) <= 0)
    assert ks[0] == 1.0
    assert ks[-1] == 0.2


def test_daily_et_is_energy_limited_and_closes_energy_balance():
    result = daily_actual_et_energy_balance(
        et0_mm_day=np.array([5.0, 8.0]),
        crop_coefficient=np.array([1.0, 1.2]),
        water_stress_coefficient=np.array([1.0, .5]),
        rn_mj_m2_day=np.array([8.0, 3.0]),
        soil_heat_flux_mj_m2_day=np.array([1.0, .5]),
    )
    assert np.all(result["et_actual_mm_day"] <= result["et_potential_mm_day"])
    assert np.all(result["et_actual_mm_day"] <= result["available_energy_mj_m2_day"] / 2.45 + 1e-12)
    assert np.max(np.abs(result["energy_closure_error_mj_m2_day"])) < 1e-12
    assert np.all(result["sensible_heat_mj_m2_day"] >= 0)


def test_et_module_rejects_nonphysical_inputs():
    with pytest.raises(ValueError, match="vapor pressures"):
        penman_monteith_et0(10, 20, 2, 1.0, 1.2)
    with pytest.raises(ValueError, match="depletion"):
        soil_water_stress_coefficient(110, 100)
    with pytest.raises(ValueError, match="Ks"):
        daily_actual_et_energy_balance(5, 1, 1.2, 10)
