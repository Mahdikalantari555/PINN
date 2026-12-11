import numpy as np
import pytest

from phenology_aligned_baseline import fit_aligned_baseline, score_aligned_baseline


def _records():
    out={}
    for year in range(2020,2026):
        dates=np.datetime64(f"{year}-05-01")+np.arange(0,125,5).astype("timedelta64[D]")
        dae=np.arange(0,125,5,dtype=float)
        agdd=dae*(5.2+0.08*(year-2020))
        doy=np.array([int(str(d)[5:7])*31+int(str(d)[8:10]) for d in dates],float)
        values=.12+.58/(1+np.exp(-(dae-35)/12))
        values+=.008*np.sin(dae/8+year)+.004*np.cos(dae/5)
        if year==2025:
            values=values-.12*np.clip((dae-75)/20,0,1)
        out[str(year)]={"dates":dates,"coordinate":agdd,"values":values}
    return out


def test_agdd_baseline_uses_training_years_and_detects_heldout_drop():
    records=_records()
    model,fit=fit_aligned_baseline(records,train_years=["2020","2021","2022","2023","2024"],
                                   alignment="agdd",fit_ou=True)
    scored=score_aligned_baseline(model,records["2025"],year="2025")
    assert fit["crossfit_count"]>=60
    assert model.tau_days is not None and 2<=model.tau_days<=180
    supported=np.isfinite(scored["expected"])
    assert supported.sum()>=20
    # The model deliberately refuses to extrapolate beyond common training support.
    assert np.isnan(scored["expected"][-2:]).all()
    assert np.nanmax(scored["raw_residual_score"][supported])>2
    assert np.nanmax(scored["ou_innovation_score"][supported])>2
    assert np.nanmedian(scored["residual"][15:20]) < np.nanmedian(scored["residual"][:5])


def test_dae_and_doy_are_distinct_alignment_arms():
    records=_records()
    for year,rec in records.items():
        rec["coordinate"]=np.arange(0,125,5,dtype=float)
    dae,_=fit_aligned_baseline(records,train_years=["2020","2021","2022","2023","2024"],
                               alignment="dae",fit_ou=False)
    assert dae.alignment=="dae"
    assert dae.tau_days is None
    with pytest.raises(ValueError,match="overlaps"):
        score_aligned_baseline(dae,records["2020"],year="2020")


def test_baseline_rejects_missing_training_year_and_bad_series():
    records=_records()
    with pytest.raises(ValueError,match="absent"):
        fit_aligned_baseline(records,train_years=["2018","2019","2020"],alignment="agdd")
    broken=dict(records)
    broken["2020"]={**records["2020"],"coordinate":records["2020"]["coordinate"][:-1]}
    with pytest.raises(ValueError,match="aligned"):
        fit_aligned_baseline(broken,train_years=["2020","2021","2022"],alignment="agdd")


def test_baseline_rejects_non_monotonic_agdd():
    records=_records()
    records["2020"]={**records["2020"],"coordinate":records["2020"]["coordinate"].copy()}
    records["2020"]["coordinate"][5]=-10
    with pytest.raises(ValueError,match="non-decreasing"):
        fit_aligned_baseline(records,train_years=["2020","2021","2022"],alignment="agdd")



def test_heldout_score_rejects_duplicate_dates_and_nonmonotonic_phase_axis():
    records=_records()
    model,_=fit_aligned_baseline(records,train_years=["2020","2021","2022","2023","2024"],
                                 alignment="agdd",fit_ou=False)
    rec={k:np.asarray(v).copy() for k,v in records["2025"].items()}
    rec["coordinate"][10]=rec["coordinate"][9]-1
    with pytest.raises(ValueError,match="non-decreasing"):
        score_aligned_baseline(model,rec,year="2025")
    rec={k:np.asarray(v).copy() for k,v in records["2025"].items()}
    rec["dates"][10]=rec["dates"][9]
    with pytest.raises(ValueError,match="unique"):
        score_aligned_baseline(model,rec,year="2025")
