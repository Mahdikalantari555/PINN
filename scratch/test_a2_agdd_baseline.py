import numpy as np
import pytest

import a2_agdd_baseline as a2


def _series():
    rows=[]
    for year in range(2020,2026):
        for day in range(0,120,4):
            agdd=day*5.0
            dae=float(day)
            base=0.15+0.004*day-0.000018*day**2
            value=base+0.006*np.sin(day/9+year)+0.002*np.cos(day/5)
            if year==2025 and day>=100:
                value-=0.09
            date=np.datetime64(f"{year}-01-01")+np.timedelta64(day,"D")
            rows.append((date,value,agdd,dae,str(year)))
    arr=list(zip(*rows))
    return [np.asarray(arr[0]),np.asarray(arr[1],float),np.asarray(arr[2],float),
            np.asarray(arr[3],float),np.asarray(arr[4],str)]


def test_a2_fits_training_years_and_scores_heldout_anomaly():
    dates,values,agdd,dae,years=_series()
    model,fit=a2.fit_a2(dates,values,agdd,dae,years,train_years=["2020","2021","2022","2023","2024"])
    test=years=="2025"
    scored=a2.score_a2(model,dates[test],values[test],agdd[test],dae[test],years[test])
    assert fit["crossfit_count"]>=100
    assert 2.0<=model.tau_days<=180.0
    assert np.isfinite(scored["expected"]).all()
    normal=np.median(scored["score"][:20])
    stressed=np.median(scored["score"][-5:])
    assert stressed>normal+1.0


def test_a2_rejects_train_test_overlap():
    dates,values,agdd,dae,years=_series()
    model,_=a2.fit_a2(dates,values,agdd,dae,years,train_years=["2020","2021","2022","2023","2024"])
    with pytest.raises(ValueError,match="overlap"):
        a2.score_a2(model,dates[:10],values[:10],agdd[:10],dae[:10],years[:10])


def test_a2_requires_three_training_years_and_verified_dae():
    dates,values,agdd,dae,years=_series()
    with pytest.raises(ValueError,match="three distinct"):
        a2.fit_a2(dates,values,agdd,dae,years,train_years=["2020","2021"])
    bad=dae.copy(); bad[0]=-1
    with pytest.raises(ValueError,match="non-negative"):
        a2.fit_a2(dates,values,agdd,bad,years,train_years=["2020","2021","2022","2023","2024"])


def test_a2_is_one_dimensional_pixel_contract():
    dates,values,agdd,dae,years=_series()
    with pytest.raises(ValueError,match="one-dimensional"):
        a2.fit_a2(dates,np.column_stack([values,values]),agdd,dae,years,
                  train_years=["2020","2021","2022","2023","2024"])
