"""NOAA fractional-year solar geometry; inputs are explicit UTC acquisition time."""
from __future__ import annotations
import numpy as np

def solar_angles_noaa(day_of_year, utc_hour, latitude_deg, longitude_deg):
    """Return solar zenith/azimuth degrees; vectorized NOAA equations.

    `longitude_deg` is east-positive and `utc_hour` is decimal UTC hours. The
    output is geometric solar position, not atmospheric correction.
    """
    doy,h,lat,lon=np.broadcast_arrays(np.asarray(day_of_year,float),np.asarray(utc_hour,float),
                                      np.asarray(latitude_deg,float),np.asarray(longitude_deg,float))
    if np.any((doy<1)|(doy>366)) or np.any((h<0)|(h>=24)) or np.any((lat< -90)|(lat>90)) or np.any((lon< -180)|(lon>180)):
        raise ValueError("invalid day/hour/coordinate for solar geometry")
    gamma=2*np.pi/365.0*(doy-1+(h-12)/24)
    eqtime=229.18*(0.000075+0.001868*np.cos(gamma)-0.032077*np.sin(gamma)
                   -0.014615*np.cos(2*gamma)-0.040849*np.sin(2*gamma))
    decl=(0.006918-0.399912*np.cos(gamma)+0.070257*np.sin(gamma)
          -0.006758*np.cos(2*gamma)+0.000907*np.sin(2*gamma)
          -0.002697*np.cos(3*gamma)+0.00148*np.sin(3*gamma))
    true_solar_minutes=np.mod(h*60+eqtime+4*lon,1440)
    hour_angle=np.deg2rad(true_solar_minutes/4-180)
    phi=np.deg2rad(lat)
    cosz=np.sin(phi)*np.sin(decl)+np.cos(phi)*np.cos(decl)*np.cos(hour_angle)
    zenith=np.rad2deg(np.arccos(np.clip(cosz,-1,1)))
    # North-clockwise azimuth, NOAA convention.
    az=np.mod(np.rad2deg(np.arctan2(np.sin(hour_angle),
              np.cos(hour_angle)*np.sin(phi)-np.tan(decl)*np.cos(phi)))+180,360)
    return zenith,az
