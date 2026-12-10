# RADIANT Independent Synthetic Twin — Generator Contract

**Status:** software-test generator only; not a validated crop model or field truth source.  
**Purpose:** provide an independent, reproducible process generator for inverse-crime-resistant software checks and controlled parameter-recovery probes.

## Independence boundary

The generator does not import candidate RADIANT process equations, model, observation decoder, or training losses. It produces its own latent trajectories and then samples irregular optical-like acquisitions. Shared data containers and solar-geometry utility code are plumbing, not shared crop-process truth. The generated spectra are deliberately simplified and are not HLS SRF-convolved reflectance.

## Synthetic daily process

For each synthetic sequence, randomized parameters include RUE (\epsilon\in[0.5,1.4];g\,MJ^{-1}\), biomass capacity (K\in[6400,7200];g\,m^{-2}\), and initial soil-water fraction. The daily biomass generator is:

\[
B_{t+1}=\max\left(1, B_t+
\left[\epsilon R_{s,t}(0.45+0.5\theta_t)
f_T(T_t)s_t\left(1-\frac{B_t}{K}\right)
-0.001B_t\right]\xi_t\right)
\]

where (R_s) is synthetic daily shortwave radiation ([MJ\,m^{-2}\,d^{-1}]), (\theta) is a dimensionless synthetic soil-water state, (f_T=\exp(-((T-27)/13)^2)), (s_t\) is either 1 or 0.45 during a generated stress interval, and (\xi_t\in[0.985,1.015]) is a small random daily multiplier. A generated removal event applies a random retention factor after the continuous growth step.

The soil-water generator is a deliberately simplified bounded bucket:

\[
\theta_{t+1}=\operatorname{clip}\left(
\theta_t+\frac{P_t-0.65ET_{0,t}}{320}+\eta_t,
0.05,0.58\right)
\]

with (P) and (ET_0) in (mm\,d^{-1}\), 320 mm as a synthetic storage scale, and (\eta\) as small zero-mean process noise. It is not FAO-56 and must not be used to infer field soil moisture.

The synthetic optical proxy is:

\[
fAPAR_t=1-\exp(-0.00075B_t)
\]

It is an invertible generator observation, not an HLS reflectance retrieval or an empirically validated biomass relationship.

## Multi-year forcing

Temperature and radiation use a fixed 365.25-day annual phase. The period is independent of requested simulation length, so a six-year experiment contains six annual cycles rather than one stretched cycle. Solar day-of-year is wrapped to the supported 1–365 interval.

## Parameter-recovery probe

`recover_twin_growth_parameters` estimates only (\epsilon) and (K) by linear least squares after algebraically rearranging the generator transition. The probe assumes the generator's soil-water trajectory, stress interval, event dates, and daily random multiplier are known. It inverts the synthetic fAPAR proxy to obtain biomass.

This is an **oracle identifiability/software test**, not a RADIANT neural parameter-recovery result. It does not show that HLS observations alone identify RUE, capacity, water state, stress, or events. The test uses disjoint synthetic sequences and known covariates.

## Falsification and regression checks

- Fixed seed gives identical forcing and trajectories; changed seed changes the draw.
- Seasonal temperature repeats approximately after 365 days.
- Known RUE and capacity are recoverable from noiseless synthetic fAPAR when covariates are supplied.
- Noisy fAPAR probe reports design rank and condition number; non-identifiable fits fail closed.
- The six-year candidate-process test checks finite bounded state propagation, root-zone water closure, and daily biomass/residue ledger closure with explicit stock-cap and harvest/export outflows. This remains a software accounting check, not agronomic validation.

## Claim boundary

The twin supports software debugging, inverse-crime separation, controlled sensitivity, and oracle recovery tests. It does not validate RADIANT physics, PROSAIL, HLS sensor harmonization, crop stress detection, sugarcane physiology, or real-data predictive skill. No synthetic metric may be reported as field performance.
