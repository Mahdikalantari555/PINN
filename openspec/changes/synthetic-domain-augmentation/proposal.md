# Proposal — Synthetic Domain Randomization and Remote-Sensing Augmentation

**Status:** research/design and test plan; no augmentation policy is accepted yet.  
**Scope:** synthetic experiment package and RADIANT synthetic fixtures only.

## Problem
The current synthetic twin is independent but narrow. More samples from one simplified generator can amplify simulator bias rather than improve generalization to the real HLS/S1 archive.

## Change
Build a multi-domain synthetic benchmark and a separate training-only augmentation pipeline. Evaluate observation augmentation, representation augmentation, and physical domain randomization as distinct factors. Measure sim-to-real benefit against real-only baselines on identical locked real splits.

## Goals
Broaden independent process/observation diversity; preserve physical and temporal coherence; match empirical sensor/acquisition/missingness distributions where observable; measure recovery and domain coverage before pretraining; quantify real held-out benefit.

## Non-goals
No synthetic truth claims about real fields, arbitrary spectral color jitter, test-driven augmentation tuning, or unverified stress diagnosis.
