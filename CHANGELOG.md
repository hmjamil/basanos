# Changelog

## 0.2.0 (2026-12-08)

Added
* `weighted_wor_test`: disagreement-weighted anytime-valid test drawing without replacement, for any fixed sampling
  design (disagreement-proportional, predicted-variance, cost-aware, or custom weights), with optional unequal costs
  and an optional census of the highest-disagreement units; the certificate's bounds are applied at every step.
  With disagreement-proportional draws it reproduces the round-2 post hoc analysis exactly.
* `predicted_variance_weights`, `unit_rise`, `certificate_cost`, `cost_aware_order`.
* Tests for the new functions (equivalence with the round-2 analysis code, error rates under three designs).
* `reproduce/`: post hoc notebooks for rounds 2–4, simulation scripts (simulated data) that reproduce the reported
  simulations exactly, result tables of all reported runs, `make_figures_posthoc.py`, and a README mapping analyses
  to scripts.

Unchanged
* All 0.1.0 functions and the command-line tool (its live weighted mode remains the with-replacement test).

## 0.1.0 (2026-12-07)

First public release.
