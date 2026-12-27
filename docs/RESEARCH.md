# Research notes: Portfolio Optimization Engine

Stress-test portfolio construction methods when expected returns and covariance are uncertain.

## Methodology
Minimum variance solves min w' Sigma w under sum(w)=1, w>=0, caps and optional expected return floor. Risk budgeting solves a positive-domain convex log-barrier problem and normalizes the result. Diagonal shrinkage is a configurable convex mixture of sample covariance and its diagonal; it is not an estimated Ledoit–Wolf coefficient. Black–Litterman begins with implied equilibrium excess returns proportional to covariance times market weights, then updates with linear views and an uncertainty covariance. Scenario CVaR minimizes threshold plus positive excess loss averaged over the prescribed tail probability.

## Research evidence
- [Markowitz (1952), Portfolio Selection](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x): variance and expected return as portfolio allocation objectives, contingent on parameter estimates.
- [Ledoit and Wolf (2004), A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices](https://doi.org/10.1016/S0927-5398(03)00007-0): motivates covariance shrinkage; this package uses a simpler manually chosen target and coefficient.
- [Black and Litterman (1992), Global Portfolio Optimization](https://doi.org/10.2469/faj.v48.n5.28): equilibrium prior and view uncertainty.
- [Rockafellar and Uryasev (2000), Optimization of Conditional Value-at-Risk](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf): basis for the scenario LP.

## Interpretation and failure conditions
Estimated means are noisy; cap-constrained efficient frontiers still inherit input error. Risk parity ignores expected return and depends on covariance. The implementation requires positive-definite covariance for variance methods; shrinkage does not repair zero-variance assets. CVaR scenarios may omit future crises. No realized trading cost, lot size, tax or turnover optimization is included.

## Next experiment
Compare equal weight, shrinkage minimum variance and risk budgeting in rolling out-of-sample periods using consistent return histories, realistic costs and estimation-window sensitivity.
