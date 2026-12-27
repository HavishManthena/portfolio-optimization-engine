import numpy as np
from allocation import *
def run():
    cov=np.array([[.04,.012,.008],[.012,.09,.02],[.008,.02,.025]])
    mu=np.array([.08,.12,.055]); rng=np.random.default_rng(42)
    samples=rng.multivariate_normal(mu/252,cov/252,500)
    return {"data":"hypothetical annual means and covariance; simulated scenarios",
            "minimum_variance":optimize(cov).tolist(),"risk_parity":risk_parity(cov).tolist(),
            "risk_contributions":risk_contributions(risk_parity(cov),cov).tolist(),
            "frontier":efficient_frontier(cov,mu,[.07,.08,.09,.10,.11]),
            "min_cvar":min_cvar(samples).tolist(),
            "black_litterman_posterior":black_litterman(cov,[.4,.3,.3],[[1,-1,0]],[.02],[[.001]]).tolist()}

if __name__ == "__main__":
    import json
    print(json.dumps(run(),indent=2,allow_nan=False))
