"""Smoke test on synthetic data (no experimental data needed).

Run from the repository root:  python tests/smoke_test.py
Trains each VD variant for two epochs on random arrays shaped like the LCLS
dataset (spectrum (n, 197) -> current profile (n, 150)) and checks the outputs.
"""
import os
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from vd.vd_class import VD

rng = np.random.default_rng(0)
n, n_in, n_out = 200, 197, 150
X = rng.random((n, n_in))
y = rng.random((n, n_out))

vd = VD(X, y)
assert vd.x_train.shape == (160, n_in) and vd.y_test.shape == (40, n_out)

# deterministic NN
y_pred, y_pred_train = vd.vd_trainer(batch_size=32, epochs=2, mc=False)
assert y_pred.shape == (40, n_out) and y_pred_train.shape == (160, n_out)

# save / load round trip
with tempfile.TemporaryDirectory() as tmp:
    fname = vd.save_model("smoke", path=tmp)
    reloaded = VD.load_model(os.path.join(tmp, "smoke"))
    np.testing.assert_allclose(reloaded.predict(vd.x_test, verbose=0), y_pred, rtol=1e-4, atol=1e-5)

# MC dropout (Bayesian approximation): repeated passes must differ
vd.sample_times = 5
mc_mean, mc_std, mc_preds = vd.vd_trainer(batch_size=32, epochs=2, mc=True, p=0.2)
assert mc_mean.shape == (40, n_out) and len(mc_preds) == 5
assert mc_std.mean() > 0, "MC dropout should give non-zero predictive spread"

# deep ensemble (as in the notebooks): train several models, take mean/std
ens = np.array([vd.vd_trainer(batch_size=32, epochs=2, mc=False)[0] for _ in range(2)])
assert ens.mean(axis=0).shape == (40, n_out) and ens.std(axis=0).mean() > 0

# wider LCLS-II MBI network and the scikit-learn MLP baseline
vd.vd_trainer(batch_size=32, epochs=2, mbi=True)
vd.vd_trainer_MLP()
vd.plot_hist("mean_squared_error")

print("SMOKE TEST PASSED")
