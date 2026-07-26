"""Export the bundled scikit-learn digits dataset to data/digits.npz.

Run once with a scikit-learn-only interpreter. The image-modality audit
(run_image_extension.py) then loads this .npz with numpy alone, because importing
scikit-learn in the same process as torch aborts on this Windows/conda stack.
"""
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

d = load_digits()
out = Path(__file__).resolve().parents[1] / "data" / "digits.npz"
np.savez(out, X=d.images.astype("float32"), y=d.target.astype("int64"))
print("wrote", out, "images", d.images.shape, "classes", len(set(d.target.tolist())))
