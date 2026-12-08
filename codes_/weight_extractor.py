import numpy as np
import keras
from opt import DendriticCoupling
import h5py

def main():
    S = 512
    D = 32
    lambdas = ["05", "1", "15", "2", "25"]
    fracs = ["10", "20", "30", "40", "50"]

    path = f"/p/project1/ebrains-0000018/bauer24/DATA_C/results_fmnist_1_layer/"

    for l in lambdas:
        for f in fracs:
            print(f"Extracting weights for l={l}, f={f}")
            subdir = f"dend_ann_local_rfs_c_frac{f}_lamp{l}/"
            for i in range(5):
                filename = f"model_sigma_0.0_trial_{i}_dends_{D}_soma_{S}.keras"
                model = keras.models.load_model(path + subdir +filename)
                model.save_weights(f"../weights/{filename}.weights.h5")
                print(f"Successfully extracted weights for l={l}, f={f}")

