"""Writes results/samples/<lang>_b<budget>_s<seed>.txt and results/data_audit.json.

Run once before any model. All models read the same files.
"""
from indicclf.runs import make_samples

if __name__ == "__main__":
    for a in make_samples():
        print(a)
