#!/usr/bin/env python3

"""Comparing Different Imputation Methods using HyperImpute"""

import json
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import numpy as np
import torch
from hyperimpute.plugins.imputers import Imputers
from sklearn import metrics as skmetrics
from sklearn import show_versions


def run_comparison(datafile, *, seed=None, **kwargs):
    """
    Comparison of Various Imputation Methods
    """
    imputers = Imputers()
    methods = {

        # "HIhi_simple"   : imputers.get("hyperimpute", optimizer="simple", random_state=seed),
        # "HIhi_hyperband": imputers.get("hyperimpute", optimizer="hyperband", random_state=seed),
        # "HIhi_bayesian" : imputers.get("hyperimpute", optimizer="bayesian", random_state=seed),
        # "HImean"        : imputers.get("mean"),
        # "HImedian"      : imputers.get("median"),
        # "HImostfrequent": imputers.get("most_frequent"),
        # "HImissforest"  : imputers.get("missforest", random_state=seed),
        # "HIice"         : imputers.get("ice", random_state=seed),
        # "HImice"        : imputers.get("mice", random_state=seed),
        # "HIsoftimpute"  : imputers.get("softimpute"),
        # "HIem"          : imputers.get("EM"),
        # "HIsinkhorn"    : imputers.get("sinkhorn"),
        # "HImiracle"     : imputers.get("miracle", random_state=seed),

        "HIgain"        : imputers.get("gain"),
        "HImiwae"       : imputers.get("miwae", random_state=seed),
    }
    metrics = (
        skmetrics.d2_absolute_error_score,
        skmetrics.explained_variance_score,
        skmetrics.mean_absolute_error,
        skmetrics.mean_absolute_percentage_error,
        skmetrics.mean_squared_error,
        skmetrics.median_absolute_error,
        skmetrics.r2_score,
        skmetrics.root_mean_squared_error,
    )
    # Loading Test Samples

    dataset   = np.load(datafile, allow_pickle=True)
    X         = dataset["samples"]
    y         = dataset["targets"]
    X_missing = dataset["missing"]

    print("Loaded Data File:", datafile, "\n")
    print("Samples:", X.shape, X.dtype)
    print("Targets:", y.shape, y.dtype)
    print("Missing:", X_missing.shape, X_missing.dtype, "\n")

    for imputer_name, imputer in methods.items():

        print(imputer_name, "\n")

        # Imputing Missing Values in the Test Data

        X_imputed = (imputer
            .fit_transform(X_missing)
            .to_numpy()
            .squeeze())

        # Saving the Output

        outputdir = datafile.parent.joinpath("comparison")
        outputdir.mkdir(parents=True, exist_ok=True)
        filename = outputdir / f"{datafile.stem}_{imputer_name}_{seed}.npz"
        np.savez_compressed(filename, samples=X, targets=y, imputed=X_imputed)
        print(f"Output File: {filename}.npz\n")

        # Calculating the Metrics

        result = { metric.__name__: metric(X, X_imputed) for metric in metrics }
        print("Metrics:", json.dumps(result, indent=2, sort_keys=True))

        # Saving the Result

        jsonfile = outputdir / f"{filename.stem}_metrics.json"
        with jsonfile.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, sort_keys=True)
            print("Metrics File:", jsonfile, "\n")

        # Recomputed the Metrics

        mask = np.isnan(X_missing)
        try:
            result = {
                metric.__name__:
                    metric(X[mask], X_imputed[mask]) for metric in metrics }
        except BaseException:
            continue
        print("Recomputed Metrics:", json.dumps(result, indent=2, sort_keys=True))

        # Saving the Recomputed Result

        jsonfile = outputdir / f"{filename.stem}_metrics_rc.json"
        with jsonfile.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, sort_keys=True)
            print("Metrics File:", jsonfile, "\n")

        torch.cuda.empty_cache()


def parse_arguments():
    """
    Parse Command Line Arguments
    """
    parser = ArgumentParser(
        description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("datafiles", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    """
    The Main Function
    """
    args = parse_arguments()

    show_versions()
    print()

    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""


    for datafile in args.datafiles:
        run_comparison(datafile, seed=args.seed)


if __name__ == "__main__":

    main()
