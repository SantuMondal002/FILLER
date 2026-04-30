#!/usr/bin/env python3

"""Comparing Different Imputation Methods using scikit-learn and HyperImpute"""

import json
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import numpy as np
import torch
from hyperimpute.plugins.imputers import Imputers
from sklearn.impute import KNNImputer
from sklearn import metrics as skmetrics
from sklearn import show_versions


def run_comparison(datafile, datainfo, *, seed=None, **kwargs):
    """
    Comparison of Various Imputation Methods
    """
    imputers = Imputers()
    methods = {
        "KNNimpute": KNNImputer(keep_empty_features=True),
        "GAIN"     : imputers.get("gain"),
        "MIWAE"    : imputers.get("miwae", random_state=seed),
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
    # Loading Training and Test Samples

    ds_train = np.load(datainfo["train_data"], allow_pickle=True)
    X_train  = ds_train["samples"]
    y_train  = ds_train["targets"]

    print("Training Data File:", datainfo["train_data"], "\n")
    print("Samples:", X_train.shape, X_train.dtype)
    print("Targets:", y_train.shape, y_train.dtype, "\n")

    dataset        = np.load(datafile, allow_pickle=True)
    X_test         = dataset["samples"]
    y_test         = dataset["targets"]
    X_test_missing = dataset["missing"]

    ds_test = np.load(datainfo["test_data"], allow_pickle=True)
    assert np.array_equal(X_test, ds_test["samples"])
    assert np.array_equal(y_test, ds_test["targets"])

    print("Test Data File:", datafile, "\n")
    print("Samples:", X_test.shape, X_test.dtype)
    print("Targets:", y_test.shape, y_test.dtype)
    print("Missing:", X_test_missing.shape, X_test_missing.dtype, "\n")

    rng = np.random.default_rng(seed=seed)
    idx = rng.permutation(X_train.shape[0] + X_test.shape[0])

    X         = np.concatenate((X_train, X_test))[idx]
    y         = np.concatenate((y_train, y_test))[idx]
    X_missing = np.concatenate((X_train, X_test_missing))[idx]

    for imputer_name, imputer in methods.items():

        print(imputer_name, "\n")

        # Imputing Missing Values in the Test Data

        if imputer_name == "KNNimpute":
            X_imputed = (imputer
                .fit_transform(X_missing)
                .squeeze())
        else:
            X_imputed = (imputer
                .fit_transform(X_missing)
                .to_numpy()
                .squeeze())

        # Saving the Output

        outputdir = datafile.parent.joinpath("cmp")
        outputdir.mkdir(parents=True, exist_ok=True)
        filename = outputdir / f"{datafile.stem}_{imputer_name}_{seed}.npz"
        np.savez_compressed(filename, samples=X, targets=y, imputed=X_imputed)
        print(f"Output File: {filename}\n")

        # Calculating the Metrics

        mask = np.isnan(X_missing)
        try:
            result = {
                metric.__name__:
                    metric(X[mask], X_imputed[mask]) for metric in metrics }
        except BaseException:
            continue
        print("Recomputed Metrics:", json.dumps(result, indent=2, sort_keys=True))

        # Saving the Result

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
    with Path("src/datadict.json").open(encoding="utf-8") as file:
        datadict = json.load(file)

    args = parse_arguments()

    show_versions()
    print()

    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    for datafile in args.datafiles:

        # Searching for Dataset Information

        datainfo = next(
            datadict[dataname] for dataname in sorted(datadict, key=len, reverse=True)
                if datafile.stem.startswith(dataname))

        run_comparison(datafile, datainfo, seed=args.seed)


if __name__ == "__main__":

    main()
