#!/usr/bin/env python3

"""Recalculating Imputation Metrics"""

import json
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import numpy as np
from sklearn import metrics as skmetrics
from sklearn import show_versions


def parse_arguments():
    """
    Parse Command Line Arguments
    """
    parser = ArgumentParser(
        description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("datafiles", nargs="+", type=Path)
    return parser.parse_args()


def main():
    """
    The Main Function
    """
    args = parse_arguments()

    show_versions()
    print()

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
    for datafile in args.datafiles:

        # Loading Test Samples

        dataset = np.load(datafile)
        if "imputed" in dataset:
            X_imputed = dataset["imputed"]
        else:
            continue

        ds = np.load(datafile.with_stem(datafile.stem.rsplit("_", maxsplit=2)[0]))
        if ("samples" in ds) and ("missing" in ds):
            X         = ds["samples"]
            X_missing = ds["missing"]
        else:
            continue

        print("Samples:", X.shape, X.dtype)
        print("Missing:", X_missing.shape, X_missing.dtype)
        print("Imputed:", X_imputed.shape, X_imputed.dtype, "\n")

        # Recomputing the Metrics

        mask = np.isnan(X_missing)
        try:
            result = {
                metric.__name__:
                    metric(X[mask], X_imputed[mask]) for metric in metrics }
        except BaseException:
            continue
        print("Metrics:", json.dumps(result, indent=2, sort_keys=True), "\n")

        # Saving the Result

        filename = datafile.with_name(f"{datafile.stem}_metrics_rc.json")
        with filename.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, sort_keys=True)
            print("Metrics File:", filename, "\n")


if __name__ == "__main__":

    main()
