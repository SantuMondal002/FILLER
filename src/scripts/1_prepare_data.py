#!/usr/bin/env python3

"""Preparing Test Samples for Imputation"""

import json
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import numpy as np

from utils import get_missing_data


def parse_arguments(**kwargs):
    """
    Parse Command Line Arguments
    """
    parser = ArgumentParser(
        description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=kwargs["datadict"].keys())
    parser.add_argument(
        "--strategy", default="random", choices=("random", "block", "grid"))
    parser.add_argument("--missing_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    """
    The Main Function
    """
    with Path("src/datadict.json").open(encoding="utf-8") as file:
        datadict = json.load(file)
    args = parse_arguments(datadict=datadict)

    dataname = args.dataset
    datainfo = datadict[dataname]
    datapath = Path(datainfo["test_data"])

    # Loading the entire Test Dataset

    # from Code.Scripts import Datasets

    # X_test, y_test = Datasets.LoadData(
    #     ("Mnist" if dataname == "MNIST" else "FMnist"), DType="test",
    # )
    # print(dataname, "Total Test Samples:", X_test.shape, X_test.dtype)
    # print(dataname, "Total Test Targets:", y_test.shape, y_test.dtype, "\n")

    # datapath = Path("Data", dataname, f"{dataname}_test.npz")
    # np.savez_compressed(datapath, samples=X_test, targets=y_test)

    dataset = np.load(datapath, allow_pickle=True)
    X_test  = dataset["samples"]
    y_test  = dataset["targets"]

    print("Loaded Data File:", datapath, "\n")
    print(dataname, "Test Samples:", X_test.shape, X_test.dtype)
    print(dataname, "Test Targets:", y_test.shape, y_test.dtype, "\n")

    # Generating Missing Data

    X_test_missing = get_missing_data(
        X_test.reshape(-1, *datainfo["image_shape"])
            if datainfo["data_type"] == "image" else X_test,
        strategy=args.strategy, missing_ratio=args.missing_ratio, seed=args.seed,
    )
    print("Missing Data:", X_test_missing.shape, X_test_missing.dtype, "\n")
    arrays = {
        "samples": X_test,
        "targets": y_test,
        "missing": X_test_missing.reshape(X_test.shape),
    }
    print("Samples:", arrays["samples"].shape, arrays["samples"].dtype)
    print("Targets:", arrays["targets"].shape, arrays["targets"].dtype)
    print("Missing:", arrays["missing"].shape, arrays["missing"].dtype, "\n")

    # Saving the Output

    outputdir = datapath.parent.joinpath(args.strategy, str(args.missing_ratio))
    outputdir.mkdir(parents=True, exist_ok=True)
    filename = (
        outputdir / f"{dataname}_{args.strategy}_{args.missing_ratio}_{args.seed}.npz"
    )
    np.savez_compressed(filename, **arrays)
    print("Output File:", filename, "\n")


if __name__ == "__main__":

    main()
