#!/usr/bin/env python3

"""Imputing Test Datasets using G-NeuroDAVIS"""

import json
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from functools import partial
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn import metrics as skmetrics

from imputation import Imputer


def parse_arguments():
    """
    Parse Command Line Arguments
    """
    parser = ArgumentParser(
        description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("datafiles", nargs="+", type=Path)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_iters", type=int, default=25)
    parser.add_argument("--num_points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    """
    The Main Function
    """
    with Path("src/datadict.json").open(encoding="utf-8") as file:
        datadict = json.load(file)

    args = parse_arguments()

    keras.utils.set_random_seed(args.seed)
    print()
    print("TensorFlow:", tf.__version__, "Keras:", keras.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"), "\n")

    metrics = (
        # skmetrics.d2_absolute_error_score,
        # skmetrics.explained_variance_score,
        # skmetrics.mean_absolute_error,
        # skmetrics.mean_absolute_percentage_error,
        # skmetrics.mean_squared_error,
        # skmetrics.median_absolute_error,
        skmetrics.r2_score,
        skmetrics.root_mean_squared_error,
    )
    for datafile in args.datafiles:

        # Searching for Dataset Information

        datainfo = next(
            datadict[dataname] for dataname in sorted(datadict, key=len, reverse=True)
                if datafile.stem.startswith(dataname))

        # Loading Test Samples

        dataset   = np.load(datafile, allow_pickle=True)
        X         = dataset["samples"]
        y         = dataset["targets"]
        X_missing = dataset["missing"]

        print("Loaded Data File:", datafile, "\n")
        print("Samples:", X.shape, X.dtype)
        print("Targets:", y.shape, y.dtype)
        print("Missing:", X_missing.shape, X_missing.dtype, "\n")

        # Loading VAE Decoder and Embeddings

        print()
        decoder = keras.models.load_model(datainfo["decoder_path_VAE"])
        decoder.summary()
        print()

        embeddings = pd.read_csv(
            datainfo["embedding_path_VAE"], index_col=0, header=0)
        print("Embeddings:", embeddings.shape, "\n")

        # Imputing Missing Values in the Test Data

        imputer = Imputer(
            decoder, embeddings, batch_size=args.batch_size,
            num_iters=args.num_iters, num_points=args.num_points, seed=args.seed,
        )
        X_imputed = keras.ops.vectorized_map(imputer.impute, X_missing)

        # X_imputed = tf.concat([imputer.impute(x) for x in X_missing], axis=0)

        print("Result:", X_imputed.shape, X_imputed.dtype, "\n")

        # Saving the Output

        outputdir = datafile.parent.joinpath("new")
        outputdir.mkdir(parents=True, exist_ok=True)
        filename = outputdir / f"{datafile.stem}_VAE_{args.seed}.npz"
        np.savez_compressed(filename, samples=X, targets=y, imputed=X_imputed.numpy())
        print("Output File:", filename, "\n")

        # Calculating the Metrics

        mask = np.isnan(X_missing)
        result = {
            metric.__name__: metric(X[mask], X_imputed[mask]) for metric in metrics}
        print("Metrics:", json.dumps(result, indent=2, sort_keys=True), "\n")

        # Saving the Result

        jsonfile = outputdir / f"{filename.stem}_metrics_rc.json"
        with jsonfile.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, sort_keys=True)
            print("Metrics File:", jsonfile, "\n")

        keras.backend.clear_session()


if __name__ == "__main__":

    main()
