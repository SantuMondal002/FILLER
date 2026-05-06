#!/usr/bin/env python3

"""Downstream Analysis for Imputation"""

import json, pickle
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skmetrics
from sklearn import show_versions
from sklearn.model_selection import train_test_split

BASEPATH = "./"

with (BASEPATH / Path("src/datadict.json")).open(encoding="utf-8") as file:
    datadict = json.load(file)


def get_X_y(dataset_file, seed=0):

    datainfo = next(
    datadict[dataname] for dataname in sorted(datadict, key=len, reverse=True)
        if dataset_file.stem.startswith(dataname))

    ds_train = np.load(
        BASEPATH / Path(datainfo["train_data"]), allow_pickle=True)
    X_train = ds_train["samples"]
    y_train = ds_train["targets"]

    ds_test = np.load(
        BASEPATH / Path(datainfo["test_data"]), allow_pickle=True)
    X_test = ds_test["samples"]
    y_test = ds_test["targets"]

    if ("train" in dataset_file.stem) or ("test" in dataset_file.stem):
        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_test" : X_test,
            "y_test" : y_test,
        }

    rng = np.random.default_rng(seed=seed)
    idx = rng.permutation(X_train.shape[0] + X_test.shape[0])
    inv = idx.argsort()

    X_orig = np.concatenate((X_train, X_test))
    y_orig = np.concatenate((y_train, y_test))

    X = X_orig[idx]
    y = y_orig[idx]

    assert X_orig.shape == X[inv].shape
    assert y_orig.shape == y[inv].shape

    assert np.array_equal(X_orig, X[inv])
    assert np.array_equal(y_orig, y[inv])

    ds = np.load(dataset_file, allow_pickle=True)

    if "missing" in ds:
        not_recompared = (X_test.shape == ds["missing"].shape)
    elif "imputed" in ds:
        not_recompared = (X_test.shape == ds["imputed"].shape)

    if not_recompared:
        if ("samples" in ds) and ("targets" in ds):
            assert X_test.shape == ds["samples"].shape
            assert y_test.shape == ds["targets"].shape
            assert np.array_equal(X_test, ds["samples"])
            assert np.array_equal(y_test, ds["targets"])
        if "missing" in ds:
            assert ds["missing"].shape == X_test.shape
            X_test_missing = ds["missing"]
            X_missing = np.concatenate((X_train, X_test_missing))[idx]
        elif "imputed" in ds:
            assert ds["imputed"].shape == X_test.shape
            X_test_imputed = ds["imputed"]
            X_imputed = np.concatenate((X_train, X_test_imputed))[idx]
    else:
        if "samples" in ds:
            assert ds["samples"].shape == X.shape
            assert ds["targets"].shape == y.shape
        if "missing" in ds:
            assert ds["missing"].shape == X.shape
            X_missing = ds["missing"]
            X_orig_missing = ds["missing"][inv]
            y_orig_missing = ds["targets"][inv]
            assert X_train.shape == X_orig_missing[:X_train.shape[0]].shape
            if not np.array_equal(X_train, X_orig_missing[:X_train.shape[0]]):
                print(np.square(X_train - X_orig_missing[:X_train.shape[0]]).mean())
            X_test_missing = X_orig_missing[X_train.shape[0]:]
            assert X_test.shape == X_test_missing.shape
        elif "imputed" in ds:
            assert ds["imputed"].shape == X.shape
            X_imputed = ds["imputed"]
            X_orig_imputed = ds["imputed"][inv]
            y_orig_imputed = ds["targets"][inv]
            assert X_train.shape == X_orig_imputed[:X_train.shape[0]].shape
            if not np.array_equal(X_train, X_orig_imputed[:X_train.shape[0]]):
                print(
                    dataset_file.name,
                    np.square(X_train - X_orig_imputed[:X_train.shape[0]]).mean())
            X_test_imputed = X_orig_imputed[X_train.shape[0]:]
            assert X_test.shape == X_test_imputed.shape
            if np.isnan(X_test_imputed).sum() != 0:
                print(
                    dataset_file.name,
                    np.isnan(X_test_imputed).sum() / X_test_imputed.size,
                    np.isnan(X_imputed).sum() / X_imputed.size)
    outdict = {
        "X"      : X,
        "y"      : y,
        "indices": idx,
        "inverse": inv,
        "X_train": X_train,
        "y_train": y_train,
        "X_test" : X_test,
        "y_test" : y_test,
    }
    if "missing" in ds:
        outdict |= { "X_missing": X_missing, "X_test_missing": X_test_missing }
    elif "imputed" in ds:
        outdict |= { "X_imputed": X_imputed, "X_test_imputed": X_test_imputed }

    return outdict


def run_classification(
    X_train, y_train, X_test, y_test, *, stratify=None, seed=None, **kwargs,
):
    """
    Classification for Downstream Analysis
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    classifiers = {
        # "GaussianNB"            : GaussianNB(),
        "KNeighborsClassifier"  : KNeighborsClassifier(n_jobs=-1),
        "MLPClassifier"         : MLPClassifier(random_state=seed),
        "RandomForestClassifier": RandomForestClassifier(n_jobs=-1, random_state=seed),
        "SVC"                   : SVC(random_state=seed),
    }
    metrics = {
        "accuracy_score"          : skmetrics.accuracy_score,
        # "balanced_accuracy_score" : skmetrics.balanced_accuracy_score,
        # "cohen_kappa_score"       : skmetrics.cohen_kappa_score,
        "f1_score_weighted"       : partial(skmetrics.f1_score, average="weighted"),
        # "jaccard_score_weighted"  : partial(skmetrics.jaccard_score, average="weighted"),
        # "matthews_corrcoef"       : skmetrics.matthews_corrcoef,
        "precision_score_weighted": partial(skmetrics.precision_score, average="weighted"),
        "recall_score_weighted"   : partial(skmetrics.recall_score, average="weighted"),
    }
    result = {}
    for classifier_name, classifier in classifiers.items():
        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test)
        result[classifier_name] = {
            metric_name: metric(y_test, y_pred)
                for metric_name, metric in metrics.items()}
    return result


def run_clustering(
    X_train, y_train, X_test, y_test, *, seed=None, **kwargs,
):
    """
    Clustering for Downstream Analysis
    """
    from sklearn.cluster import AgglomerativeClustering, Birch, KMeans

    c = len(np.unique(y_test))

    if y_test.dtype == np.object_:

        from sklearn.preprocessing import LabelEncoder

        y_test = LabelEncoder().fit_transform(y_test)

    clusterers = {
        "AgglomerativeClustering": AgglomerativeClustering(n_clusters=c),
        "Birch"                  : Birch(n_clusters=c),
        "KMeans"                 : KMeans(n_clusters=c, random_state=seed),
    }
    metrics = {
        "adjusted_mutual_info_score"  : skmetrics.adjusted_mutual_info_score,
        "adjusted_rand_score"         : skmetrics.adjusted_rand_score,
        "completeness_score"          : skmetrics.completeness_score,
        "fowlkes_mallows_score"       : skmetrics.fowlkes_mallows_score,
        "homogeneity_score"           : skmetrics.homogeneity_score,
        "normalized_mutual_info_score": skmetrics.normalized_mutual_info_score,
        "v_measure_score"             : skmetrics.v_measure_score,
    }
    more_metrics = {
        "calinski_harabasz_score": skmetrics.calinski_harabasz_score,
        "davies_bouldin_score"   : skmetrics.davies_bouldin_score,
        "silhouette_score"       : skmetrics.silhouette_score,
    }
    result = {}
    for clusterer_name, clusterer in clusterers.items():
        clusterer.fit(X_test)
        y_pred = clusterer.labels_ # clusterer.predict(X_test)
        result[clusterer_name] = {
            metric_name: metric(y_test, y_pred)
                for metric_name, metric in metrics.items()}
        result[clusterer_name] |= {
            metric_name: metric(X_test, y_pred)
                for metric_name, metric in more_metrics.items()}
    return result


def parse_arguments():
    """
    Parse Command Line Arguments
    """
    parser = ArgumentParser(
        description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("classification", "clustering"))
    parser.add_argument("datafiles", nargs="+", type=Path)
    parser.add_argument("--no-stratify", action="store_false", dest="stratify")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    """
    The Main Function
    """
    args = parse_arguments()

    show_versions()
    print()

    if args.task == "classification":
        run_downstream = run_classification
    elif args.task == "clustering":
        run_downstream = run_clustering
    else:
        raise KeyError("Unsupported Downstream Task!")

    for datafile in args.datafiles:

        # Loading Test Samples

        datainfo = get_X_y(datafile, seed=args.seed)
        X_train  = datainfo["X_train"]
        y_train  = datainfo["y_train"]
        X_test   = datainfo["X_test"]
        y_test   = datainfo["y_test"]

        if ("train" in datafile.stem) or ("test" in datafile.stem):
            X_test_imputed = X_test
        else:
            X_test_imputed = datainfo["X_test_imputed"]

        print("Loaded Data File:", datafile, "\n")
        print("Training Samples:", X_train.shape, X_train.dtype)
        print("Training Targets:", y_train.shape, y_train.dtype)
        print("Test Samples:", X_test.shape, X_test.dtype)
        print("Test Targets:", y_test.shape, y_test.dtype)
        print("Imputed Samples:", X_test_imputed.shape, X_test_imputed.dtype)
        print()

        # Running Downstream Task

        result = run_downstream(
            X_train, y_train, X_test_imputed, y_test,
            stratify=(y_test if args.stratify else None), seed=args.seed,
        )

        # Saving the Output

        df = pd.DataFrame(result)
        print(df, "\n")
        csvfile = datafile.with_name(f"{datafile.stem}_{args.task}_new.csv")
        df.to_csv(csvfile)
        print("Output File:", csvfile, "\n")


if __name__ == "__main__":

    main()
