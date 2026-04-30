#!/usr/bin/env python3

"""Consolidate All Metrics from JSON Files into a CSV File"""

import json
import re
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import pandas as pd


def parse_arguments():
    """
    Parse Command Line Arguments
    """
    parser = ArgumentParser(
        description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("jsonfiles", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, default="result.csv")
    return parser.parse_args()


def main():
    """
    The Main Function
    """
    args = parse_arguments()

    pattern = re.compile(
        r"""
        ^
        (.+)                  # Dataset
        _
        ([^_]+)               # Missingness Strategy
        _
        ([^_]+)               # Missingness Ratio
        _
        ([^_]+)               # Missingness Seed
        _
        [a-zA-Z]+
        _
        ([^_]+)               # Imputation Seed
        _
        metrics(_[a-zA-Z]+)?
        $
        """, re.VERBOSE)

    rows = []
    for jsonfile in args.jsonfiles:
        if not jsonfile.exists():
            continue
        match = pattern.fullmatch(jsonfile.stem)
        if match is not None:
            fileinfo = {
                "Dataset"             : match[1],
                "Missingness Strategy": match[2],
                "Missingness Ratio"   : match[3],
                "Missingness Seed"    : match[4],
                "Imputation Seed"     : match[5],
            }
        else:
            continue

        print(jsonfile)
        with jsonfile.open(encoding="utf-8") as file:
            jsondict = json.load(file)
        rows.append({ "File Name": jsonfile.name, **fileinfo, **jsondict })

    # Saving the Output

    df = pd.DataFrame(rows)
    df.sort_values("File Name", inplace=True)
    df.to_csv(args.output, index=False)


if __name__ == "__main__":

    main()
