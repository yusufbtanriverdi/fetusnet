import argparse
import ast
import os

import pandas as pd
import yaml

# Values of the 'set' column mapped to subset names.
SET_NAMES = {0: 'train', 1: 'val', 2: 'test'}


def read_config(config_path):
    """Read the yaml config into a dictionary."""
    with open(config_path, 'r') as f:
        return load_yaml_text(f.read())


def load_yaml_text(text):
    """Helper for read_config: parse yaml text, an empty file gives an empty dictionary."""
    return yaml.safe_load(text) or {}


def parse_visibles_cell(value):
    """
    Helper for parse_visibles_column: turn one visibles cell into a list of landmark names.

    A list saved to CSV is read back as text such as "['prn', 'enL']", so strings are parsed.
    """
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, str):
        return list(ast.literal_eval(value))
    raise TypeError(f"Unsupported visibles value: {value!r}")


def parse_visibles_column(scans_df):
    """Parse the whole visibles column into a list of lists, one list per scan."""
    return [parse_visibles_cell(value) for value in scans_df['visibles']]


def compute_rate(n_visible, n_scans):
    """Helper for count_visible_rate: fraction of scans, NaN for an empty subset."""
    return n_visible / n_scans if n_scans > 0 else float('nan')


def count_visible_rate(scans_df, lmks, visibles_lists):
    """
    Count in how many scans each landmark is visible, per subset (train, val, test).

    Args:
        scans_df (pd.DataFrame): Dataframe with a 'set' column.
        lmks (list): Landmark names, in the order of the config.
        visibles_lists (list): Parsed visibles, one list per row of scans_df.

    Returns:
        pd.DataFrame: One row per subset and landmark, with counts and rate.
    """
    rows = []
    for set_value, set_name in SET_NAMES.items():
        in_set = (scans_df['set'] == set_value).to_numpy()
        n_scans = int(in_set.sum())
        for lmk_index, lmk in enumerate(lmks):
            n_visible = sum(1 for vis, flag in zip(visibles_lists, in_set) if flag and lmk in vis)
            rows.append({
                'subset': set_name,
                'lmk_index': lmk_index,
                'landmark': lmk,
                'n_scans': n_scans,
                'n_visible': n_visible,
                'visible_rate': compute_rate(n_visible, n_scans),
            })
    return pd.DataFrame(rows)


def loader_says_visible(raw_value, lmk):
    """
    Helper for count_loader_mismatches: the test used in MyDataset, `lmk in visibles`.

    On a string this is a substring test, so 'n' is found inside 'prn', 'sn', 'enL' and 'enR'.
    """
    return lmk in raw_value


def count_loader_mismatches(scans_df, lmks, visibles_lists):
    """
    Count scans where the loader test (`lmk in visibles` on the raw cell) differs from the parsed list.

    Returns:
        pd.DataFrame: One row per landmark with the number of disagreeing scans.
    """
    rows = []
    for lmk in lmks:
        n_mismatch = sum(
            1 for raw, parsed in zip(scans_df['visibles'], visibles_lists)
            if loader_says_visible(raw, lmk) != (lmk in parsed)
        )
        rows.append({'landmark': lmk, 'n_mismatch': n_mismatch})
    return pd.DataFrame(rows)


def parse_arguments():
    """Command line arguments of the script."""
    parser = argparse.ArgumentParser(description='Visible rate per landmark in train, val and test.')
    parser.add_argument('--config', default='config/default.yaml', help='Config with ds.* and lmks.')
    parser.add_argument('--dataframe', default=None, help='CSV path. Default: built from ds.sys, ds.root, ds.dataframe.')
    parser.add_argument('--output_dir', default='assets/', help='Where the two CSV files are written.')
    return parser.parse_args()


def main():
    """Write visible_rate_per_landmark.csv and loader_visibles_mismatch.csv."""
    args = parse_arguments()
    config = read_config(args.config)
    lmks = config['lmks']
    dataframe_path = args.dataframe or os.path.join(
        config['ds']['sys'], config['ds']['root'], config['ds']['dataframe'] + '.csv'
    )
    scans_df = pd.read_csv(dataframe_path)
    visibles_lists = parse_visibles_column(scans_df)

    # Visible rate per landmark and subset, from the parsed lists.
    rate_df = count_visible_rate(scans_df, lmks, visibles_lists)
    # Disagreement with the substring test used by the loader.
    mismatch_df = count_loader_mismatches(scans_df, lmks, visibles_lists)

    os.makedirs(args.output_dir, exist_ok=True)
    rate_df.to_csv(os.path.join(args.output_dir, 'visible_rate_per_landmark.csv'), index=False)
    mismatch_df.to_csv(os.path.join(args.output_dir, 'loader_visibles_mismatch.csv'), index=False)
    print(rate_df.pivot(index='landmark', columns='subset', values='visible_rate').reindex(lmks))
    print(mismatch_df)


if __name__ == '__main__':
    main()
