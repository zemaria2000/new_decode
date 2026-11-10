"""
    Generic script to clear all wanted folders - models, results, etc.
"""

import argparse
import shutil
from pathlib import Path


def clear_folders(folders, apply = False):

    for folder in folders:

        # skipping some protected folders
        if folder in ['datasets', 'scripts', 'notebooks', 'src']:
            print(f"Skipped protected folder: {folder}")
            continue

        path = Path(folder).expanduser()

        if path.is_symlink():
            print(f"Skipped symbolic link: {path}")
            continue
        if not path.is_dir():
            print(f"Skipped missing folder or non-directory: {path}")
            continue

        path = path.resolve()
        if path.name in {'datasets', 'scripts', 'notebooks', 'src'}:
            print(f"Skipped protected folder: {path}")
            continue

        if path in {Path(path.anchor), Path.home().resolve(), Path.cwd().resolve()}:
            print(f"Skipped protected folder: {path}")
            continue

        for item in path.iterdir():

            # skipping some protected files
            if item.name in ['.gitignore', '.gitkeep', 'final_datasets.yaml', 'final_datasets_name_mapping.yaml', 'all_summary_stats.tsv', 'require_encoding.yaml', 'failed_datasets.yaml']:
                print(f"Skipped protected file: {item}")
                continue

            if not apply:
                print(f"Would delete: {item}")
                continue

            try:
                if item.is_symlink() or not item.is_dir():
                    item.unlink()
                else:
                    shutil.rmtree(item)
                print(f"Deleted: {item}")
            except OSError as exc:
                print(f"Failed: {item}: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Clear folder contents.")
    parser.add_argument("folders", nargs = "+", help = "Folders whose contents to clear.")
    parser.add_argument("--apply", action = "store_true", help = "Perform deletion.")
    args = parser.parse_args()
    clear_folders(args.folders, apply = args.apply)