from decode_comparison.utils import load_configs
import os
import shutil

def clear_folders(preprocess = True):
    """
        It clears folders before running a new experiment, to avoid confusion with the results of the previous experiment. It will clear (1) the models, (2) the figures, (3) the 'results' file, and (4) the processed data.
        - preprocess: If True, it will also clear the processed data folder. This is useful if you want to re-run the pre-processing step and store new processed datasets.
    """
    configs = load_configs()
    folders_to_clear = [configs.folders.logs, configs.folders.models, configs.folders.figures, configs.folders.results, configs.folders.optimisations] if not preprocess else [configs.folders.models, configs.folders.figures, configs.folders.results, configs.folders.data, configs.folders.logs, configs.folders.optimisations]

    # Clearing the contents of the target folders
    for folder in folders_to_clear:
        for filename in os.listdir(folder):
            if filename == ".gitkeep" or filename == "all_summary_stats.tsv" or filename == "filtered_datasets.yaml":
                continue
            file_path = os.path.join(folder, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f'Failed to delete {file_path}. Reason: {e}')


if __name__ == '__main__':
    clear_folders(preprocess = False)
