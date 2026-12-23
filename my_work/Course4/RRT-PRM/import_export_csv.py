import pandas as pd


def import_csv(file_path):
    """
    Imports a CSV file and returns a pandas DataFrame.

    Parameters:
    file_path (str): The path to the CSV file.

    Returns:
    pd.DataFrame: A DataFrame containing the data from the CSV file.
    """
    try:
        df = pd.read_csv(file_path, header=None, comment='#').to_numpy()
        return df
    except Exception as e:
        print(f"Error importing CSV file {file_path}: {e}")
        raise Exception(f"Error importing CSV file {file_path}: {e}")


def export_csv(data, file_path):
    """
    Exports data to a CSV file.

    Parameters:
    data (np.ndarray): The data to export.
    file_path (str): The path to the output CSV file.
    """
    try:
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False, header=False)
        print(f"Data exported successfully to {file_path}")
    except Exception as e:
        print(f"Error exporting CSV file: {e}")
