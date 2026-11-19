from pathlib import Path

import kagglehub


DATASET_HANDLE: str = "anlgrbz/student-demographics-online-education-dataoulad"
DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data" 


def download_data(output_dir: Path = DATA_DIR) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    path: str = kagglehub.dataset_download(DATASET_HANDLE, output_dir=str(output_dir))
    return path


if __name__ == "__main__":
    path: str = download_data()
    print("Path to dataset files:", path)
