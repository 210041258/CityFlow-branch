import os
from urllib.request import urlretrieve
from urllib.parse import urljoin

FILES = ["replay.txt", "roadnet.json"]
REPO_URL = (
    "https://raw.githubusercontent.com/"
    "cityflow-project/data/master/frontend/replay/"
)
DOWNLOAD_FOLDER = "replay"


def download_files() -> None:
    os.makedirs(DOWNLOAD_FOLDER, exist_ok=True)
    print(f"make {DOWNLOAD_FOLDER} folder, done!")

    for file_name in FILES:
        destination = os.path.join(DOWNLOAD_FOLDER, file_name)

        if os.path.isfile(destination):
            print(f"{file_name} found.")
            continue

        print(
            f"retrieving {file_name} "
            "from cityflow-project/data/frontend/replay"
        )
        urlretrieve(urljoin(REPO_URL, file_name), destination)
        print("done!")


if __name__ == "__main__":
    download_files()
