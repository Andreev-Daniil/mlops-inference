import argparse
import json
import os
import shutil
import time
import urllib.request

MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://huggingface.co/onnx-community/Timestral-5M-ONNX/resolve/main/onnx/model.onnx",
)


def download(url: str, dest: str, attempts: int = 3) -> bool:
    for i in range(1, attempts + 1):
        try:
            print(f"downloading {url} (attempt {i})")
            with urllib.request.urlopen(url, timeout=60) as resp, open(dest + ".part", "wb") as f:
                shutil.copyfileobj(resp, f)
            os.replace(dest + ".part", dest)
            return True
        except Exception as exc:
            print(f"attempt {i} failed: {exc}")
            time.sleep(2 * i)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="/app/artifacts")
    parser.add_argument("--dest", default="/data")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    dest = os.path.join(args.dest, "model.onnx")

    if download(MODEL_URL, dest):
        origin = MODEL_URL
    else:
        print("download failed, falling back to the copy baked into the image")
        shutil.copy2(os.path.join(args.src, "model.onnx"), dest)
        origin = "image-baked fallback"

    info = {
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "origin": origin,
        "size_bytes": os.path.getsize(dest),
    }
    with open(os.path.join(args.dest, "download_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f)
    print(f"model ready at {dest} ({info['size_bytes']} bytes, origin: {origin})")


if __name__ == "__main__":
    main()
