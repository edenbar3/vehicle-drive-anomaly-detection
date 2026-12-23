"""Download the real data from member 2's public Drive folder "CCD" (re-runnable).

    python scripts/download_data.py              # Parquet files + demo videos
    python scripts/download_data.py --no_videos  # Parquet files only

Layout (section 4b of the project notes, all git-ignored):

    data/videos_metadata.parquet
    data/detections/{train,val,test}_detections.parquet
    data/features/features_*.parquet, clip_summary_*.parquet
    data/videos/{Normal,Crash-1500}/<id>.mp4     (4-6 TEST clips only)
    data/nn_member3/*_vehicle_scores_lstm_v1.csv  member 3's NN scores (their Drive), converted
                                                  to data/scores/scores_{val,test}.parquet

Files that already exist are skipped. Files are fetched one by one by their
Drive id (gdown's folder download stops at 50 files). checkpoints/, downloads/,
member2_colab.ipynb and the 4,500 videos are never downloaded.

Videos: Drive only has them as two zips (Crash-1500.zip 0.8 GB, Normal.zip
6.4 GB). Google Drive serves HTTP range requests, so we open each zip
"remotely", read only its file index, and copy out just the chosen .mp4s (a
few MB in total). The clips are the ones in results/demo/clips.json if it
exists (chosen by ``python -m demo.render_clip --pick``), else 2 normal + a
day, a night and a rain/snow crash taken at random from the TEST split.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
FOLDER_URL = "https://drive.google.com/drive/folders/1AtLex6In_b8F7pIAKANHjnv51kyQReXQ"

# Drive file ids, listed from the folder on 21 Dec 2026 -> local path (relative to data/)
FILES = {
    "1G7oHLqhZnkCgPln6DxGXcwYQXH5_WNPh": "videos_metadata.parquet",
    "16wN-MrDHgIJpsxmBSL0HG3pbLcZm7TBm": "detections/train_detections.parquet",
    "1iIuAhXAed0xmpV1Sf7JAwLT3_lnj5RXa": "detections/val_detections.parquet",
    "1_EgALxrTTMEBIkpPCOzDBk5b_exaTnyD": "detections/test_detections.parquet",
    "13xdHBABYPoBWS_J1I3YSnwpf2bPeUaj9": "features/features_train.parquet",
    "15VFFi-7NpVhKmvjHM4A1B6bv1R5v3RyJ": "features/features_val.parquet",
    "1smRAyErMiNkzCf6tbJywPxRLEy8DP_K9": "features/features_test.parquet",
    "18XuWDAIWSPT9A8riCnIIHqAVrMbOOyVk": "features/clip_summary_train.parquet",
    "15u5TMRsML9bzgfIC823ZSnHH118Xydp7": "features/clip_summary_val.parquet",
    "1Veio8PhLjLzJAEAf9KUvrK-QCi39AOGo": "features/clip_summary_test.parquet",
}
# Member 3's (ale's) Drive folder "cv_projects": NN scores as CSV. Only the
# scores are fetched; the artifacts/ checkpoints (*.pt) and scalers (*.pkl) are
# NOT (not needed to score, and unpickling a file from the internet can run code).
NN_FOLDER_URL = "https://drive.google.com/drive/folders/1dzhgwIi-d8M4DY5mO7HyCWOcRURwEBcK"
NN_FILES = {
    "1dpaWUQT6Io0kvBEiGp2AKM_vo2GLl8Ci": "nn_member3/val_vehicle_scores_lstm_v1.csv",
    "1MUg63aOvH3w8q1jwwIDYrLk7JM1ZwzKF": "nn_member3/test_vehicle_scores_lstm_v1.csv",
    # k = 6 past frames -> m = 4 forecast, hidden size 64; one score per FRAME (23 Dec 2026)
    "1WVwhYZhng_oCORYsIgm6fFxhYchhAX-K": "nn_member3/train_frame_scores_lstm_k6_m4_h64.csv",
    "1rBwpZLc81WAYANeiIyslT19T75BIENLV": "nn_member3/val_frame_scores_lstm_k6_m4_h64.csv",
    "1-gIItpcuHmg7s6pVxRL-stFX8xFLaBAv": "nn_member3/test_frame_scores_lstm_k6_m4_h64.csv",
}
ZIPS = {  # top folder inside rel_path -> Drive id of the zip in videos/
    "Crash-1500": "1fmcwGhr8JT9YfLUrlcvuCZ3ychi2eyFP",
    "Normal": "11ErpWQmmV5au2JOQVxwYl3ebtuugdlan",
}
DIRECT_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"


class Blocked(RuntimeError):
    """Google refused the download (quota, permission, HTML warning page...)."""


# --------------------------------------------------------------------------- #
# Single files
# --------------------------------------------------------------------------- #
def download_file(file_id: str, dest: Path) -> bool:
    """Download one file by id. Returns False if it already existed."""
    if dest.exists() and dest.stat().st_size > 0:
        return False
    import gdown

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        out = gdown.download(id=file_id, output=str(tmp), quiet=False)
    except Exception as e:  # gdown raises several types for quota / permission problems
        raise Blocked(f"{dest.name}: {e}") from e
    if not out or not tmp.exists():
        raise Blocked(f"{dest.name}: gdown returned nothing")
    with open(tmp, "rb") as f:
        head = f.read(4)
    if (dest.suffix == ".parquet" and head != b"PAR1") or \
            (dest.suffix == ".csv" and head.lstrip().startswith(b"<")):
        tmp.unlink(missing_ok=True)
        raise Blocked(f"{dest.name}: got an HTML page instead of the file (quota or permission)")
    tmp.replace(dest)
    return True


# --------------------------------------------------------------------------- #
# Single members of a remote zip
# --------------------------------------------------------------------------- #
class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests, with a small block cache."""

    BLOCK = 1 << 20

    def __init__(self, url: str, session: requests.Session | None = None):
        self.url = url
        self.s = session or requests.Session()
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
        r.close()
        cr = r.headers.get("Content-Range", "")
        if r.status_code != 206 or "/" not in cr:
            head = self.s.get(url, timeout=60).text[:2000] if r.status_code == 200 else ""
            why = ("Google Drive download quota exceeded for this file; it usually resets "
                   "within 24 h, so try again later" if "Quota exceeded" in head
                   else f"range requests refused (HTTP {r.status_code})")
            raise Blocked(f"{why}: {url}")
        self.size = int(cr.rsplit("/", 1)[1])
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        self.n_bytes = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            start = i * self.BLOCK
            end = min(start + self.BLOCK, self.size) - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code != 206:
                raise Blocked(f"range request failed (HTTP {r.status_code})")
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[i] = r.content
            self.n_bytes += len(r.content)
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            i, off = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[off:off + n]
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def extract_clips(rel_paths: list[str], videos_dir: Path) -> list[Path]:
    """Copy data/videos/<rel_path> out of the remote zips; skip existing ones."""
    todo: dict[str, list[str]] = {}
    for rel in rel_paths:
        f = videos_dir / rel
        if not (f.exists() and f.stat().st_size > 0):
            todo.setdefault(rel.split("/")[0], []).append(rel)
    done = []
    for top, rels in todo.items():
        if top not in ZIPS:
            print(f"  ! no zip known for {top}/, skipping {rels}")
            continue
        remote = HttpRangeFile(DIRECT_URL.format(id=ZIPS[top]))
        zf = zipfile.ZipFile(remote)
        by_name = {Path(n).name: n for n in zf.namelist() if n.lower().endswith(".mp4")}
        for rel in rels:
            name = Path(rel).name
            if name not in by_name:
                print(f"  ! {name} not found in {top}.zip")
                continue
            dest = videos_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".mp4.part")   # never leave a half-written .mp4 behind
            try:
                with zf.open(by_name[name]) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            tmp.replace(dest)
            done.append(dest)
            print(f"  {rel} ({dest.stat().st_size / 1e6:.1f} MB)")
        print(f"  read {remote.n_bytes / 1e6:.1f} MB of {top}.zip ({remote.size / 1e9:.2f} GB)")
    return done


def choose_clips(data_dir: Path, seed: int = 0) -> list[str]:
    """rel_paths of the demo clips: results/demo/clips.json, else a random TEST pick."""
    import pandas as pd

    meta = pd.read_parquet(data_dir / "videos_metadata.parquet")
    picks = ROOT / "results" / "demo" / "clips.json"
    if picks.exists():
        ids = [p["clip_id"] for p in json.loads(picks.read_text())]
        return meta.set_index("clip_id").loc[ids, "rel_path"].tolist()
    test = meta[meta["split"] == "test"].sample(frac=1, random_state=seed)
    crash = test[(test["label"] == 1) & (test["crash_start_frame"] >= 0)]
    out = test.loc[test["label"] == 0, "rel_path"].head(2).tolist()
    for mask in [crash["timing"] == "Day", crash["timing"] == "Night",
                 crash["weather"].isin(["Rainy", "Snowy"])]:
        out += crash.loc[mask & ~crash["rel_path"].isin(out), "rel_path"].head(1).tolist()
    return out


def manual_instructions(missing: list[str], clips: list[str]) -> str:
    lines = ["", "Google blocked the automatic download. Please download by hand from",
             f"  {FOLDER_URL}", "and put the files here:"]
    for fid, rel in FILES.items():
        if rel in missing:
            src = rel.split("/")[-1] if not rel.startswith("features/") else f"features/{rel.split('/')[-1]}"
            lines.append(f"  {src:<40} -> data/{rel}")
    nn = [rel for rel in NN_FILES.values() if rel in missing]
    if nn:
        lines.append(f"From member 3's folder {NN_FOLDER_URL} (features/):")
        lines += [f"  {Path(rel).name:<40} -> data/{rel}" for rel in nn]
    if clips:
        lines.append("Demo videos (from videos/Crash-1500.zip and videos/Normal.zip, "
                     "extract only these):")
        lines += [f"  {Path(c).name:<40} -> data/videos/{c}" for c in clips]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download the real CCD data from Drive")
    ap.add_argument("--data_dir", type=Path, default=ROOT / "data")
    ap.add_argument("--no_videos", action="store_true")
    ap.add_argument("--clips", nargs="*", help="rel_paths to fetch, e.g. Normal/000123.mp4")
    a = ap.parse_args()

    files = {**FILES, **NN_FILES}
    missing = [rel for rel in files.values() if not (a.data_dir / rel).exists()]
    print(f"Data files: {len(files) - len(missing)} present, {len(missing)} to download")
    try:
        for fid, rel in files.items():
            if rel in missing:
                download_file(fid, a.data_dir / rel)
                missing.remove(rel)
    except Blocked as e:
        print(f"\nERROR: {e}")
        print(manual_instructions(missing, []))
        return 1
    sys.path.insert(0, str(ROOT))
    from anomaly.config import DataPaths
    from anomaly.nn_import import import_all
    import_all(DataPaths(a.data_dir))       # member 3's CSVs -> data/scores/scores_*.parquet

    if a.no_videos:
        return 0
    clips = a.clips or choose_clips(a.data_dir)
    print(f"Demo videos ({len(clips)}): {', '.join(clips)}")
    try:
        extract_clips(clips, a.data_dir / "videos")
    except (Blocked, zipfile.BadZipFile, requests.RequestException) as e:
        print(f"\nERROR while extracting videos: {e}")
        vd = a.data_dir / "videos"
        print(manual_instructions([], [c for c in clips
                                       if not ((vd / c).exists() and (vd / c).stat().st_size > 0)]))
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
