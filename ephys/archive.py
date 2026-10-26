"""
Free disk space: compress SpikeGLX data with mtscomp, and remove Kilosort and phy caches.

`ephys zip` turns x.ap.bin into x.ap.cbin (data) and x.ap.ch (JSON header), the format
IBL's spikeglx reader opens directly. `ephys unzip` restores x.ap.bin. The .meta is left
as it is.

An input is removed only once its output is verified and flushed to disk:
    - zip: mtscomp decompresses the .cbin and compares it with the .bin.
    - unzip: the restored .bin must match the SHA-1 that the .ch recorded for the original.

https://github.com/int-brain-lab/mtscomp
"""

import os
import json
import shutil
import hashlib
import logging
from contextlib import contextmanager

import inquirer

from .utils import finder, confirm, tprint


def zip_bin(path=None, keep=False):
    """Compress the SpikeGLX .bin files under path (see compress_bin)."""
    msg = "Select files to compress" + ("" if keep else "; each .bin is removed once its .cbin is verified")
    fns = finder(path, r"\.(ap|lf|nidq|obx)\.bin$", msg=msg, multiple=True)
    _run(compress_bin, fns, ".cbin", keep)


def unzip_bin(path=None, keep=False):
    """Restore the .bin files from the .cbin/.ch pairs under path (see decompress_cbin)."""
    msg = "Select files to decompress" + ("" if keep else "; each .cbin/.ch is removed once its .bin is verified")
    fns = finder(path, r"\.cbin$", msg=msg, multiple=True)
    _run(decompress_cbin, fns, ".bin", keep)


def compress_bin(fn, keep=False):
    """
    Compress one SpikeGLX .bin into a .cbin/.ch pair, and remove the .bin unless keep.

    Returns the sizes in bytes before and after.
    """
    if not __debug__:  # python -O strips the asserts that mtscomp verifies with
        raise RuntimeError("compressing needs mtscomp's verification; run without python -O / PYTHONOPTIMIZE")
    mtscomp = _mtscomp()

    base = os.path.splitext(fn)[0]
    meta = _read_meta(base + ".meta")
    size = os.path.getsize(fn)
    if int(meta.get("fileSizeBytes", size)) != size:
        raise ValueError(
            f"{size} bytes on disk, but {meta['fileSizeBytes']} in the .meta; is it still being copied?"
        )

    with _atomic(base + ".ch", base + ".cbin") as (ch, cbin):
        w = mtscomp.Writer(check_after_compress=True)  # even if ~/.mtscomp turns the check off
        w.open(
            fn,
            sample_rate=float(meta.get("imSampRate") or meta.get("niSampRate") or meta.get("obSampRate")),
            n_channels=int(meta["nSavedChans"]),
            dtype="int16",
        )
        w.write(cbin, ch)
        w.close()  # not in a finally: after Ctrl-C, mtscomp's threads may still be reading the .bin

    # CatGT writes fileSHA1=0, so only files straight from SpikeGLX can be checked
    sha1 = meta.get("fileSHA1", "")
    if len(sha1) == 40 and sha1.lower() != w.sha1_uncompressed.hexdigest():
        tprint(
            f"\033[91mWarning: {fn} differs from the fileSHA1 SpikeGLX recorded in its .meta; "
            f"the .cbin holds the file as it is on disk\033[0m"
        )

    size_out = os.path.getsize(base + ".cbin") + os.path.getsize(base + ".ch")
    if not keep:
        os.remove(fn)
    tprint(
        f"Compressed to {_fmt(size_out)} ({size_out / size:.0%} of {_fmt(size)})"
        + ("" if keep else ", removed the .bin")
    )
    return size, size_out


def decompress_cbin(fn, keep=False):
    """
    Restore the .bin from one .cbin/.ch pair, and remove the pair unless keep.

    Returns the sizes in bytes before and after.
    """
    mtscomp = _mtscomp()

    base = os.path.splitext(fn)[0]
    with open(base + ".ch") as f:
        cmeta = json.load(f)
    sha1 = cmeta.get("sha1_uncompressed")  # of the original .bin

    with _atomic(base + ".bin") as (bin_fn,):
        r = mtscomp.Reader(check_after_decompress=not sha1)  # mtscomp's own check only when there is no hash
        r.open(fn, cmeta)
        size_out = r.n_samples * r.n_channels * r.dtype.itemsize
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(fn))).free
        if size_out > free:
            raise OSError(f"needs {_fmt(size_out)}, but only {_fmt(free)} is free")
        r.tofile(bin_fn, overwrite=True)
        r.close()  # as in compress_bin, its threads may still be reading after Ctrl-C
        if sha1 and _sha1(bin_fn) != sha1:
            raise RuntimeError("the restored .bin does not match the SHA-1 of the original; the .cbin is kept")

    size = os.path.getsize(fn) + os.path.getsize(base + ".ch")
    if not keep:
        os.remove(fn)
        os.remove(base + ".ch")
    tprint(
        f"Decompressed to {_fmt(size_out)} (from {_fmt(size)})"
        + ("" if keep else ", removed the .cbin/.ch")
    )
    return size, size_out


def clean_cache(path=None):
    """
    Remove the phy cache (.phy) and Kilosort's preprocessed copy of the data (temp_wh.dat).

    phy rebuilds .phy the next time it opens. A temp_wh.dat that params.py points phy at
    (Kilosort4 with save_preprocessed_copy) is listed but not selected, since phy reads
    the raw traces and waveforms from it. Sorting and curation results are never touched.
    """
    fns = finder(path, r"^(params\.py|temp_wh\.dat)$", ask=False) or []
    home = os.path.realpath(os.path.expanduser("~"))

    caches = {}  # path: selected by default
    for fn in fns:
        fd = os.path.dirname(fn)
        if os.path.basename(fn) == "temp_wh.dat":
            caches[fn] = not _phy_reads(fn)
        elif os.path.isdir(os.path.join(fd, ".phy")) and os.path.realpath(fd) != home:  # ~/.phy is phy's config
            caches[os.path.join(fd, ".phy")] = True

    if not caches:
        print("No Kilosort or phy caches found.")
        return

    sizes = {fn: _size(fn) for fn in caches}
    selected = inquirer.checkbox(
        "Select caches to remove (Space: select/unselect, Ctrl-A: select all, Ctrl-R: unselect all, Enter: confirm)",
        choices=[
            (f"{fn} ({_fmt(sizes[fn])}{'' if on else ', phy reads raw data from it'})", fn)
            for fn, on in caches.items()
        ],
        default=[fn for fn, on in caches.items() if on],
    )

    freed = 0
    for fn in selected:
        try:
            if os.path.isdir(fn):
                shutil.rmtree(fn)
            else:
                os.remove(fn)
        except OSError as e:
            tprint(f"\033[91mCould not remove {fn}: {e}\033[0m")
            continue
        freed += sizes[fn]
        tprint(f"Removed {fn}")
    tprint(f"Freed {_fmt(freed)}")


def _run(func, fns, ext, keep):
    """Apply func to each file, asking once before overwriting outputs that already exist."""
    if not fns:
        print("No files to process.")
        return

    outs = {fn: os.path.splitext(fn)[0] + ext for fn in fns}
    exist = [out for out in outs.values() if os.path.exists(out)]
    if exist:
        print("Already exist:\n    " + "\n    ".join(exist))
        if not confirm(f"Overwrite these {len(exist)} file(s)?"):
            fns = [fn for fn in fns if outs[fn] not in exist]

    total_in = total_out = 0
    failed = {}
    for i, fn in enumerate(fns, 1):
        tprint(f"{i}/{len(fns)}: {fn}")
        try:
            size_in, size_out = func(fn, keep=keep)
        except Exception as e:  # report it and move on; the input is still there
            failed[fn] = f"{type(e).__name__}: {e}"
            tprint(f"\033[91mFailed: {failed[fn]}\033[0m")
            continue
        total_in += size_in
        total_out += size_out

    tprint(f"Done: {len(fns) - len(failed)}/{len(fns)} file(s), {_fmt(total_in)} -> {_fmt(total_out)}")
    for fn, error in failed.items():
        print(f"\033[91m    Failed {fn}: {error}\033[0m")


def _mtscomp():
    """Import mtscomp only for zip/unzip, so that `ephys clean` runs without it."""
    try:
        import mtscomp
    except ImportError:
        raise ImportError("The module 'mtscomp' is not installed. Please install it (pip install mtscomp).")

    # Its Reader turns on root logging (logging.debug), after which its INFO lines, naming
    # the .tmp files, would interleave with ours. Set here, since importing it resets the level.
    logging.getLogger("mtscomp").setLevel(logging.WARNING)
    return mtscomp


@contextmanager
def _atomic(*fns):
    """
    Write fns under temporary names, and move them into place only if the block succeeds.

    They are flushed to disk first, so that removing the input afterwards is safe, and
    moved in the order given, so list the file whose presence means "done" last.
    """
    tmps = [fn + ".tmp" for fn in fns]
    try:
        yield tmps
        for tmp in tmps:
            with open(tmp, "rb+") as f:  # Windows needs write access to flush
                os.fsync(f.fileno())
    except BaseException:  # Ctrl-C too, the likeliest way a long run ends early
        for tmp in tmps:
            if os.path.exists(tmp):
                os.remove(tmp)
        raise
    for tmp, fn in zip(tmps, fns):
        os.replace(tmp, fn)


def _read_meta(fn):
    """
    Read a SpikeGLX .meta as strings.

    spikeglx.read_meta also parses the probe tables and stops at a probe it does not
    know, which should not keep a file from being compressed.
    """
    with open(fn) as f:
        return dict(line.strip().lstrip("~").split("=", 1) for line in f if "=" in line)


def _sha1(fn):
    """SHA-1 of a file, with a progress bar like mtscomp's."""
    from tqdm import tqdm  # comes with mtscomp

    sha1 = hashlib.sha1()
    with open(fn, "rb") as f, tqdm(total=os.path.getsize(fn), unit="B", unit_scale=True, desc="Verifying") as bar:
        while block := f.read(1 << 24):
            sha1.update(block)
            bar.update(len(block))
    return sha1.hexdigest()


def _phy_reads(fn):
    """Whether the params.py next to fn tells phy to read the raw data from fn."""
    params = os.path.join(os.path.dirname(fn), "params.py")
    if not os.path.isfile(params):
        return False
    with open(params) as f:
        return any(line.startswith("dat_path") and os.path.basename(fn) in line for line in f)


def _size(fn):
    """Bytes in a file, or in all the files under a folder."""
    if os.path.isfile(fn):
        return os.path.getsize(fn)
    return sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(fn) for f in files)


def _fmt(n):
    return f"{n / 1024**3:.2f} GB" if n >= 1024**3 else f"{n / 1024**2:.1f} MB"
