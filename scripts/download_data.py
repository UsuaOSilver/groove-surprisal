"""Download the public datasets into data/raw/. Safe to re-run; existing files are kept.

Sources and licences are listed in docs/plan.md, section 4.
"""
import sys
import zipfile

import requests

from groove_surprisal.paths import RAW

ZENODO = "https://zenodo.org/api/records/{rec}/files/{name}/content"
FILES = {
    # Senn et al. 2018: 8,329 groove ratings on 248 drum patterns (CC BY 4.0)
    "senn2018/data_180409.Rda": ZENODO.format(rec=1215350, name="data_180409.Rda"),
    # Senn et al. 2024: urge-to-move ratings on 40 patterns (CC BY 4.0)
    "senn2024/data_zenodo_240502.xlsx": ZENODO.format(rec=11102731, name="data_zenodo_240502.xlsx"),
    "senn2024/participants_zenodo_240502.xlsx": ZENODO.format(rec=11102731, name="participants_zenodo_240502.xlsx"),
    # Senn et al. 2023 stimulus set: event lists for the 40 patterns (CC BY 4.0)
    "stimuli40/Data_240229.zip": ZENODO.format(rec=10728042, name="Data_240229.zip"),
    # Senn 2023: onset matrices, corpus prior and R script (CC BY 4.0)
    "senn2023/Drum_Pattern_Complexity.zip": ZENODO.format(rec=7520032, name="Drum_Pattern_Complexity.zip"),
    # Hosken et al. 2021: Drum Groove Corpora (Lucerne, Groove MIDI, Loop Loft)
    "corpora/DrumGrooveCorpora.csv": "https://osf.io/download/dawbe/",
    "corpora/CodeBook.csv": "https://osf.io/download/n8ha7/",
    # Bechtold et al. 2026: Lucerne Groove Library, 444 drum and bass patterns with ratings
    # (osf.io/sfwcg; no licence declared on the repository, article is CC BY 4.0)
    "lgl/events.csv": "https://osf.io/download/ecvy7/",
    "lgl/observations.csv": "https://osf.io/download/y285s/",
    "lgl/stimuli.csv": "https://osf.io/download/ufrkd/",
}


def main() -> int:
    for rel, url in FILES.items():
        dest = RAW / rel
        if dest.exists() and dest.stat().st_size > 0:
            print(f"have  {rel}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetch {rel}")
        with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "research-client"}) as r:
            r.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(1 << 16):
                    fh.write(chunk)
        if dest.suffix == ".zip":
            with zipfile.ZipFile(dest) as z:
                members = [m for m in z.namelist() if not m.startswith("__MACOSX") and ".DS_Store" not in m]
                z.extractall(dest.parent, members)
    return 0


if __name__ == "__main__":
    sys.exit(main())
