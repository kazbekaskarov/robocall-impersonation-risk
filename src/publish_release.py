"""Publish the label release to Zenodo (DOI) and mirror it on the Hugging Face Hub.

Flow: create a Zenodo draft with a pre-reserved DOI -> rebuild the release so the DOI is
in README.md and CITATION.cff -> upload -> publish -> upload the same folder to the Hub.
State is written to ``data/release/publish_state.json`` after every step, so a re-run
resumes and never creates a second record.

Tokens are read from the environment (or, on Windows, the user environment set by setx):
ZENODO_TOKEN (scopes deposit:write, deposit:actions) and HF_TOKEN (write).

    python -m src.publish_release --dry-run
    python -m src.publish_release                 # Zenodo + Hugging Face
    python -m src.publish_release --sandbox       # sandbox.zenodo.org, for a trial run
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from .release import VERSION, build

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
OUT = ROOT / "data/release/robocall-impersonation-labels"
STATE = ROOT / "data/release/publish_state.json"
HF_NAME = "robocall-impersonation-labels"
SKIP_UPLOAD = {".zenodo.json"}


def user_env(name: str) -> str | None:
    v = os.environ.get(name)
    if v or os.name != "nt":
        return v
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=2))


class Zenodo:
    def __init__(self, token: str, sandbox: bool):
        self.base = f"https://{'sandbox.' if sandbox else ''}zenodo.org/api"
        self.token = token

    def req(self, method: str, url: str, body=None, raw: bytes | None = None, ctype="application/json"):
        if not url.startswith("http"):
            url = self.base + url
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        r = urllib.request.Request(url, data=data, method=method,
                                   headers={"Authorization": f"Bearer {self.token}",
                                            "Content-Type": ctype})
        try:
            with urllib.request.urlopen(r, timeout=300) as resp:
                txt = resp.read().decode()
                return json.loads(txt) if txt else {}
        except urllib.error.HTTPError as e:
            raise SystemExit(f"Zenodo {method} {url} -> {e.code}: {e.read().decode()[:800]}")


def zenodo_metadata() -> dict:
    return json.loads((OUT / ".zenodo.json").read_text(encoding="utf-8"))


def publish_zenodo(st: dict, sandbox: bool, publish: bool) -> dict:
    key = "zenodo_sandbox" if sandbox else "zenodo"
    z = st.setdefault(key, {})
    if z.get("published"):
        print(f"[zenodo] already published: https://doi.org/{z['doi']}")
        return st
    token = user_env("ZENODO_SANDBOX_TOKEN" if sandbox else "ZENODO_TOKEN")
    if not token:
        raise SystemExit("ZENODO_TOKEN is not set (zenodo.org/account/settings/applications, "
                         "scopes deposit:write and deposit:actions)")
    api = Zenodo(token, sandbox)

    if not z.get("id"):
        build(RAW, PROC, OUT)  # metadata from the current data
        dep = api.req("POST", "/deposit/depositions",
                      {"metadata": {**zenodo_metadata(), "prereserve_doi": True}})
        doi = (dep.get("metadata", {}).get("prereserve_doi") or {}).get("doi")
        if not doi:
            raise SystemExit(f"Zenodo did not pre-reserve a DOI; draft {dep.get('id')} left unpublished")
        z.update(id=dep["id"], doi=doi, bucket=dep["links"]["bucket"], html=dep["links"]["html"])
        save_state(st)
        print(f"[zenodo] draft {z['id']} with reserved DOI {doi}")

    build(RAW, PROC, OUT, z["doi"])
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name not in SKIP_UPLOAD:
            api.req("PUT", f"{z['bucket']}/{p.name}", raw=p.read_bytes(), ctype="application/octet-stream")
            print(f"[zenodo] uploaded {p.name}")
    api.req("PUT", f"/deposit/depositions/{z['id']}",
            {"metadata": {**zenodo_metadata(), "doi": z["doi"]}})
    if not publish:
        print(f"[zenodo] draft ready for review: {z['html']}")
        return st
    rec = api.req("POST", f"/deposit/depositions/{z['id']}/actions/publish")
    if rec.get("doi") and rec["doi"] != z["doi"]:
        raise SystemExit(f"published DOI {rec['doi']} differs from reserved {z['doi']}")
    z.update(published=True, record=rec.get("links", {}).get("record_html") or rec.get("links", {}).get("html"))
    save_state(st)
    print(f"[zenodo] published https://doi.org/{z['doi']}")
    return st


def publish_hf(st: dict) -> dict:
    from huggingface_hub import HfApi
    token = user_env("HF_TOKEN") or user_env("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set (huggingface.co/settings/tokens, type Write)")
    api = HfApi(token=token)
    repo_id = st.get("hf_repo") or f"{api.whoami()['name']}/{HF_NAME}"
    doi = st.get("zenodo", {}).get("doi")
    build(RAW, PROC, OUT, doi)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(OUT), repo_id=repo_id, repo_type="dataset",
                      ignore_patterns=list(SKIP_UPLOAD),
                      commit_message=f"Release v{VERSION}" + (f" (doi:{doi})" if doi else ""))
    st.update(hf_repo=repo_id, hf_url=f"https://huggingface.co/datasets/{repo_id}")
    save_state(st)
    print(f"[hf] {st['hf_url']}")
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="build the release and report tokens only")
    ap.add_argument("--sandbox", action="store_true", help="use sandbox.zenodo.org (ZENODO_SANDBOX_TOKEN)")
    ap.add_argument("--draft", action="store_true", help="upload to Zenodo but do not publish")
    ap.add_argument("--skip-zenodo", action="store_true")
    ap.add_argument("--skip-hf", action="store_true")
    a = ap.parse_args()

    st = load_state()
    if a.dry_run:
        print(json.dumps(build(RAW, PROC, OUT, st.get("zenodo", {}).get("doi")), indent=2, default=str))
        for k in ("ZENODO_TOKEN", "HF_TOKEN"):
            print(k, "set" if user_env(k) else "not set")
        return
    if not a.skip_zenodo:
        st = publish_zenodo(st, a.sandbox, publish=not a.draft)
    if not a.skip_hf and not a.sandbox:
        st = publish_hf(st)


if __name__ == "__main__":
    main()
