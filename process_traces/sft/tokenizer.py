"""The student's tokenizer dir: Granite 4.1 3B base's tokenizer with ids 100256/100257 renamed to <|im_start|>/<|im_end|>
and Granite 4.2's chat template, built by trainstation PR 37's build_tokenizer.py (vendored, unmodified). The same files
as PR 37's make_model_dir.sh minus the weights, i.e. the tokenizer of the team's released three-domain model.

Every download is pinned to a commit and checked against its SHA-256, and so is every built file, so the dir is
byte-identical wherever it is built. Downloads are anonymous (no token is read or sent).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

BASE = ("ibm-granite/granite-4.1-3b-base", "dacb9cb9157bec98e99b09f285c92a4d58405c96", {
    "config.json": "9a0e589b69e7d3ad9fb9fb2c844aa7d7156e052cb7ea4211de7de48ab7c8525c",
    "generation_config.json": "9117fb03fed79dbb459373edeef9a3eec966bce52a1842e03a6716e83117f0d1",
    "merges.txt": "b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502",
    "special_tokens_map.json": "c08676c49fd7969a3130f72be6d4bf34da66aa484a6e21dffe359893a1bd5f2e",
    "tokenizer.json": "e2bad66439538cb4d5a7580680932432ed9ece9d3b8577e675512bdf11599253",
    "tokenizer_config.json": "a5ec5daab12ba090a90f3dd169c8f9c275557013a87b9c1258dc7cb497a35c86",
    "vocab.json": "8af71076de8b0b626eed0f4c984faf0a7c062479164b2a31308a948524d4f69c",
})
G42 = ("ibm-granite/granite-4.2-3b", "4e9c275e232f10211ec88644d106a1f6a1b60e06", {
    "chat_template.jinja": "f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258",
    "granite_thinking_parser.py": "cd5eef99f559f33dc402e0475174a97dcb43724d7e810149c702e9bbc473048a",
})
BUILT = {
    "chat_template.jinja": "f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258",
    "config.json": "ad8cd2405e3ef22c37e7913a3787aabaed7a4aab78bf20190d560dc37c8b45ca",
    "generation_config.json": "3524c37830c0de6f65049de20380ed0908593bb3ba05a39178b817c4d6078776",
    "granite_thinking_parser.py": "cd5eef99f559f33dc402e0475174a97dcb43724d7e810149c702e9bbc473048a",
    "merges.txt": "b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502",
    "special_tokens_map.json": "fc44fa1808de0df1c84d99b3098bcb22cfc2f3848162104931b8bb953c5eb39c",
    "tokenizer.json": "b3e0a131fc5375378bfe91e7fd6b13bc436b8c8de8af2f3b13bc044d227641d7",
    "tokenizer_config.json": "2c42ffbdec04358ad281fdc9e5b9ca093b5104911e39dda70d4a558fdf9e9013",
    "vocab.json": "05ee910c4211ac99c56ebcd0d63abcf6bbe30e6e76eddc04983867502949a160",
}
VENDOR = Path(__file__).resolve().parent.parent / "vendor" / "trainstation"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fetch(repo: str, rev: str, files: dict, dest: Path, local: Path | None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, want in files.items():
        if local and (local / name).exists():
            shutil.copy(local / name, dest / name)
        else:
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
            req = urllib.request.Request(url, headers={"User-Agent": "process_traces"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest / name, "wb") as f:
                shutil.copyfileobj(r, f)
        got = _sha(dest / name)
        if got != want:
            raise SystemExit(f"{repo}@{rev[:8]} {name}: sha256 {got[:16]} != pinned {want[:16]}")


def build(out: str, local_base: str | None = None, local_g42: str | None = None) -> dict:
    out_p = Path(out)
    if out_p.exists() and any(out_p.iterdir()):
        return verify(out)
    spec = importlib.util.spec_from_file_location("trainstation_build_tokenizer", VENDOR / "build_tokenizer.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    with tempfile.TemporaryDirectory(prefix="process_traces_tok_") as tmp:
        base, g42 = Path(tmp) / "base", Path(tmp) / "g42"
        _fetch(*BASE, base, Path(local_base) if local_base else None)
        _fetch(*G42, g42, Path(local_g42) if local_g42 else None)
        stage = Path(tmp) / "out"
        bt.main(base, g42, stage)
        (stage / "PROVENANCE.txt").write_text(
            "Tokenizer/config only (no weights), built by process_traces sft tokenizer with trainstation PR 37 "
            "build_tokenizer.py (process_traces/vendor/trainstation):\n"
            f"tokenizer: {BASE[0]}@{BASE[1]}, ids 100256/100257 renamed to <|im_start|>/<|im_end|>\n"
            f"chat_template.jinja, granite_thinking_parser.py: {G42[0]}@{G42[1]}\n"
            "For training, PR 37 scripts/skyrl/make_model_dir.sh adds the base weights to the same files.\n")
        lines = [f"{_sha(stage / n)}  {n}" for n in sorted(BUILT)]
        (stage / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        verify(str(stage))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stage, out_p, dirs_exist_ok=True)
    return {**verify(out), "built": True}


def verify(out: str) -> dict:
    bad = {n: _sha(Path(out) / n)[:16] if (Path(out) / n).exists() else "missing"
           for n, want in BUILT.items() if not (Path(out) / n).exists() or _sha(Path(out) / n) != want}
    if bad:
        raise SystemExit(f"{out}: files differ from the pinned build: {json.dumps(bad)}")
    return {"tokenizer_dir": os.path.abspath(out), "verified": sorted(BUILT)}
