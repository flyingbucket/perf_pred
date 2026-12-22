#!/usr/bin/env bash
# Import the collector's aligned Wankui SPEC and probe exports, verify checksums and run the normal loader.
set -euo pipefail
sha=${1:?expected SHA}
run=20261220T094850Z-wankui-full12
source_dir="/data/home/lml/CODE/perf_data/data/wankui_desktop/$run"
out="artifact_cicd/$(basename "$0" .sh)"
[[ $(pwd -P) == "$(realpath "$(git rev-parse --show-toplevel)")" && $(git rev-parse HEAD) == "$sha" ]]
[[ -r "$source_dir/manifest.json" && -d data/PerfCount_processed && -d data/machines ]]
mkdir -p "$out"
exec >"$out/script.log" 2>&1
printf 'sha=%s\nstart=%s\nsource=%s\n' "$sha" "$(date -u +%FT%TZ)" "$source_dir" >"$out/status"
trap 'rc=$?; printf "exit_code=%d\nend=%s\n" "$rc" "$(date -u +%FT%TZ)" >>"$out/status"' EXIT
export OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" - "$source_dir" "$out" <<'PY'
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from perf_pred.config.data import DataCfg
from perf_pred.data.channels import resolve
from perf_pred.data.decoder import decode, ShortSeries
from perf_pred.data.index import scan
from perf_pred.data.machine_data import load_data
from perf_pred.data.paths import MACHINES_ROOT, PERFCOUNT_ROOT

source, out = map(Path, sys.argv[1:])
host = "wankui_desktop"
manifest = json.loads((source / "manifest.json").read_text())
assert manifest["machine"] == host and manifest["run"] == source.name
names = manifest["channels"]
assert len(names) == 12 and resolve(host, names) == manifest["mapping"]
assert len(manifest["coverage"]) == manifest["collected_cases"] == 117
checksums = {}
for line in (source / "SHA256SUMS").read_text().splitlines():
    checksum, name = line.split(maxsplit=1)
    checksums[Path(name)] = checksum


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_checked(rel, dst):
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / rel, dst)
    if digest(dst) != checksums[rel]:
        raise ValueError(f"Checksum mismatch: {rel}")


def verify_load(root, machines, cache, expected):
    cfg = DataCfg(perfcount_root=root, machines_root=machines, cache_dir=cache,
                  machines=[host], channels=names, schemes=["spec_2017","probe"],
                  max_missing_frac=0.0)
    (machine,) = load_data(cfg)
    assert np.isfinite(machine.static).all()
    loaded = set()
    for kind, tree, bins in (("spec", machine.data, 1024), ("probe", machine.probe_library.series, 64)):
        for bench, freqs in tree.items():
            for freq, phases in freqs.items():
                for phase, series in phases.items():
                    assert series.rates.shape == (12,bins)
                    assert np.isfinite(series.rates).all() and (series.rates >= 0).all()
                    assert series.instructions > 0
                    loaded.add((kind,bench,freq,phase))
    assert loaded == expected, (loaded ^ expected)


def tree_hashes(directory):
    return {p.relative_to(directory):digest(p) for p in directory.rglob("*") if p.is_file()}


# Stage each directory on its own destination filesystem. Publish the curves last.
with TemporaryDirectory(dir=PERFCOUNT_ROOT, prefix=".import-wankui-") as work, \
     TemporaryDirectory(dir=MACHINES_ROOT, prefix=".import-wankui-") as machines_tmp, \
     TemporaryDirectory() as cache_tmp:
    work, machines = Path(work), Path(machines_tmp)
    root, provenance = work/"aligned", work/"provenance"
    for filename in ("manifest.json","probe-concurrency.json","spec-concurrency.json"):
        copy_checked(Path(filename), provenance/filename)
    shutil.copyfile(source/"SHA256SUMS", provenance/"SHA256SUMS")
    for filename in ("machine.toml","static.toml"):
        rel = Path("machines")/host/filename
        copy_checked(rel, machines/host/filename)

    seen, expected, shorts = set(), set(), []
    counts = Counter()
    for coverage_name in manifest["coverage"]:
        rel = Path(coverage_name)
        copy_checked(rel, provenance/rel)
        case = json.loads((provenance/rel).read_text())
        size, bench = case["size"], case["bench"]
        for i, output in enumerate(case["outputs"]):
            rel = Path(output["path"])
            active = output["decodable"]
            tree = "curves" if active else "short_curves"
            assert rel.parts[:2] == (tree,host) and rel not in seen
            seen.add(rel)
            dst = root / rel.relative_to(tree) if active else provenance/rel
            copy_checked(rel, dst)
            with dst.open() as stream:
                assert next(csv.reader(stream)) == ["sample_index", "instructions", *(manifest["mapping"][c] for c in names)]
            kind = "probe" if size == "probe" else "spec"
            assert output["bins"] == (64 if kind == "probe" else 1024)
            phase = {"test":-1, "train":-2, "probe":0}.get(size,i)
            key = (kind,bench,"3.7GHz",phase)
            if active:
                expected.add(key)
                counts[size] += 1
            else:
                try:
                    decode(dst, host, names, output["bins"])
                except ShortSeries:
                    shorts.append(rel.name)
                else:
                    raise ValueError(f"Unexpected decodable short curve: {rel}")
    exports = {p.relative_to(source) for tree in ("curves","short_curves") for p in (source/tree).rglob("*.csv")}
    assert seen == exports and len(expected) + len(shorts) == len(seen)
    indexed = scan(root)
    assert all(f.machine == host for f in indexed)
    assert {(f.kind,f.bench,f.freq,f.phase) for f in indexed} == expected
    verify_load(root, machines, Path(cache_tmp), expected)
    report = dict(source=str(source), frequency_ghz=manifest["frequency_ghz"], frequency_source=manifest["frequency_source"],
                  channels=names, active=dict(counts), spec_benchmarks=len({f.bench for f in indexed if f.kind=="spec"}),
                  short_files=sorted(shorts), active_root=str(PERFCOUNT_ROOT/host), provenance_root=str(PERFCOUNT_ROOT/"_provenance"/source.name))
    (provenance/"import.json").write_text(json.dumps(report,indent=2)+"\n")
    installs = [(machines/host, MACHINES_ROOT/host),
                (provenance, PERFCOUNT_ROOT/"_provenance"/source.name), (root/host, PERFCOUNT_ROOT/host)]
    for staged, final in installs:
        if final.exists() and tree_hashes(staged) != tree_hashes(final):
            raise FileExistsError(f"Existing dataset differs: {final}")
    for staged, final in installs:
        final.parent.mkdir(parents=True, exist_ok=True)
        if not final.exists():
            staged.rename(final)
    verify_load(PERFCOUNT_ROOT, MACHINES_ROOT, Path("data/cache/spec2017-invocations"), expected)
    (out/"import.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
PY
"$py" -m pytest -q tests/data tests/config >"$out/pytest.log" 2>&1
