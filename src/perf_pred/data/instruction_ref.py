"""Join SPEC2017 invocation deliveries to the legacy PerfCount/Magi index.

Within this view nonnegative phases identify ref invocations, -2 is the
whole train input and -1 the whole test input. Probe keys are untouched.
"""

import json
from dataclasses import replace
from pathlib import Path

from perf_pred.data.index import ParsedFile, scan


def spec2017_files(root: Path, bundles: tuple[Path, ...]) -> list[ParsedFile]:
    overlay = []
    replaced = set()
    machines = set()
    commands = {}
    for bundle in bundles:
        manifest = json.loads((bundle / "manifest.json").read_text())
        if (manifest["size"], manifest["scope"]) != ("ref", "invocation"):
            raise ValueError(f"{bundle}: expected ref invocation data")
        files = {f.path: f for f in scan(bundle / "progress_curves")}
        for run in manifest["runs"]:
            plan = run["plan"]
            host, bench = plan["machine"], plan["benchmark"]
            freq = f"{plan['frequency_ghz']}GHz"
            key = (host, bench, freq)
            if key in replaced or (plan["suite"], plan["size"]) != ("spec_2017", "ref"):
                raise ValueError(f"{bundle}: invalid or duplicate ref plan {key}")
            replaced.add(key)
            machines.add(host)
            for i, (cmd, item) in enumerate(
                zip(plan["commands"], run["invocations"], strict=True)
            ):
                file = files.pop(bundle / item["progress_csv"])
                if (
                    (file.machine, file.bench, file.freq, file.phase) != (*key, i)
                    or item["invocation"] != i
                    or not item["collected"]
                ):
                    raise ValueError(f"{file.path}: invocation disagrees with plan")
                signature = (
                    cmd["argv"][1:],
                    Path(cmd["stdin"]).name if cmd["stdin"] else None,
                )
                if commands.setdefault((bench, i), signature) != signature:
                    raise ValueError(
                        f"{bench} invocation {i}: incompatible arguments or stdin"
                    )
                overlay.append(file)
        if files:
            raise ValueError(f"{bundle}: unlisted progress curves")

    for file in scan(root):
        if file.kind == "probe":
            overlay.append(file)
        elif file.scheme == "spec_2017":
            if file.machine in machines:
                if (
                    file.phase == 2
                    and (file.machine, file.bench, file.freq) in replaced
                ):
                    continue
                file = replace(file, phase={0: -2, 1: -1, 2: 0}[file.phase])
            elif file.machine.startswith("magi_"):
                raise ValueError(f"{file.machine}: missing invocation bundle")
            overlay.append(file)
    return sorted(overlay)
