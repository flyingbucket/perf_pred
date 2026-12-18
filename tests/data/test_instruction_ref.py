import json
from pathlib import Path

from perf_pred.data.instruction_ref import spec2017_files


def test_delivered_ref_replaces_only_the_matching_whole_ref(tmp_path):
    root = tmp_path / "legacy"
    host, bench = "magi_tp", "500.perlbench_r"
    folder = Path(host, "spec_2017", "samples")

    def curve(tree, phase):
        path = tree / folder / f"aligned_spec_{bench}_4.2GHz_phase{phase}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    legacy = [curve(root, i) for i in range(3)]
    bundle = tmp_path / "delivery"
    new = [curve(bundle / "progress_curves", i) for i in range(3)]
    plan = dict(
        machine=host,
        benchmark=bench,
        size="ref",
        suite="spec_2017",
        frequency_ghz="4.2",
        commands=[dict(argv=["perl", str(i)], stdin=None) for i in range(3)],
    )
    invocations = [
        dict(invocation=i, collected=True, progress_csv=str(p.relative_to(bundle)))
        for i, p in enumerate(new)
    ]
    (bundle / "manifest.json").write_text(
        json.dumps(
            dict(
                size="ref",
                scope="invocation",
                runs=[dict(plan=plan, invocations=invocations)],
            )
        )
    )
    got = {f.phase: f.path for f in spec2017_files(root, (bundle,))}
    assert got == {-2: legacy[0], -1: legacy[1], **dict(enumerate(new))}
