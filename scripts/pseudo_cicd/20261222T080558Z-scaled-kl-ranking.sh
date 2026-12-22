#!/usr/bin/env bash
# Matched seven-mode SPEC runs with probability-space KL; audit both and the historical unscaled checkpoints.
set -euo pipefail
sha=${1:?expected SHA}
id=$(basename "$0" .sh)
out=artifact_cicd/$id
base=configs/resnet-film/cross_machine_spec_invocations_proj_cosine.toml
scales=configs/resnet-film/spec_scaled_twelve.toml
[[ $(pwd -P) == "$(realpath "$(git rev-parse --show-toplevel)")" && $(git rev-parse HEAD) == "$sha" ]]
[[ -x .venv/bin/python && -d data/PerfCount_processed && $2 != "$3" ]]
mkdir -p "$out"
exec >"$out/script.log" 2>&1
printf 'sha=%s\nstart=%s\nscaled_gpu=%s\nunit_gpu=%s\n' "$sha" "$(date -u +%FT%TZ)" "$2" "$3" >"$out/status"
trap 'rc=$?; printf "exit_code=%d\nend=%s\n" "$rc" "$(date -u +%FT%TZ)" >>"$out/status"' EXIT
py=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
"$py" - "$out" "$base" "$scales" <<'PY'
import sys, tomllib
from pathlib import Path
out, base, scales = map(Path, sys.argv[1:])
source = base.read_text().replace("mode_workers = 4", "mode_workers = 2")
scale_map = tomllib.loads(scales.read_text())["data"]["channel_scales"]
for arm in ("scaled","unit"):
    cfg = source.replace('slug = "spec-invocations-12ch"', f'slug = "ranking-{arm}"')
    if arm == "scaled":
        cfg += "\n[data.channel_scales]\n"+"".join(f"{k} = {v}\n" for k,v in scale_map.items())
    (out/f"{arm}.toml").write_text(cfg)
PY
set -x
"$py" -m pytest -q tests/training/test_runner.py tests/training/test_metrics.py >"$out/pytest.log" 2>&1
for arm in scaled unit; do
    [[ ! -e "experiments/resnet-film/$id-ranking-$arm" ]]
done
CUDA_VISIBLE_DEVICES="$2" "$py" -u -m perf_pred.training.train --config "$out/scaled.toml" --stamp "$id" >"$out/scaled.log" 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES="$3" "$py" -u -m perf_pred.training.train --config "$out/unit.toml" --stamp "$id" >"$out/unit.log" 2>&1 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
[[ $rc == 0 ]]
"$py" - "$id" "$out" "$base" <<'PY'
import csv,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "scripts")
from audit_small_channels import HISTORICAL, SMALL, pair_key, stages
from perf_pred.config import RunCfg, build_cfg, load_experiment
from perf_pred.evaluation.metrics import rate_errors
from perf_pred.models.resnet_spec import RESNET_SPEC as spec
from perf_pred.training.checkpoints import restore
from perf_pred.training.datasets import PairDataset,loader
stamp, out, base=sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3])
small=set(load_experiment(SMALL).data.channels)
rows=[]
ref={}
for arm,cfgpath,run in [
    ("historical",base,HISTORICAL),
    *((arm,out/f"{arm}.toml",Path("experiments/resnet-film")/f"{stamp}-ranking-{arm}") for arm in ("unit","scaled")),
]:
    c=load_experiment(cfgpath)
    data,splits=stages(c)
    names=c.data.channels
    factors=torch.tensor([c.data.channel_scales.get(n,1.) for n in names],dtype=torch.float64)[:,None]
    for split in ("val","test"):
        pairs=splits[split]
        target=torch.from_numpy(np.stack([p.dst_rate for p in pairs])).double()/factors
        keys=list(map(pair_key,pairs))
        if arm=="historical":
            ref[split]=keys,target
        else:
            assert keys==ref[split][0]
            torch.testing.assert_close(target,ref[split][1],rtol=2e-6,atol=0)
        target=ref[split][1]
        dataset=PairDataset(pairs,data.machines,names,c.data.bins["probe"],target_probe_library=True)
        for mode in c.params["modes"]:
            hist=run/f"training/history/history.{mode}.csv"
            h=list(csv.DictReader(hist.open()))
            assert len(h)==60 and all(np.isfinite(float(r[k])) for r in h for k in ("train_loss","val_loss","val_macro_nrmse"))
            settings=c.params["model_variants"][mode]
            cfg=build_cfg(RunCfg,settings.params)
            variant=spec.variants[settings.mode]
            model=spec.build(cfg,variant,len(names))
            aux=spec.build_aux(cfg,variant,0,len(names),channel_names=names)
            restore(run/f"checkpoints/cross_machine_{mode}.pt",model,aux)
            model.eval()
            if aux is not None: aux.eval()
            with torch.no_grad():
                z=torch.cat([spec.forward(model,aux,b,variant.probes)[0] for b in loader(dataset,16)])
            pred=z.double().clamp_min(0).expm1()/factors
            assert pred.isfinite().all()
            _,kl=rate_errors(pred.log1p(),target)
            def dist(x):
                total=x.sum(-1,keepdim=True)
                return torch.where(total>0,x/torch.where(total>0,total,1.),1/x.size(-1))
            w=(dist(pred)-dist(target)).cumsum(-1)[...,:-1].abs().mean(-1)
            for j,n in enumerate(names):
                t=target[:,j].mean(-1)
                active=t>0
                ratio=pred[active,j].mean(-1)/t[active]
                rows.append([arm,mode,split,n,"small" if n in small else "large",int(active.sum()),int((ratio==0).sum()),int((ratio<0.01).sum()),float(kl[:,j].mean()),float(w[active,j].mean())])
with (out/"shape_audit.csv").open("w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["arm","mode","split","channel","group","active","false_zero","below_one_pct","shape_kl","fixed_w1"])
    writer.writerows(rows)
PY
