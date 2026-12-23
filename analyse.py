"""本地复算。默认仅使用 Python 标准库，可加 --regression 重算回归与区间。"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "data" / "baseline.json"
NEW = ROOT / "data" / "expanded.json"

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def export(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)

def validate(data, n):
    rows = data["rows"]
    prompts = data["prompts"]
    assert len(prompts) == n and len(set(p[1] for p in prompts)) == n
    keys = {(r["p"], r["arm"], r["rep"]) for r in rows}
    assert len(rows) == len(keys)
    assert keys == {(i,a,r) for i in range(1,n+1) for a in "ABC" for r in (1,2)}
    for r in rows:
        assert r["category"] == prompts[r["p"]-1][0]
        assert len(r["ids"]) == 64 and r["ns"] > 0

def baseline_performance(old,out):
    # Archived measurements have no CUDA event trace. Never impute stage durations.
    def tenths(n,d):
        return ((2*n*10+d)//(2*d))/10
    records=[]
    for label in ("overall","format","code","prose","round1","round2"):
        subset = [r for r in old["rows"] if label in ("overall",r["category"],"round"+str(r["rep"]))]
        for arm in "ABC":
            values = [r for r in subset if r["arm"] == arm]
            n = len(values)
            ns = sum(r["ns"] for r in values)
            calls = sum(r["main_calls"] for r in values)
            records.append([label,arm,n,ns,tenths(n*64*10**9,ns),
                            tenths(calls,n),sum(r["early_end"] for r in values)])
    export(out/"baseline_performance.csv",["group","arm","requests","total_ns",
           "tokens_per_second","main_calls","eos_count"],records)
    fields=["p","category","rep","order","arm","input_tokens","ns","main_calls","early_end"]
    export(out/"baseline_requests.csv",fields,([row[k] for k in fields] for row in old["rows"]))

def collect(out):
    old, new = read(OLD), read(NEW)
    validate(old, 12)
    validate(new, 24)
    assert old["prompts"] == new["prompts"][:len(old["prompts"])]
    assert old["revisions"] == new["revisions"]
    assert new["rounds"] == 2
    out.mkdir(exist_ok=True,parents=True)
    baseline_performance(old,out)
    # Only the local data processor runs. The GPU script is parsed as text.
    subprocess.run([sys.executable, "-B", str(ROOT/"analysis"/"phases.py"),
                    str(NEW), "--out", str(out), "--generate-only"],
                   stdout=subprocess.DEVNULL, check=True)
    subprocess.run([sys.executable, "-B", str(ROOT/"analysis"/"decompose.py"),
                    str(NEW), "--csv", str(out/"attribution.csv"),
                    "--lean", str(out/"Attribution.lean")], check=True)
    subprocess.run([sys.executable, "-B", str(ROOT/"analysis"/"prediction.py"),
                    str(NEW), "--out", str(out/"prediction")], check=True)
    summary = read(out/"summary.json")
    assert summary["inputSHA256"] == hashlib.sha256(NEW.read_bytes()).hexdigest()
    # Stages outside measured requests and all forward events inside requests.
    export(out/"setup.csv", ["stage","elapsed_ns","rounded_ms"],
           ((k,v,summary["stageMs"][k]) for k,v in new["stage_ns"].items()))
    export(out/"stages.csv", ["p","category","rep","arm","order","event","model","elapsed_ns"],
           ((r["p"],r["category"],r["rep"],r["arm"],r["order"],index,tag,ns)
            for r in new["rows"] for index,(tag,ns) in enumerate(r["forward_trace_ns"],1)))
    fields = ["requests","tokens_per_second","ms","draft_ms","target_ms",
              "residual_ms","first_draft_ms","first_target_ms","draft_calls","main_calls","eos_count"]
    export(out/"performance.csv",["group","arm",*fields],
           ([group,arm,*[v[k] for k in fields]] for group,report in summary["summary"].items()
            for arm,v in report["arms"].items()))
    export(out/"comparisons.csv",["group","contrast","speed_pct","latency_pct","wall_ms",
                                  "draft_ms","target_ms","residual_ms","faster_prompt_ids"],
           ([group,pair,v["speed_pct"],v["latency_pct"],*[v["delta_ms"][k] for k in
             ("wall","draft","target","residual")],",".join(str(i) for i in v["winning_prompts"])]
            for group,report in summary["summary"].items() for pair,v in report["contrasts"].items()))
    print("Expanded study, mean latency (ms) and throughput (tokens/s)")
    for arm,metrics in summary["summary"]["overall"]["arms"].items():
        print(arm, metrics["ms"], metrics["tokens_per_second"])
    return old, new

def regression(out, old, new):
    sys.path.insert(0, str(ROOT/"analysis"))
    from paired import calculate
    # New prompts are a subset of the expanded experiment, never extra observations.
    subset = out / "added_only.json"
    subset.write_text(json.dumps({"source":"data/expanded.json",
          "rows":[{k:r[k] for k in ("arm","p","rep","category","ns")}
                  for r in new["rows"] if r["p"]>len(old["prompts"])]},indent=2), encoding="utf8")
    interval_rows = []
    for label,path in (("baseline",OLD),("expanded",NEW),("added",subset)):
        folder = out / label
        print("\nStudy",label)
        calculate(path, folder)
        model = read(folder/"summary.json")
        for term,entry in model["estimates"].items():
            interval_rows.append([label,term,model["n"],round(entry["mean_ms"]),
                                  round(entry["low_ms"]),round(entry["high_ms"]),
                                  f"{model['r2']:.3f}"])
    subprocess.run([sys.executable, "-B", str(ROOT/"analysis"/"stats_plus.py"),
                    str(NEW), str(out/"expanded")], check=True, stdout=subprocess.DEVNULL)
    export(out / "intervals.csv",["study","term","prompts","estimate_ms","lower_95_ms",
                                 "upper_95_ms","model_R_squared"],interval_rows)

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled, without -O or -OO.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression",action="store_true",help="同时重算配对回归和置信区间")
    parser.add_argument("--out", type=Path, default=ROOT/"recalculated", help="指定输出目录")
    args = parser.parse_args()
    for source in (OLD, NEW):
        if not source.is_file():
            parser.error(f"Missing {source.relative_to(ROOT)}. See README.md for the two local measurement runs.")
    old,new = collect(args.out)
    if args.regression:
        regression(args.out,old,new)
    print("\nSaved results to",args.out)
