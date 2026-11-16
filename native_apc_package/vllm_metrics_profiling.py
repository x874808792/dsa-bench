#!/usr/bin/env python3
# vLLM V1 metrics sampler for vLLM 0.30.x. Standard library only.
import argparse, concurrent.futures, csv, datetime, json, math, re, signal
import sys, time, urllib.request
from pathlib import Path

SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)(?:\s+\d+)?$')
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')
GEN = ("vllm:generation_tokens_total", "vllm:generation_tokens")
RUN, WAIT, KV = "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc"
HISTS = ("vllm:inter_token_latency_seconds", "vllm:request_time_per_output_token_seconds")

def parse(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"): continue
        m = SAMPLE.match(line)
        if not m: continue
        name, raw, val = m.groups()
        labels = {}
        for k, v in LABEL.findall(raw or ""):
            labels[k] = v.replace(r"\n", "\n").replace(r"\"", '"').replace(r"\\", "\\")
        try: out[(name, tuple(sorted(labels.items())))] = float(val)
        except ValueError: pass
    return out

def val(snapshot, names, labels):
    if isinstance(names, str): names = (names,)
    for n in names:
        if (n, labels) in snapshot: return snapshot[(n, labels)]
    return None

def hist_delta(cur, old, family, labels):
    ck, sk = (family+"_count", labels), (family+"_sum", labels)
    if ck not in cur or ck not in old or sk not in cur or sk not in old: return {}
    dc, ds = cur[ck]-old[ck], cur[sk]-old[sk]
    if dc < 0 or ds < -1e-9: return {}
    buckets = {}
    for (name, labs), x in cur.items():
        if name != family+"_bucket": continue
        d = dict(labs)
        if tuple(sorted((k,v) for k,v in d.items() if k != "le")) != labels: continue
        le = d.get("le")
        prev = old.get((name,labs))
        if le is not None and prev is not None:
            delta = x-prev
            if delta < 0: return {}
            buckets[le] = delta
    result = {"count": dc, "mean_ms": 1000*ds/dc if dc > 0 else None}
    for q in (0.50, 0.90, 0.95, 0.99):
        result[f"p{int(q*100)}_ms"] = 1000*quantile(buckets,q) if dc > 0 and buckets else None
    return result

def quantile(buckets, q):
    def bound(x): return math.inf if x in ("+Inf","Inf") else float(x)
    bs = sorted((bound(k),v) for k,v in buckets.items())
    if not bs or bs[-1][1] <= 0: return float("nan")
    rank, prev_x, prev_n = q*bs[-1][1], 0.0, 0.0
    for x,n in bs:
        if n >= rank:
            count = n-prev_n
            if count <= 0: return x if math.isfinite(x) else prev_x
            if math.isinf(x): return prev_x
            return prev_x+(x-prev_x)*max(0,min(1,(rank-prev_n)/count))
        prev_x, prev_n = x,n
    return prev_x

def scrape(name, url, timeout):
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, headers={"Accept":"text/plain; version=0.0.4"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", errors="replace")
        t1 = time.monotonic()
        return name,url,parse(body),(t0+t1)/2,(t1-t0)*1000,None,body
    except Exception as e:
        t1 = time.monotonic()
        return name,url,{},(t0+t1)/2,(t1-t0)*1000,f"{type(e).__name__}: {e}",None

def target_arg(s):
    if "=" not in s: raise argparse.ArgumentTypeError("use NAME=http://host:port/metrics")
    n,u=s.split("=",1)
    if not n or not u.startswith(("http://","https://")): raise argparse.ArgumentTypeError("invalid target")
    return n,u

def main():
    p=argparse.ArgumentParser(description="Poll vLLM /metrics; derive per-engine TPS and server-side latency histogram deltas.")
    p.add_argument("--target",action="append",type=target_arg,required=True,help="NAME=URL; repeat for multiple API servers")
    p.add_argument("--interval",type=float,default=1.0)
    p.add_argument("--timeout",type=float,default=3.0)
    p.add_argument("--duration",type=float,default=0.0,help="seconds; 0 means run until Ctrl-C")
    p.add_argument("--steady-running",type=int,default=None,help="mark steady when every engine has this RUNNING count")
    p.add_argument("--steady-seconds",type=float,default=5.0)
    p.add_argument("--tag",default="")
    p.add_argument("--outdir",default=None)
    a=p.parse_args()
    if a.interval<=0 or a.timeout<=0 or a.duration<0: p.error("invalid interval/timeout/duration")
    out=Path(a.outdir or ("vllm_metrics_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S")))
    out.mkdir(parents=True,exist_ok=True)
    cols=["wall_time","elapsed_s","tag","target","model_name","engine","scrape_ms",
          "generation_total","generation_delta","interval_s","generation_tps",
          "running","waiting","kv_cache_usage","per_running_request_tps_est",
          "throughput_implied_tpot_ms",
          "itl_count_delta","itl_mean_ms","itl_p50_ms","itl_p90_ms","itl_p95_ms","itl_p99_ms",
          "request_tpot_count_delta","request_tpot_mean_ms","request_tpot_p50_ms",
          "request_tpot_p90_ms","request_tpot_p95_ms","request_tpot_p99_ms","steady"]
    prev, prevtime = {}, {}
    stable_since, prev_steady, stop = None, False, False
    start=time.monotonic(); tick=start
    agg={}
    def halt(sig,frame):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGINT,halt)
    if hasattr(signal,"SIGTERM"): signal.signal(signal.SIGTERM,halt)
    with (out/"samples.csv").open("w",newline="",encoding="utf-8") as cf, \
         (out/"raw_metrics.jsonl").open("w",encoding="utf-8") as rf, \
         (out/"errors.jsonl").open("w",encoding="utf-8") as ef:
        w=csv.DictWriter(cf,fieldnames=cols); w.writeheader()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.target)) as pool:
            while not stop:
                futures=[pool.submit(scrape,n,u,a.timeout) for n,u in a.target]
                results=[f.result() for f in futures]
                good=[x for x in results if x[5] is None]
                engines=[]
                for n,u,snap,ts,ms,err,body in results:
                    if err:
                        ef.write(json.dumps({"time":datetime.datetime.now().astimezone().isoformat(),"target":n,"error":err})+"\n"); ef.flush()
                        print(f"[WARN] {n}: {err}",file=sys.stderr); continue
                    for (mn,labs),x in snap.items():
                        if mn.startswith("vllm:"):
                            rf.write(json.dumps({"target":n,"time":datetime.datetime.now().astimezone().isoformat(),
                                "metric":mn,"labels":dict(labs),"value":x},ensure_ascii=False)+"\n")
                    rf.flush()
                    keys=set()
                    for mn,labs in snap:
                        if mn in GEN+(RUN,WAIT,KV):
                            d=dict(labs)
                            if "engine" in d: keys.add(tuple(sorted(d.items())))
                    old_snap = prev.get(n, {})
                    for labs in keys:
                        now_gen = val(snap, GEN, labs)
                        old_gen = val(old_snap, GEN, labs)
                        gen_delta = (now_gen-old_gen) if now_gen is not None and old_gen is not None and now_gen >= old_gen else 0
                        engines.append((n,labs,val(snap,RUN,labs),val(snap,WAIT,labs),gen_delta))
                steady=None
                if a.steady_running is not None:
                    # Require both the expected scheduler occupancy and ongoing
                    # token production on every observed engine.
                    ok=bool(engines) and all(r==a.steady_running and (ww or 0)==0 and gd>0
                                             for _,_,r,ww,gd in engines)
                    now=max((x[3] for x in good),default=time.monotonic())
                    if ok:
                        if stable_since is None: stable_since=now
                        steady=now-stable_since>=a.steady_seconds
                    else:
                        stable_since=None; steady=False

                for n,u,snap,ts,ms,err,body in results:
                    if err: continue
                    old=prev.get(n,{})
                    dt_s=ts-prevtime[n] if n in prevtime else 0
                    keys=set()
                    for mn,labs in snap:
                        if mn in GEN+(RUN,WAIT,KV):
                            d=dict(labs)
                            if "engine" in d: keys.add(tuple(sorted(d.items())))
                    for labs in sorted(keys):
                        d=dict(labs); model=d.get("model_name",""); eng=d.get("engine","?")
                        total=val(snap,GEN,labs); oldtotal=val(old,GEN,labs)
                        delta=tps=None
                        if total is not None and oldtotal is not None and dt_s>0 and total>=oldtotal:
                            delta=total-oldtotal; tps=delta/dt_s
                        running=val(snap,RUN,labs); waiting=val(snap,WAIT,labs); kv=val(snap,KV,labs)
                        per=tps/running if tps is not None and running and running>0 else None
                        implied=1000/per if per and per>0 else None
                        h={}
                        for fam,prefix in ((HISTS[0],"itl"),(HISTS[1],"request_tpot")):
                            x=hist_delta(snap,old,fam,labs)
                            for k,v in x.items(): h[prefix+("_count_delta" if k=="count" else "_"+k)]=v
                        row={"wall_time":datetime.datetime.now().astimezone().isoformat(timespec="milliseconds"),
                             "elapsed_s":ts-start,"tag":a.tag,"target":n,"model_name":model,"engine":eng,
                             "scrape_ms":ms,"generation_total":total,"generation_delta":delta,"interval_s":dt_s or None,
                             "generation_tps":tps,"running":running,"waiting":waiting,"kv_cache_usage":kv,
                             "per_running_request_tps_est":per,"throughput_implied_tpot_ms":implied,
                             "steady":steady if steady is not None else ""}
                        row.update(h); w.writerow(row)
                        print(f"{n}/E{eng} run={running} wait={waiting} TPS={f'{tps:.1f}' if tps is not None else '-'} "
                              f"per_req={f'{per:.1f}' if per is not None else '-'} "
                              f"implied_TPOT={f'{implied:.1f}ms' if implied is not None else '-'} "
                              f"ITLmean={f'{h.get('itl_mean_ms'):.1f}ms' if h.get('itl_mean_ms') is not None else '-'} "
                              f"reqTPOTp50={f'{h.get('request_tpot_p50_ms'):.1f}ms' if h.get('request_tpot_p50_ms') is not None else '-'} "
                              f"steady={steady}")
                        if steady and prev_steady and dt_s>0:
                            key=(n,model,eng)
                            z=agg.setdefault(key,{"time":0.0,"tokens":0.0,"active_req_s":0.0,"itl_count":0.0,
                                "itl_sum":0.0,"tpot_count":0.0,"tpot_sum":0.0})
                            if delta is not None:
                                z["time"]+=dt_s; z["tokens"]+=delta; z["active_req_s"]+=dt_s*(running or 0)
                            if h.get("itl_count_delta",0)>0:
                                z["itl_count"]+=h["itl_count_delta"]; z["itl_sum"]+=h["itl_mean_ms"]*h["itl_count"]/1000
                            if h.get("request_tpot_count_delta",0)>0:
                                z["tpot_count"]+=h["request_tpot_count_delta"]; z["tpot_sum"]+=h["request_tpot_mean_ms"]*h["request_tpot_count"]/1000
                    prev[n]=snap; prevtime[n]=ts
                cf.flush()
                prev_steady=bool(steady)
                if a.duration and time.monotonic()-start>=a.duration: break
                tick+=a.interval; time.sleep(max(0,tick-time.monotonic()))

    summary={"tag":a.tag,"sampling_interval_s":a.interval,"steady_running":a.steady_running,
             "steady_seconds":a.steady_seconds,"engines":[]}
    for (target,model,engine),z in sorted(agg.items()):
        per=z["tokens"]/z["active_req_s"] if z["active_req_s"]>0 else None
        summary["engines"].append({"target":target,"model_name":model,"engine":engine,
            "steady_seconds":z["time"],"generation_tokens":z["tokens"],
            "aggregate_tps":z["tokens"]/z["time"] if z["time"]>0 else None,
            "throughput_per_running_request_tps_est":per,
            "throughput_implied_tpot_ms":1000/per if per else None,
            "server_itl_count":z["itl_count"],
            "server_itl_mean_ms":1000*z["itl_sum"]/z["itl_count"] if z["itl_count"] else None,
            "completed_request_tpot_count":z["tpot_count"],
            "completed_request_tpot_mean_ms":1000*z["tpot_sum"]/z["tpot_count"] if z["tpot_count"] else None})
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print("\nFiles written to",out)
    print("  samples.csv       per-scrape per-engine derived metrics")
    print("  raw_metrics.jsonl raw vLLM Prometheus samples")
    print("  errors.jsonl      scrape errors")
    print("  summary.json      steady-window aggregates")
    if a.steady_running is not None and not agg:
        print("WARNING: no steady aggregate; check RUNNING/WAITING condition and sampler timing.")

if __name__=="__main__": main()

