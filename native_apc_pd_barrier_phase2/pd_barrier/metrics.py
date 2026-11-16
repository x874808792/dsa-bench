"""Scheduler host observations; never infer device timing or SSE token counts."""
import csv
import html
import json
from collections import Counter


def percentile(values, q):
    if not values:
        return None
    v = sorted(values)
    x = (len(v)-1)*q
    i = int(x)
    return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(x-i)


def summarize(manifest, events, trim=0.1):
    if not 0 <= trim < .5:
        raise ValueError('invalid window trim')
    result = dict(metric_source='scheduler_output_observed', batch_status='UNAVAILABLE',
                  global_decode_tps=None, per_rank={}, warnings=[], mtp_acceptance=None,
                  mtp_note='Draft acceptance counters not collected.', device_execution_timing=None,
                  transfer_stage_timing=None, window_trim_each_end=trim)
    groups, spans, domains = {}, {}, set()
    for rank in range(manifest['dp']):
        rows = sorted([e for e in events if e['event']=='D_DECODE_STEP' and e['decode_rank']==rank], key=lambda e:e['step_seq'])
        groups[rank] = rows
        totals = {rid:0 for rid,r in manifest['requests'].items() if r==rank}
        first,last={},{}
        error = None
        prior = -1
        for seq,row in enumerate(rows,1):
            stamp = row['source_timestamp_monotonic_ns']
            if row['step_seq']!=seq or stamp < prior:
                error='missing/duplicate step or nonmonotonic timestamp';break
            prior=stamp
            if set(row['counts']) != set(row['deltas']) or row['batch_size'] != len(row['counts']):
                error='inconsistent batch counts';break
            for rid,count in row['counts'].items():
                delta=row['deltas'][rid]
                if rid not in totals or delta<0 or count!=totals[rid]+delta:
                    error='nonconsecutive output counts';break
                totals[rid]=count
                if delta:
                    first.setdefault(rid,stamp);last[rid]=stamp
            domains.add(row.get('host_clock_domain'))
        if error or not rows or any(v!=manifest['output_tokens'] for v in totals.values()):
            result['per_rank'][str(rank)]={'status':'UNAVAILABLE','reason':error or 'incomplete output telemetry'}
        else:
            spans[rank]=(max(first.values()),min(last.values()))
    common=len(spans)==manifest['dp'] and len(domains)==1 and None not in domains
    bounds=(max((v[0] for v in spans.values()), default=0),min((v[1] for v in spans.values()), default=0))
    if not common:
        result['warnings'].append('No verified common host clock or incomplete ranks: global TPS unavailable.')
    available=[]
    for rank,span in spans.items():
        start,end=bounds if common else span
        margin=(end-start)*trim
        start,end=start+margin,end-margin
        rows=groups[rank]
        pairs=[(a,b) for a,b in zip(rows,rows[1:]) if start<=a['source_timestamp_monotonic_ns']<b['source_timestamp_monotonic_ns']<=end]
        if end<=start or not pairs:
            result['per_rank'][str(rank)]={'status':'UNAVAILABLE','reason':'no complete observation intervals in window'};continue
        histogram=Counter(r['batch_size'] for r in rows if start<=r['source_timestamp_monotonic_ns']<=end)
        tokens=0;samples=[]
        for a,b in pairs:
            dt=(b['source_timestamp_monotonic_ns']-a['source_timestamp_monotonic_ns'])/1e6
            for rid,delta in b['deltas'].items():
                tokens+=delta
                if delta and rid in a['counts']:
                    samples.append(dt/delta)
        duration=(end-start)/1e9
        value=dict(status='AVAILABLE',window_scope='common' if common else 'rank-local',
                   window_start_monotonic_ns=start,window_end_monotonic_ns=end,
                   duration_seconds=duration,output_tokens_in_complete_intervals=tokens,
                   decode_tps=tokens/duration,target_batch=manifest['batch'],
                   batch_target_met=set(histogram)=={manifest['batch']},batch_histogram_steps=dict(histogram),
                   target_batch_step_fraction=histogram[manifest['batch']]/sum(histogram.values()),
                   tpot_observation_normalized_ms=dict(mean=sum(samples)/len(samples) if samples else None,
                       p50=percentile(samples,.5),p95=percentile(samples,.95),p99=percentile(samples,.99)))
        result['per_rank'][str(rank)]=value;available.append(value)
    if len(available)==manifest['dp']:
        result['batch_status']='TARGET_MET' if all(v['batch_target_met'] for v in available) else 'TARGET_NOT_MET'
        if common:
            result['global_decode_tps']=sum(v['decode_tps'] for v in available)
    elif available:
        result['batch_status']='PARTIAL_TELEMETRY'
    if any(not v['batch_target_met'] for v in available):
        result['warnings'].append('未在测量窗口内持续达到目标 batch；性能数据已保留。')
    result['tpot_note']='Adjacent scheduler-output interval / committed output tokens; MTP token emission times are unavailable. Percentiles describe normalized observation intervals.'
    return result


def write_reports(directory,report):
    with (directory/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['rank','status','target_batch','batch_target_met','decode_tps','duration_seconds','reason'],extrasaction='ignore')
        w.writeheader()
        for rank,v in report.get('performance',{}).get('per_rank',{}).items():
            w.writerow(dict(rank=rank,**v))
    body=html.escape(json.dumps(report,ensure_ascii=False,indent=2))
    (directory/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>PD benchmark</title><h1>Phase 2</h1><p>BS 未达标保留数据。计时来源：Scheduler host observation。</p><pre>'+body+'</pre>')
