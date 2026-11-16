"""Barrier-only fixed-route proxy using the branch's D-first rendezvous."""
import argparse
import asyncio
import copy
import json
from contextlib import asynccontextmanager
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse


def create_app(routes, public_url, timeout=600, transport=None):
    pending={}
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=timeout,trust_env=False,transport=transport) as client:
            app.state.client=client
            yield
    app=FastAPI(lifespan=lifespan)
    @app.get('/pd/routing')
    async def routing():
        result=dict(policy='explicit-endpoint-rank',backend_rank_headers=False)
        for role in ('prefill','decode'):
            result[role]=[]
            for rank,url in enumerate(routes[role]):
                try:available=(await app.state.client.get(url+'/health')).is_success
                except httpx.HTTPError:available=False
                result[role].append(dict(rank=rank,url=url,available=available))
        return result
    @app.post('/v1/metaserver')
    async def metadata(request:Request):
        data=await request.json();entry=pending.get(data.get('request_id'))
        if entry is None:raise HTTPException(404,'unknown rendezvous request')
        if not data.get('kvaf_generation'):raise HTTPException(400,'missing generation')
        if entry['metadata'] is not None and entry['metadata']!=data:
            raise HTTPException(409,'rendezvous changed')
        entry['metadata']=data
        if entry['task'] is None:
            payload=copy.deepcopy(entry['payload'])
            payload.update(stream=False,max_tokens=1,min_tokens=1)
            payload.pop('stream_options',None)
            payload['kv_transfer_params']=dict(data,benchmark_barrier=entry['barrier'])
            async def prefill():
                response=await app.state.client.post(routes['prefill'][entry['rank']]+'/v1/completions',
                    json=payload,headers=entry['headers'])
                response.raise_for_status()
            entry['task']=asyncio.create_task(prefill())
        await asyncio.shield(entry['task'])
        return {'status':'ok'}
    @app.post('/v1/completions')
    async def completions(request:Request):
        payload=await request.json()
        barrier=(payload.get('kv_transfer_params') or {}).get('benchmark_barrier')
        if not barrier:raise HTTPException(400,'this proxy requires decode-barrier requests')
        try:
            rank=int(request.headers['X-PD-Decode-Rank'])
            assert rank==int(request.headers['X-PD-Prefill-Rank']) and 0<=rank<len(routes['decode'])
            rid=barrier['request_id'];assert rid==request.headers['X-Request-Id']
            assert isinstance(payload['prompt'],list) and all(type(v)is int for v in payload['prompt'])
            assert payload.get('n',1)==1 and payload.get('stream') is True
        except (KeyError,ValueError,AssertionError):raise HTTPException(400,'invalid rank/request/token prompt')
        external='cmpl-'+rid+'-0'
        if external in pending:raise HTTPException(409,'duplicate request')
        headers={'X-Request-Id':rid}
        if request.headers.get('Authorization'):headers['Authorization']=request.headers['Authorization']
        entry=dict(payload=copy.deepcopy(payload),rank=rank,headers=headers,barrier=barrier,metadata=None,task=None)
        pending[external]=entry
        payload['kv_transfer_params']=dict(do_remote_prefill=True,do_remote_decode=False,
            metaserver=public_url.rstrip('/')+'/v1/metaserver',benchmark_barrier=barrier)
        async def output():
            try:
                async with asyncio.timeout(timeout):
                    async with app.state.client.stream('POST',routes['decode'][rank]+'/v1/completions',
                            json=payload,headers=headers) as response:
                        response.raise_for_status()
                        async for chunk in response.aiter_bytes():
                            if entry['task'] and entry['task'].done():entry['task'].result()
                            yield chunk
                    if entry['task'] is None:raise RuntimeError('D never performed rendezvous')
                    await entry['task']
            except Exception as exc:
                yield ('data: '+json.dumps({'error':type(exc).__name__+': '+str(exc)})+'\n\n').encode()
            finally:
                if entry['task'] and not entry['task'].done():
                    entry['task'].cancel();await asyncio.gather(entry['task'],return_exceptions=True)
                pending.pop(external,None)
        return StreamingResponse(output(),media_type='text/event-stream',headers={
            'X-PD-Prefill-Rank':str(rank),'X-PD-Decode-Rank':str(rank)})
    return app


def main():
    p=argparse.ArgumentParser();p.add_argument('--routes',type=Path,required=True)
    p.add_argument('--public-url',required=True);p.add_argument('--host',default='0.0.0.0')
    p.add_argument('--port',type=int,default=1999);p.add_argument('--timeout',type=float,default=600)
    a=p.parse_args();routes=json.loads(a.routes.read_text())
    if not routes['prefill'] or len(routes['prefill'])!=len(routes['decode']):p.error('P/D counts must match')
    for role in ('prefill','decode'):
        if len(set(routes[role]))!=len(routes[role]):p.error('one distinct HTTP endpoint per rank required')
    import uvicorn
    uvicorn.run(create_app(routes,a.public_url,a.timeout),host=a.host,port=a.port)
if __name__=='__main__':main()
