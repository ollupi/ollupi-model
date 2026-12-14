"""用合成输入检查本机 Splash 的流式响应、缓存和工具参数。不会执行工具。"""
import json, time, urllib.request, urllib.error, sys
url = 'http://127.0.0.1:9931/v1/chat/completions'
def run(text, tool=False):
    body = dict(model='qwen4', messages=[dict(role='user', content=text)],
                max_tokens=1024 if tool else 128, stream=True, stream_options=dict(include_usage=True),
                temperature=0, reasoning_effort='high' if tool else 'none')
    if tool:
        body.update(tools=[dict(type='function', function=dict(name='lookup',description='Look up an item by key.',
            parameters=dict(type='object',properties=dict(key=dict(type='string')),required=['key'])))],
            tool_choice='auto', parallel_tool_calls=True)
    t=time.monotonic()
    first=None
    answer=name=args=''
    usage={}
    req=urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=900) as stream:
            for line in stream:
                if not line.startswith(b'data:'):continue
                data=line[5:].strip()
                if data==b'[DONE]':break
                chunk=json.loads(data)
                if 'error' in chunk:raise ValueError(chunk['error'])
                usage=chunk.get('usage') or usage
                for choice in chunk.get('choices',[]):
                    d=choice.get('delta',{})
                    answer+=d.get('content') or ''
                    for call in d.get('tool_calls',[]):
                        f=call.get('function',{})
                        name+=f.get('name') or ''
                        args+=f.get('arguments') or ''
                    if first is None and (answer or name):first=time.monotonic()-t
            else:raise EOFError('missing DONE')
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read()[:500]) from e
    print(dict(first=first,total=time.monotonic()-t,answer=answer,name=name,args=args,usage=usage),flush=True)
    if tool:
        assert name=='lookup' and json.loads(args)=={'key':'apple'}
    else:
        assert 'OK' in answer
if __name__=='__main__':
    prefix=' test'*int(sys.argv[1] if len(sys.argv)>1 else '2048')
    for suffix in ['Reply with OK only.', 'Now reply with OK only.']:
        run(prefix+'\n'+suffix)
    run('Call lookup with key apple. Do not reply with text.', True)
