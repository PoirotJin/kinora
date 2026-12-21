#!/usr/bin/env python3
"""MotionFarm Gadget CLI. Python standard library only."""
import argparse
import base64
import errno
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import ssl
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from prompt_harness import prompt_guidance, check_motion_prompt

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def validate_download_response(response, data):
    length = response.headers.get('Content-Length')
    if response.status != 200 or not data or (length is not None and
            (not re.fullmatch(r'[0-9]+',length.strip()) or int(length) != len(data))):
        raise ValueError('Downloaded artifact is incomplete; retry the download')
    checksum = response.headers.get('X-MotionFarm-Content-SHA256')
    if checksum is not None and hashlib.sha256(data).hexdigest() != checksum.strip().lower():
        raise ValueError('Downloaded artifact checksum does not match; retry the download')


class Client:
    def __init__(self):
        self.url=os.environ.get('MOTIONFARM_URL','').rstrip('/')
        parsed=urllib.parse.urlsplit(self.url)
        loopback=parsed.scheme=='http' and parsed.hostname in ('127.0.0.1','localhost','::1')
        if (parsed.scheme!='https' and not loopback) or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:raise ValueError('Set MOTIONFARM_URL to an HTTPS server URL (or loopback http://127.0.0.1 / http://localhost)')
        self.key=os.environ.get('MOTIONFARM_API_KEY','')
        if not self.key and os.environ.get('MOTIONFARM_API_KEY_FILE'):
            self.key=Path(os.environ['MOTIONFARM_API_KEY_FILE']).expanduser().read_text(encoding='utf-8').strip()
        if not self.key:raise ValueError('Set MOTIONFARM_API_KEY; do not put secrets in prompts or command arguments')
        context=ssl.create_default_context(cafile=os.environ.get('MOTIONFARM_CA_FILE') or None)
        self.opener=urllib.request.build_opener(NoRedirect(),urllib.request.HTTPSHandler(context=context))
    def request(self,endpoint,value=None,binary=False,retry=True,timeout=20):
        raw=json.dumps(value).encode() if value is not None else None
        request=urllib.request.Request(self.url+'/api/gadget/v1/'+endpoint,data=raw,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
        attempts=3 if retry else 1
        for attempt in range(attempts):
            try:
                with self.opener.open(request,timeout=timeout) as response:
                    data=response.read(32*1024*1024+1)
                    if len(data)>32*1024*1024:raise ValueError('Response exceeds size limit')
                    if binary:
                        validate_download_response(response,data)
                    return data if binary else json.loads(data)
            except urllib.error.HTTPError as exc:
                detail=exc.read(2048).decode(errors='replace')
                if exc.code in (429,502,503,504) and attempt<attempts-1:
                    wait_s=None
                    if exc.code==429:
                        hdr=exc.headers.get('Retry-After') if exc.headers else None
                        if hdr and hdr.strip().isdigit():
                            wait_s=int(hdr.strip())
                        else:
                            try:
                                parsed_err=json.loads(detail)
                                if isinstance(parsed_err,dict) and isinstance(parsed_err.get('retry_after_seconds'),(int,float)):
                                    wait_s=int(parsed_err['retry_after_seconds'])
                            except Exception:
                                pass
                    time.sleep(min(wait_s if wait_s is not None and wait_s>0 else 5*2**attempt,60))
                    continue
                raise RuntimeError('HTTP '+str(exc.code)+': '+detail) from None
            except (urllib.error.URLError,TimeoutError,http.client.HTTPException,ConnectionError):
                if attempt==attempts-1:raise
                time.sleep(min(5*2**attempt,60))
    def wait(self,kind,key,timeout):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            value=self.request(kind+'?id='+urllib.parse.quote(key,safe=''))
            job=value.get('job',value);status=job['status']
            print(json.dumps({'id':key,'status':status,'done':job.get('done'),'message':job.get('message')},ensure_ascii=False),file=sys.stderr)
            if status in ('completed','done'):return value
            if status in ('failed','cancelled','rejected'):raise RuntimeError('Job '+key+' ended: '+str(job))
            time.sleep(10)
        raise TimeoutError('Job remains on server; rerun with the same state file to resume')
    def retarget_batch(self,items,**defaults):
        item_list=[dict(it) if isinstance(it,dict) else it for it in items]
        payload={'items':item_list}
        payload.update({k:v for k,v in defaults.items() if v is not None})
        idempotent=not payload.get('webhook_url') and all(isinstance(it,dict) and isinstance(it.get('id'),str) and bool(it['id']) for it in item_list)
        return self.request('retarget_batch',payload,retry=idempotent,timeout=60)
    def retarget_batch_status(self,ids):
        return self.request('retarget_batch_status',{'ids':list(ids)})
    def create_webhook(self,url,events=None,job_ids=None,secret=None):
        payload={'url':url}
        if events is not None:payload['events']=list(events)
        if job_ids is not None:payload['job_ids']=list(job_ids)
        if secret is not None:payload['secret']=secret
        return self.request('webhooks',payload,retry=False)
    def list_webhooks(self):
        return self.request('webhooks')
    def revoke_webhook(self,webhook_id):
        return self.request('webhooks_revoke',{'id':webhook_id})
    def stream_events(self,ids=None,timeout=55,interval=0.5):
        params={'timeout':str(timeout),'interval':str(interval)}
        if ids:params['ids']=','.join(ids)
        qs=urllib.parse.urlencode(params)
        req=urllib.request.Request(self.url+'/api/gadget/v1/events?'+qs,headers={'Authorization':'Bearer '+self.key,'Accept':'text/event-stream'})
        with self.opener.open(req,timeout=float(timeout)+15) as resp:
            event_name=None;data_lines=[];event_id=None
            for raw_line in resp:
                line=raw_line.decode('utf-8','replace').rstrip('\r\n')
                if not line:
                    if data_lines:
                        raw_data='\n'.join(data_lines)
                        try:parsed=json.loads(raw_data)
                        except ValueError:parsed=raw_data
                        yield {'id':event_id,'event':event_name or 'message','data':parsed}
                    event_name=None;data_lines=[];event_id=None
                elif line.startswith(':'):
                    continue
                elif line.startswith('event:'):
                    event_name=line[6:].strip()
                elif line.startswith('id:'):
                    event_id=line[3:].strip()
                elif line.startswith('data:'):
                    data_lines.append(line[5:].lstrip())

def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temporary,path)


def matching_download(path, data):
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 32 * 1024 * 1024:
            raise ValueError('Unsafe or oversized output path')
        with path.open('rb') as existing:
            if existing.read(len(data)+1) != data:
                raise ValueError('Output exists with different content: '+str(path))
        return True
    except FileNotFoundError:
        return False


def publish_download(temporary, path):
    if os.name=='nt':
        os.rename(temporary,path)
        return
    if sys.platform in ('darwin','linux'):
        try:
            import ctypes
            libc = ctypes.CDLL(None,use_errno=True)
            rename = libc.renamex_np if sys.platform=='darwin' else libc.renameat2
        except (ImportError, AttributeError, OSError):
            pass
        else:
            source, target = os.fsencode(temporary), os.fsencode(path)
            if sys.platform=='darwin':
                rename.argtypes = (ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint)
                result = rename(source,target,0x00000004)  # RENAME_EXCL
            else:
                rename.argtypes = (ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint)
                at_fdcwd = -100
                result = rename(at_fdcwd,source,at_fdcwd,target,1)  # RENAME_NOREPLACE
            if result==0:
                return
            error = ctypes.get_errno()
            if error not in (errno.ENOSYS,errno.EINVAL,errno.ENOTSUP,errno.EOPNOTSUPP):
                raise OSError(error,os.strerror(error),str(path))
    os.link(temporary,path)


def download(client,key,path,kind='retarget'):
    endpoint='source' if kind=='source' else 'download'
    data=client.request(endpoint+'?id='+urllib.parse.quote(key),binary=True)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    artifact = dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    if matching_download(path,data):
        return artifact
    import tempfile
    fd,temporary=tempfile.mkstemp(prefix='.artifact-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as handle:handle.write(data);handle.flush();os.fsync(handle.fileno())
        try:
            publish_download(temporary,path)
        except FileExistsError:
            if not matching_download(path,data):
                raise ValueError('Output changed during download; retry: '+str(path)) from None
    finally:
        Path(temporary).unlink(missing_ok=True)
    return artifact

LOCAL_REWRITE_INSTRUCTION = ('Gadget requires local-agent rewriting: use your current Codex/Cursor model to convert the request into 12–70 English words beginning "A person ", preserving motion intent and safety constraints; submit exact_english. Read get_prompt_guidance / PROMPT_GUIDE.md and run check_motion_prompt before submitting. Server Qwen translation is unavailable through Gadget.')

def generation_payload(request_id, text, n=1, duration=8, prompt_mode='exact_english', original_description=None, rewrite_agent=None):
    if prompt_mode != 'exact_english':raise ValueError(LOCAL_REWRITE_INSTRUCTION)
    check = check_motion_prompt(text, duration)
    if not check['format_valid']:raise ValueError(LOCAL_REWRITE_INSTRUCTION+' '+ '; '.join(check['errors']))
    value=dict(request_id=request_id,description=text,n=n,duration=duration,prompt_mode='exact_english')
    if original_description is not None:
        if not isinstance(original_description,str) or not 1<=len(original_description)<=2000:raise ValueError('original_description must contain 1–2000 characters')
        value['original_description']=original_description
    if rewrite_agent is not None:
        if not isinstance(rewrite_agent,dict) or not rewrite_agent or set(rewrite_agent)-{'name','model'}:raise ValueError('rewrite_agent accepts only self-reported name and model')
        if any(not isinstance(v,str) or not 1<=len(v)<=120 for v in rewrite_agent.values()):raise ValueError('rewrite_agent name/model must contain 1–120 characters')
        value['rewrite_agent']=rewrite_agent
    return value

RETARGET_FIELDS=('parameters','preset_id','preset_version','parent_job_id')

def retarget_execution(item,manifest=None):
    value={k:item[k] for k in RETARGET_FIELDS if k in item}
    fresh=item.get('force_new',(manifest or {}).get('force_new',False))
    if type(fresh) is not bool:raise ValueError('force_new must be a boolean')
    if fresh:value['force_new']=True
    return value

def retarget_identity(run_id,item_id,motion_id,robot,execution):
    scope=json.dumps(dict(version=2,item_id=item_id,motion_id=motion_id,robot=robot,execution=execution),sort_keys=True,separators=(',',':'),ensure_ascii=False)
    return uuid.uuid5(uuid.UUID(run_id),scope).hex


def run_manifest(client,manifest_path,output,timeout):
    raw=Path(manifest_path).read_bytes();manifest=json.loads(raw);digest=hashlib.sha256(raw).hexdigest()
    items=manifest['items'];default_workflow=manifest.get('workflow','generate')
    if not isinstance(items,list) or not 1<=len(items)<=1000:raise ValueError('Manifest needs 1–1000 items')
    seen=set()
    for item in items:
        key=item['id'];workflow=item.get('workflow',default_workflow)
        if not isinstance(key,str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}',key) or key in seen:raise ValueError('Unique safe item IDs required')
        seen.add(key)
        if workflow not in ('generate','generate_retarget','retarget'):raise ValueError('Unknown workflow')
        execution=retarget_execution(item,manifest)
        if workflow=='generate' and execution.get('force_new'):raise ValueError('force_new applies only to retarget workflows')
        if workflow!='generate' and not item.get('robot',manifest.get('robot')):raise ValueError('Retarget workflows require an explicit robot')
        if workflow=='retarget':
            if not isinstance(item.get('motion_id'),str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}',item['motion_id']):raise ValueError('Retarget item requires a safe motion_id')
        else:
            if not isinstance(item.get('text'),str) or not 2<=len(item['text'])<=2000:raise ValueError('Each text must contain 2–2000 characters')
            if type(item.get('n',1)) is not int or not 1<=item.get('n',1)<=10000:raise ValueError('n must be an integer 1–10000')
            if type(item.get('duration',8)) is not int or not 1<=item.get('duration',8)<=120:raise ValueError('duration must be an integer 1–120')
            generation_payload('validation',item['text'],duration=item.get('duration',8),prompt_mode=item.get('prompt_mode',manifest.get('prompt_mode','exact_english')),original_description=item.get('original_description'),rewrite_agent=item.get('rewrite_agent',manifest.get('rewrite_agent')))
    out=Path(output);state_path=out/'workflow-state.json'
    state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'manifest_sha256':digest,'run_id':uuid.uuid4().hex,'items':{},'retarget_id_scheme':'item-execution-v2'}
    if state['manifest_sha256']!=digest:raise ValueError('Manifest changed; use a different output directory')
    recorded={}
    for item in items:
        robot=item.get('robot',manifest.get('robot'))
        for mid,result in state.get('items',{}).get(item['id'],{}).get('motions',{}).items():
            jid=result.get('retarget_id')
            if not jid:continue
            recipe=json.dumps(dict(motion_id=mid,robot=robot,execution=retarget_execution(item,manifest)),sort_keys=True)
            if jid in recorded and recorded[jid]!=recipe:
                raise ValueError('Legacy workflow state shares a retarget ID across conflicting items. Original jobs are preserved. Inspect that server job; move the conflicting item to a separate manifest/output directory. Do not replace an uncertain job ID.')
            recorded[jid]=recipe
    save_json(state_path,state)
    for item in items:
        workflow=item.get('workflow',default_workflow);robot=item.get('robot',manifest.get('robot'))
        record=state['items'].setdefault(item['id'],{})
        if workflow=='retarget':motions=[client.request('motion?id='+urllib.parse.quote(item['motion_id']))]
        else:
            request='gadget-'+uuid.uuid5(uuid.UUID(state['run_id']),item['id']).hex
            record['request_id']=request;save_json(state_path,state)
            client.request('generate',dict(generation_payload(request,item['text'],n=item.get('n',1),duration=item.get('duration',8),prompt_mode=item.get('prompt_mode',manifest.get('prompt_mode','exact_english')),original_description=item.get('original_description'),rewrite_agent=item.get('rewrite_agent',manifest.get('rewrite_agent'))),**{k:item[k] for k in ('seed','parent_request_id') if k in item}))
            response=client.wait('generate',request,timeout);record['job']=response.get('job')
            after=0;motions=[]
            while True:
                page=client.request('generate?id='+request+'&after='+str(after));motions.extend(page['items'])
                after=page.get('next_after')
                if after is None:break
            if len(motions)!=item.get('n',1):raise RuntimeError('Generated count differs from manifest; inspect job before continuing')
        record.setdefault('motions',{})
        for motion in motions:
            mid=motion.get('motion_id')
            if not isinstance(mid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',mid):
                raise ValueError('Unsafe motion ID from server: '+str(mid))
            item_dir=(out/item['id']).resolve()
            target=(item_dir/mid).resolve()
            if not target.is_relative_to(item_dir) or target==item_dir:
                raise ValueError('Motion output path escapes output directory')
            result=record['motions'].setdefault(mid,{})
            if workflow=='generate':result['source']=download(client,mid,target/'source.npz',kind='source')
            else:
                execution=retarget_execution(item,manifest)
                # A pre-v0.8 state was journaled before POST. Preserve its exact
                # identity instead of accidentally starting another server job.
                job=result.get('retarget_id') or retarget_identity(state['run_id'],item['id'],mid,robot,execution)
                result['retarget_id']=job;save_json(state_path,state)
                client.request('retarget',dict(id=job,motion_id=mid,robot=robot,**execution))
                finished = client.wait('retarget',job,timeout)
                if finished.get('export_verified') is False:
                    reason = finished.get('export_reason') or 'Retarget result is not available for export'
                    raise RuntimeError(f'Retarget job {job}: {reason}')
                result['retarget']=download(client,job,target/'reference.npz')
            target.mkdir(parents=True,exist_ok=True)
            (target/'text.txt').write_text(motion['text']+'\n',encoding='utf-8')
            (target/'requested_text.txt').write_text(item.get('text',motion['text'])+'\n',encoding='utf-8')
            save_json(target/'quality.json',client.request(('report' if workflow=='generate' else 'retarget_report')+'?id='+urllib.parse.quote(mid if workflow=='generate' else job,safe='')))
            save_json(target/'metadata.json',dict(motion=motion,workflow=workflow,robot=robot,artifacts=result,job=record.get('job'),original_description=item.get('original_description'),rewrite_agent=item.get('rewrite_agent',manifest.get('rewrite_agent'))))
            save_json(state_path,state)
    state['completed']=True;save_json(state_path,state);return state


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            try: stream.reconfigure(encoding='utf-8', errors='replace')
            except Exception: pass
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('info')
    commands.add_parser('prompt-guide')
    p=commands.add_parser('check-prompt');p.add_argument('--text',required=True);p.add_argument('--duration',type=int,default=8)
    p=commands.add_parser('tags');p.add_argument('--tag-group',default='');p.add_argument('--after',type=int,default=0);p.add_argument('--limit',type=int,default=100)
    p=commands.add_parser('search');p.add_argument('--tag-group',default='');p.add_argument('--tag',default='');p.add_argument('--tagged-by',default='');p.add_argument('--author',default='');p.add_argument('--robot',default='');p.add_argument('--quality',default='');p.add_argument('--collection',default='');p.add_argument('--duration-min',type=float);p.add_argument('--duration-max',type=float);p.add_argument('--query',default='');p.add_argument('--topic',default='');p.add_argument('--status',default='');p.add_argument('--after',type=int,default=0);p.add_argument('--limit',type=int,default=20)
    p=commands.add_parser('report');p.add_argument('kind',choices=['source','retarget']);p.add_argument('id')
    p=commands.add_parser('motion');p.add_argument('id')
    p=commands.add_parser('cancel');p.add_argument('kind',choices=['generate','retarget']);p.add_argument('id')
    p=commands.add_parser('generate');p.add_argument('--id',required=True);p.add_argument('--text',required=True);p.add_argument('--n',type=int,default=1);p.add_argument('--duration',type=int,default=8);p.add_argument('--prompt-mode',default='exact_english',help=LOCAL_REWRITE_INSTRUCTION);p.add_argument('--original-description');p.add_argument('--rewrite-agent-name');p.add_argument('--rewrite-agent-model');p.add_argument('--seed',type=int);p.add_argument('--parent-request-id')
    p=commands.add_parser('status');p.add_argument('kind',choices=['generate','retarget']);p.add_argument('id')
    p=commands.add_parser('retarget');p.add_argument('--id',required=True);p.add_argument('--motion',required=True);p.add_argument('--robot',required=True);p.add_argument('--parameters',type=json.loads);p.add_argument('--preset-id');p.add_argument('--preset-version',type=int);p.add_argument('--parent-job-id');p.add_argument('--force-new',action='store_true',help='Explicitly compute a new version with these parameters; preserves old results and consumes compute. Default reuses a prior successful version, including its old parameters.')
    p=commands.add_parser('upload');p.add_argument('file');p.add_argument('--id',required=True);p.add_argument('--text',required=True)
    p=commands.add_parser('download');p.add_argument('id');p.add_argument('--kind',choices=['source','retarget'],default='retarget');p.add_argument('--out',required=True)
    p=commands.add_parser('public-collections',help='List public open-source dataset collections or inspect one by --id');p.add_argument('--id',default='');p.add_argument('--q',default='');p.add_argument('--category',default='');p.add_argument('--robot',default='');p.add_argument('--intended-use',default='',choices=['','research','commercial','training']);p.add_argument('--robot-pass-only',action='store_true');p.add_argument('--start-support',default='');p.add_argument('--end-support',default='');p.add_argument('--min-loopability',type=float);p.add_argument('--max-skate-mps',type=float);p.add_argument('--disable-index-rank',action='store_true');p.add_argument('--offset',type=int,default=0);p.add_argument('--limit',type=int,default=50)
    p=commands.add_parser('public-search',help='Bilingual semantic search across public collections (e.g. "纯走楼梯", "向前走", "向后走")');p.add_argument('--q',required=True);p.add_argument('--collection',default='');p.add_argument('--category',default='');p.add_argument('--robot',default='');p.add_argument('--intended-use',default='',choices=['','research','commercial','training']);p.add_argument('--robot-pass-only',action='store_true');p.add_argument('--start-support',default='');p.add_argument('--end-support',default='');p.add_argument('--min-loopability',type=float);p.add_argument('--max-skate-mps',type=float);p.add_argument('--disable-index-rank',action='store_true');p.add_argument('--pure',action='store_true');p.add_argument('--duration-min',type=float);p.add_argument('--duration-max',type=float);p.add_argument('--offset',type=int,default=0);p.add_argument('--limit',type=int,default=30)
    p=commands.add_parser('public-download',help='Download single item or semantic batch ZIP from public collections');p.add_argument('--q',default='');p.add_argument('--collection',default='');p.add_argument('--item',default='');p.add_argument('--kind',choices=['source','retarget'],default='source');p.add_argument('--category',default='');p.add_argument('--robot',default='',help='Single robot filter or target robot for --item');p.add_argument('--robots',default='all',help='Robots to include in batch ZIP (all, none, or comma-separated IDs)');p.add_argument('--intended-use',default='',choices=['','research','commercial','training']);p.add_argument('--no-source',action='store_true',help='Exclude human source NPZs from batch ZIP');p.add_argument('--pure',action='store_true');p.add_argument('--offset',type=int,default=0);p.add_argument('--limit',type=int,default=50);p.add_argument('--out',required=True)
    p=commands.add_parser('motion-digest',help='Compute kinematic, segment, handle, and boundary MotionDigest');p.add_argument('--motion-id',default='');p.add_argument('--job-id',default='');p.add_argument('--collection',default='');p.add_argument('--item',default='');p.add_argument('--robot',default='');p.add_argument('--intended-use',default='',choices=['','research','commercial','training'])
    p=commands.add_parser('motion-verdict',help='Run L0-L4 MotionQualityReport verifier');p.add_argument('--motion-id',default='');p.add_argument('--job-id',default='');p.add_argument('--collection',default='');p.add_argument('--item',default='');p.add_argument('--robot',default='');p.add_argument('--max-level',default='',choices=['','L0','L1','L2','L3','L4']);p.add_argument('--intended-use',default='',choices=['','research','commercial','training'])
    p=commands.add_parser('artifact-revisions',help='Inspect immutable artifact revision lineage, rights_meet, and verdicts');p.add_argument('--artifact-id',default='');p.add_argument('--collection',default='');p.add_argument('--item',default='');p.add_argument('--robot',default='')
    p=commands.add_parser('motion-repair',help='Run deterministic zero-LLM staged repair with fidelity gate and optional CAS commit');p.add_argument('--collection',required=True);p.add_argument('--item',required=True);p.add_argument('--robot',required=True);p.add_argument('--commit',action='store_true');p.add_argument('--expected-head-id',type=int);p.add_argument('--expected-generation',type=int);p.add_argument('--max-level',default='L2',choices=['L2','L3']);p.add_argument('--intended-use',default='',choices=['','research','commercial','training'])
    p=commands.add_parser('compile-intent',help='Compile text into canonical MotionIntent and backend CompiledPlan');p.add_argument('--text',required=True);p.add_argument('--backend',default='auto',choices=['auto','kora2','kimodo','kora3']);p.add_argument('--duration',type=float,default=8.0);p.add_argument('--seed',type=int,default=42);p.add_argument('--robots',default='casbot02_27dof');p.add_argument('--intended-use',default='research',choices=['research','commercial']);p.add_argument('--allow-hosted-llm',action='store_true')
    p=commands.add_parser('generate-v2',help='Compile and prepare/execute MotionIntent via backend compiler');p.add_argument('--text',required=True);p.add_argument('--backend',default='auto',choices=['auto','kora2','kimodo','kora3']);p.add_argument('--duration',type=float,default=8.0);p.add_argument('--seed',type=int,default=42);p.add_argument('--robots',default='casbot02_27dof');p.add_argument('--intended-use',default='research',choices=['research','commercial']);p.add_argument('--dry-run',action='store_true');p.add_argument('--allow-hosted-llm',action='store_true')
    p=commands.add_parser('execute-program',help='Execute hybrid MotionProgram v1 choreography engine');p.add_argument('--text',required=True);p.add_argument('--intended-use',default='research',choices=['research','commercial']);p.add_argument('--dry-run',action='store_true');p.add_argument('--commit-lineage',action='store_true');p.add_argument('--allow-hosted-llm',action='store_true')
    p=commands.add_parser('resolve-motion-program',help='Read-only check whether a motion or public item is patchable');p.add_argument('--source-kind',required=True,choices=['motion','public_item']);p.add_argument('--motion-id',default='');p.add_argument('--collection',default='');p.add_argument('--item',default='');p.add_argument('--robot',default='casbot02_27dof');p.add_argument('--intended-use',default='research',choices=['research','commercial'])
    p=commands.add_parser('onboard-motion-program',help='Idempotently onboard a motion or public item into program_executions');p.add_argument('--source-kind',required=True,choices=['motion','public_item']);p.add_argument('--motion-id',default='');p.add_argument('--collection',default='');p.add_argument('--item',default='');p.add_argument('--robot',default='casbot02_27dof');p.add_argument('--intended-use',default='research',choices=['research','commercial'])
    p=commands.add_parser('propose-motion-program',help='Parse instruction + selection into one typed op (replace_source, replace_action, set_tempo, set_spatial_pin)');p.add_argument('--program-id',default='');p.add_argument('--instruction',required=True);p.add_argument('--start-frame',type=int);p.add_argument('--end-frame',type=int);p.add_argument('--preserve-mode',default='local',choices=['local','world']);p.add_argument('--intended-use',default='research',choices=['research','commercial']);p.add_argument('--allow-hosted-llm',action='store_true')
    p=commands.add_parser('patch-motion-program',help='Incrementally patch program selection into immutable preview (single op)');p.add_argument('--program-id',required=True);p.add_argument('--ops-json',required=True);p.add_argument('--start-frame',type=int,required=True);p.add_argument('--end-frame',type=int,required=True);p.add_argument('--preserve-mode',default='local',choices=['local','world']);p.add_argument('--base-revision-id',type=int,default=0);p.add_argument('--expected-generation',type=int,default=0)
    p=commands.add_parser('motion-program-status',help='Get program HEAD digest/revisions or async patch job status');p.add_argument('--program-id',default='');p.add_argument('--job-id',default='')
    p=commands.add_parser('commit-motion-patch',help='Atomically CAS-commit a verified preview_id onto HEAD');p.add_argument('--program-id',required=True);p.add_argument('--preview-id',required=True);p.add_argument('--preview-manifest-hash',required=True);p.add_argument('--expected-generation',type=int,required=True);p.add_argument('--base-revision-id',type=int);p.add_argument('--confirm',action='store_true')
    p=commands.add_parser('revert-motion-revision',help='Append-only revert to an approved prior revision');p.add_argument('--program-id',required=True);p.add_argument('--target-revision-id',type=int,required=True);p.add_argument('--expected-generation',type=int,required=True);p.add_argument('--confirm',action='store_true')
    p=commands.add_parser('public-feedback',help='Report a problematic motion/retarget item for EIDO incremental fine-tuning & re-inference');p.add_argument('--collection',required=True);p.add_argument('--item',required=True);p.add_argument('--robot',default='all',help='Robot ID (e.g. casbot02_27dof, casbot02_23dof, unitree_g1_23dof, source, or all)');p.add_argument('--issue',default='other',choices=['foot_slip','ground_penetration','self_collision','wrist_pose','balance_tilt','jitter','tracking_mismatch','missing_retarget','other']);p.add_argument('--start-frame',type=int);p.add_argument('--end-frame',type=int);p.add_argument('--note',default='');p.add_argument('--no-auto-train',action='store_true',help='Queue feedback without immediately triggering background EIDO fine-tune')
    p=commands.add_parser('public-feedback-list',help='List public motion feedback items and EIDO retraining status');p.add_argument('--collection',default='');p.add_argument('--item',default='');p.add_argument('--robot',default='');p.add_argument('--status',default='');p.add_argument('--mine',action='store_true');p.add_argument('--offset',type=int,default=0);p.add_argument('--limit',type=int,default=50)
    p=commands.add_parser('run');p.add_argument('manifest');p.add_argument('--out',required=True);p.add_argument('--wait-timeout',type=int,default=7200)
    args=parser.parse_args()
    if args.command in ('prompt-guide','check-prompt'):
        result=prompt_guidance() if args.command=='prompt-guide' else check_motion_prompt(args.text,args.duration)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if result.get('format_valid') is False:raise SystemExit(2)
        return
    client=Client()
    if args.command=='info':result=client.request('info')
    elif args.command=='tags':result=client.request('tags?'+urllib.parse.urlencode(dict(tag_group=args.tag_group,after=args.after,limit=args.limit)))
    elif args.command=='search':result=client.request('search?'+urllib.parse.urlencode(dict(**{k:getattr(args,k) for k in ('author','robot','quality','collection','duration_min','duration_max') if getattr(args,k) is not None},tag_group=args.tag_group,tag=args.tag,tagged_by=args.tagged_by,q=args.query,topic=args.topic,status=args.status,after=args.after,limit=args.limit)))
    elif args.command=='report':result=client.request(('report' if args.kind=='source' else 'retarget_report')+'?id='+urllib.parse.quote(args.id))
    elif args.command=='motion':result=client.request('motion?id='+urllib.parse.quote(args.id))
    elif args.command=='cancel':result=client.request('cancel_generate' if args.kind=='generate' else 'cancel',{'id':args.id})
    elif args.command=='generate':result=client.request('generate',dict(generation_payload(args.id,args.text,n=args.n,duration=args.duration,prompt_mode=args.prompt_mode,original_description=args.original_description,rewrite_agent={k:v for k,v in [('name',args.rewrite_agent_name),('model',args.rewrite_agent_model)] if v is not None} or None),**{k:getattr(args,k) for k in ('seed','parent_request_id') if getattr(args,k) is not None}))
    elif args.command=='status':result=client.request(args.kind+'?id='+urllib.parse.quote(args.id))
    elif args.command=='retarget':result=client.request('retarget',dict(id=args.id,motion_id=args.motion,robot=args.robot,**retarget_execution({k:getattr(args,k) for k in (*RETARGET_FIELDS,'force_new') if getattr(args,k) is not None})))
    elif args.command=='upload':
        path=Path(args.file)
        if path.stat().st_size>12*1024*1024:raise ValueError('NPZ maximum size is 12 MiB')
        result=client.request('import',dict(id=args.id,text=args.text,npz_base64=base64.b64encode(path.read_bytes()).decode()))
    elif args.command=='download':result=download(client,args.id,args.out,kind=args.kind)
    elif args.command=='public-collections':
        params={k:v for k,v in dict(id=args.id,q=args.q,category=args.category,robot=args.robot,intended_use=args.intended_use,robot_pass_only='1' if args.robot_pass_only else '',start_support=args.start_support,end_support=args.end_support,min_loopability=args.min_loopability,max_skate_mps=args.max_skate_mps,disable_index_rank='1' if args.disable_index_rank else '',offset=args.offset,limit=args.limit).items() if v not in ('',None)}
        result=client.request('public_collections'+('?'+urllib.parse.urlencode(params) if params else ''))
    elif args.command=='public-search':
        params={k:v for k,v in dict(q=args.q,collection=args.collection,category=args.category,robot=args.robot,intended_use=args.intended_use,robot_pass_only='1' if args.robot_pass_only else '',start_support=args.start_support,end_support=args.end_support,min_loopability=args.min_loopability,max_skate_mps=args.max_skate_mps,disable_index_rank='1' if args.disable_index_rank else '',pure='1' if args.pure else '',duration_min=args.duration_min,duration_max=args.duration_max,offset=args.offset,limit=args.limit).items() if v not in ('',None)}
        result=client.request('public_search?'+urllib.parse.urlencode(params))
    elif args.command=='motion-digest':
        params={k:v for k,v in dict(motion_id=args.motion_id,job_id=args.job_id,collection_id=args.collection,item_id=args.item,robot=args.robot,intended_use=args.intended_use).items() if v not in ('',None)}
        result=client.request('motion_digest?'+urllib.parse.urlencode(params))
    elif args.command=='motion-verdict':
        params={k:v for k,v in dict(motion_id=args.motion_id,job_id=args.job_id,collection_id=args.collection,item_id=args.item,robot=args.robot,max_level=args.max_level,intended_use=args.intended_use).items() if v not in ('',None)}
        result=client.request('motion_verdict?'+urllib.parse.urlencode(params),timeout=60)
    elif args.command=='artifact-revisions':
        params={k:v for k,v in dict(artifact_id=args.artifact_id,collection_id=args.collection,item_id=args.item,robot=args.robot).items() if v not in ('',None)}
        result=client.request('artifact_revisions?'+urllib.parse.urlencode(params),timeout=20)
    elif args.command=='motion-repair':
        payload=dict(collection_id=args.collection,item_id=args.item,robot=args.robot,dry_run=not args.commit,max_level=args.max_level)
        if args.intended_use:payload['intended_use']=args.intended_use
        if args.expected_head_id is not None:payload['expected_head_id']=args.expected_head_id
        if args.expected_generation is not None:payload['expected_generation']=args.expected_generation
        result=client.request('motion_repair',payload,timeout=120)
    elif args.command=='compile-intent':
        payload=dict(text=args.text,backend=args.backend,duration_s=args.duration,seed=args.seed,target_robots=[r.strip() for r in args.robots.split(',') if r.strip()],intended_use=args.intended_use,allow_hosted_llm=bool(args.allow_hosted_llm))
        result=client.request('compile_motion_intent',payload,timeout=30)
    elif args.command=='generate-v2':
        payload=dict(text=args.text,backend=args.backend,duration_s=args.duration,seed=args.seed,target_robots=[r.strip() for r in args.robots.split(',') if r.strip()],intended_use=args.intended_use,dry_run=bool(args.dry_run),allow_hosted_llm=bool(args.allow_hosted_llm))
        result=client.request('generate_motion_v2',payload,timeout=60)
    elif args.command=='execute-program':
        payload=dict(text=args.text,intended_use=args.intended_use,dry_run=bool(args.dry_run),commit_lineage=bool(args.commit_lineage),allow_hosted_llm=bool(args.allow_hosted_llm))
        result=client.request('execute_motion_program',payload,timeout=180)
    elif args.command=='resolve-motion-program':
        params={k:v for k,v in dict(source_kind=args.source_kind,motion_id=args.motion_id,collection_id=args.collection,item_id=args.item,robot=args.robot,intended_use=args.intended_use).items() if v}
        result=client.request('resolve_motion_program?'+urllib.parse.urlencode(params),timeout=30)
    elif args.command=='onboard-motion-program':
        payload={k:v for k,v in dict(source_kind=args.source_kind,motion_id=args.motion_id,collection_id=args.collection,item_id=args.item,robot=args.robot,intended_use=args.intended_use).items() if v}
        result=client.request('onboard_motion_program',payload,timeout=180)
    elif args.command=='propose-motion-program':
        payload=dict(instruction=args.instruction,preserve_mode=args.preserve_mode,intended_use=args.intended_use,allow_hosted_llm=bool(args.allow_hosted_llm))
        if args.program_id:payload['program_id']=args.program_id
        if args.start_frame is not None and args.end_frame is not None:payload['selection']=[args.start_frame,args.end_frame]
        result=client.request('propose_motion_program',payload,timeout=60)
    elif args.command=='patch-motion-program':
        payload=dict(program_id=args.program_id,ops=json.loads(args.ops_json),selection=[args.start_frame,args.end_frame],preserve_mode=args.preserve_mode,base_revision_id=args.base_revision_id,expected_generation=args.expected_generation)
        result=client.request('patch_motion_program',payload,timeout=180)
    elif args.command=='motion-program-status':
        params={k:v for k,v in dict(program_id=args.program_id,job_id=args.job_id).items() if v}
        result=client.request('get_motion_program_status?'+urllib.parse.urlencode(params),timeout=30)
    elif args.command=='commit-motion-patch':
        payload=dict(program_id=args.program_id,preview_id=args.preview_id,preview_manifest_hash=args.preview_manifest_hash,expected_generation=args.expected_generation,user_confirmed=bool(args.confirm))
        if args.base_revision_id is not None:payload['base_revision_id']=args.base_revision_id
        result=client.request('commit_motion_patch',payload,timeout=60)
    elif args.command=='revert-motion-revision':
        payload=dict(program_id=args.program_id,target_revision_id=args.target_revision_id,expected_generation=args.expected_generation,user_confirmed=bool(args.confirm))
        result=client.request('revert_motion_revision',payload,timeout=60)
    elif args.command=='public-download':
        out_path=Path(args.out);out_path.parent.mkdir(parents=True,exist_ok=True)
        if args.item:
            if not args.collection:raise ValueError('--item requires --collection')
            params=dict(collection_id=args.collection,item_id=args.item,kind=args.kind)
            if args.intended_use:params['intended_use']=args.intended_use
            if args.kind=='retarget':
                if not args.robot:raise ValueError('--kind retarget requires --robot')
                params['robot']=args.robot
            raw=client.request('public_download?'+urllib.parse.urlencode(params),binary=True)
        else:
            params={k:v for k,v in dict(q=args.q,collection=args.collection,collection_id=args.collection if not args.q else '',category=args.category,robot=args.robot,robots=args.robots,intended_use=args.intended_use,include_source='0' if args.no_source else '1',pure='1' if args.pure else '',offset=args.offset,limit=args.limit).items() if v not in ('',None)}
            raw=client.request('public_batch_download?'+urllib.parse.urlencode(params),binary=True)
        out_path.write_bytes(raw)
        result=dict(ok=True,saved=str(out_path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    elif args.command=='public-feedback':
        payload=dict(action='submit',collection_id=args.collection,item_id=args.item,robot=args.robot,issue_type=args.issue,description=args.note,auto_process=not args.no_auto_train)
        if args.start_frame is not None:payload['bad_start_frame']=args.start_frame
        if args.end_frame is not None:payload['bad_end_frame']=args.end_frame
        result=client.request('public_feedback',payload)
    elif args.command=='public-feedback-list':
        params={k:v for k,v in dict(collection_id=args.collection,item_id=args.item,robot=args.robot,status=args.status,mine='1' if args.mine else '',offset=args.offset,limit=args.limit).items() if v not in ('',None)}
        result=client.request('public_feedback_list'+('?'+urllib.parse.urlencode(params) if params else ''))
    else:result=run_manifest(client,args.manifest,args.out,args.wait_timeout)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,TimeoutError,OSError,KeyError,http.client.HTTPException) as exc:print('Error: '+str(exc),file=sys.stderr);sys.exit(1)
