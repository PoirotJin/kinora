"""Small, versioned workflow API for local agents; no server shell access."""
import base64
import errno
import hashlib
import inspect
import json
import logging
import re
import secrets as _secrets
import sqlite3
import stat
from contextlib import closing
from urllib.parse import parse_qs
from gadget_keys import Keys
from review_access import Forbidden,owner_of

RECOVERY_HASH_BYTES = 32 * 1024 * 1024

from review_routes import GADGET_SCOPE_MAP

ROUTES = dict(GADGET_SCOPE_MAP)


def recovered_sources(folder,rows):
    from gadget_imports import ImportedSourceCorrupt, MAX_BYTES, verified_source_bytes

    # Large pages still report missing files, but only hash a bounded amount.
    remaining = RECOVERY_HASH_BYTES
    records = []
    for mid, created, size, digest in rows:
        path = folder/(mid+'.npz')
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                status = 'unavailable'
            elif size != info.st_size or not 0 < size <= MAX_BYTES:
                status = 'damaged'
            elif size > remaining:
                status = 'unverified'
            else:
                remaining -= size
                verified_source_bytes(path,size,digest)
                status = 'available'
        except ImportedSourceCorrupt:
            status = 'damaged'
        except FileNotFoundError:
            status = 'missing'
        except OSError:
            status = 'unavailable'
        records.append(dict(kind='source',id=mid[4:],server_status='done',created_at=created,source_status=status))
    return records


def imported_source_response(handler, root, user, mid, *, download):
    from gadget_imports import Imports, validate_npz, verified_source_bytes

    receipt,path = Imports(root).source(mid,user['username'])
    duration = None
    try:
        raw = verified_source_bytes(path,receipt['bytes'],receipt['sha256'])
        duration = validate_npz(raw)['native_transl'].shape[0]/30
        status = 'available'
    except FileNotFoundError:
        status = 'missing'
    except ValueError:
        status = 'damaged'
    except OSError:
        status = 'unavailable'
    if download:
        if status=='available':
            return handler.send(200,raw,'application/octet-stream',attachment=mid+'-source.npz',
                                content_sha256=receipt['sha256'])
        messages = {
            'missing':'上传的源 NPZ 文件缺失，请用原编号和原文件重新提交后重试。',
            'damaged':'上传的源 NPZ 文件损坏，请用原编号和原文件重新提交后重试。',
            'unavailable':'暂时无法读取已上传的源 NPZ，请稍后重试。',
        }
        return handler.send(503,{'error':messages[status],'source_status':status})
    return handler.send(200,dict(motion_id=mid,topic='import',text=receipt['text'],state='done',
                                 owner=receipt['owner'],storage_tier='import',review=None,tags=[],
                                 duration=duration,sha256=receipt['sha256'],source_status=status,
                                 source_download_available=status=='available'))


def recovery(root,user,query):
    """Discover only this account's existing IDs; never submit/retry work."""
    import math,sqlite3,time
    from pathlib import Path
    kind=query.get('kind',[''])[0];limit=int(query.get('limit',['20'])[0]);cursor=query.get('after',[''])[0]
    if kind not in ('generate','retarget','source') or not 1<=limit<=100:raise ValueError('恢复需指定 kind 和 1–100 条分页大小')
    created=float('inf');key=''
    if cursor:
        try:
            created,key=json.loads(cursor)
            if type(created) not in (int,float) or not math.isfinite(created) or not isinstance(key,str) or not 1<=len(key)<=100:raise ValueError()
        except (ValueError,TypeError):raise ValueError('无效恢复分页游标') from None
    folder,table=('custom','requests') if kind=='generate' else ('retarget','jobs') if kind=='retarget' else ('gadget/imports','imports')
    path=Path(root).resolve()/'review'/folder/('index.sqlite3' if kind=='source' else 'jobs.sqlite3')
    rows=[]
    if path.is_file():
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=2)) as db:
            deadline=time.monotonic()+1;db.set_progress_handler(lambda:int(time.monotonic()>deadline),1000)
            fields='bytes,sha256' if kind=='source' else 'status'
            rows=db.execute('SELECT id,created,'+fields+' FROM '+table+' WHERE owner=?'+(' AND (created<? OR (created=? AND id<?))' if cursor else '')+' ORDER BY created DESC,id DESC LIMIT ?',
                            [user['username']]+([created,created,key] if cursor else [])+[limit+1]).fetchall()
    items = (recovered_sources(path.parent,rows[:limit]) if kind=='source' else
             [dict(kind=kind,id=key,server_status=status,created_at=created) for key,created,status in rows[:limit]])
    return dict(identity=Keys(root).identity(user['username']),records=items,next_after=json.dumps([rows[limit-1][1],rows[limit-1][0]],separators=(',',':')) if len(rows)>limit else None)

def handle_api(handler,parsed,write):
    from pathlib import Path
    root=Path(handler.server.store.root).resolve()
    name=parsed.path.removeprefix('/api/gadget/v1/')
    if name not in ROUTES:return handler.send(404,{'error':'Unknown Gadget endpoint'})
    authorization=handler.headers.get('Authorization','')
    if not authorization.startswith('Bearer '):raise Forbidden('需要Bearer API Key')
    if not handler.origin_allowed():raise Forbidden('Cross-origin request denied')
    if write and handler.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('请求需要application/json')
    user=Keys(root).authenticate(authorization[7:],ROUTES[name])
    query=parse_qs(parsed.query);key=query.get('id',[''])[0]
    if name.startswith('harness_'):
        from harness_service import HarnessService
        from retarget_limits import MAX_IMPORT_BODY_BYTES
        service=HarnessService(root,handler.server.store)
        if name in ('harness_capabilities','harness_tasks','harness_task'):
            if write:return handler.send(405,{'error':'Read-only task endpoint'})
            result=(service.capabilities(user) if name=='harness_capabilities' else
                    service.tasks(user,query) if name=='harness_tasks' else service.detail(user,key))
            return handler.send(200,result)
        if not write:return handler.send(405,{'error':'Task mutation requires POST'})
        limits={'harness_import':MAX_IMPORT_BODY_BYTES,'harness_step':96*1024,'harness_create':32*1024,'harness_feedback':32*1024}
        value=handler.body(limit=limits.get(name,16000))
        if not isinstance(value,dict):raise ValueError('Task request must be an object')
        if name=='harness_create':
            from review_harness import create_input
            return handler.send(201,service.create(user,create_input(value)))
        task_id=value.get('task_id')
        if name=='harness_step':
            if set(value)!={'task_id','decision_id','action'}:raise ValueError('Step requires task_id, decision_id and action')
            result=service.execute(user,task_id,value['action'],value['decision_id'])
        elif name=='harness_feedback':
            result=service.feedback(user,task_id,{k:v for k,v in value.items() if k!='task_id'})
        elif name=='harness_import':
            result=service.import_patch(user,task_id,{k:v for k,v in value.items() if k!='task_id'})
        elif name=='harness_cancel':
            if set(value)!={'task_id'}:raise ValueError('Cancel requires task_id only')
            result=service.cancel(user,task_id)
        return handler.send(200,result)
    if name in ('identity','recovery'):
        if write:return handler.send(405,{'error':'Read-only Gadget endpoint'})
        return handler.send(200,Keys(root).identity(user['username']) if name=='identity' else recovery(root,user,query))
    if name in ('report','retarget_report') and not write:
        from review_research import report,retarget_report
        return handler.send(200,report(handler.server.store,key,user) if name=='report' else retarget_report(handler.server.retarget,key,user))
    if name=='tags' and not write:
        from review_tags import vocabulary
        return handler.send(200,vocabulary(handler.server.store,query))
    if name=='info' and not write:
        from retarget_robots import catalog
        from gadget_keys import gadget_rate_limit
        retarget_limit=handler.server.retarget.user_concurrency_limit(user)
        return handler.send(200,dict(version='1',robots=catalog(),max_unfinished_per_user=retarget_limit,
            max_unfinished_retarget_per_user=retarget_limit,max_unfinished_generate_per_user=5,max_imports_per_user=None,
            rate_limit_per_minute=gadget_rate_limit(),
            batch_endpoints=dict(retarget_submit='retarget_batch',retarget_status='retarget_batch_status',max_submit_items=100,max_status_ids=200),
            events_sse='events',webhooks=dict(endpoint='webhooks',revoke='webhooks_revoke'),
            import_format='SMPL-H NPZ: fps=30, native_keypoints3d[T,52,3], native_transl[T,3], smpl_poses[T,156]; 2<=T<=3600; meters; HY coordinates Y-up',
            workflows=['search → motion → source','generate → poll → source','generate → poll → retarget → poll → download','import → retarget → poll → download'],
            gadget_version='0.9.2',**__import__('gadget_capabilities').capabilities(),tag_filters=['tag_group','tag','tagged_by'],prompt_modes=['exact_english'],rewrite_location='local_agent',search_mode='keyword_all_terms',
            topics=handler.server.store.topics(),source_format='HY-compatible numeric SMPL-H NPZ',
            note='Local agent must rewrite to final English before submit. Server never rewrites Gadget prompts. Use A person, 12–70 English words. Embedding API and compute quotas still apply; local subscription cost is external/unknown.'))
    if name in ('search','motion','source') and not write:
        from gadget_library import search,detail,source_npz
        if name=='search':return handler.send(200,search(handler.server.store,user,query))
        if key.startswith('mimp'):
            return imported_source_response(handler,root,user,key,download=name=='source')
        if name=='motion':return handler.send(200,detail(handler.server.store,key,user))
        raw = source_npz(handler.server.store,key,user)
        return handler.send(200,raw,'application/octet-stream',attachment=key+'-source.npz',
                            content_sha256=hashlib.sha256(raw).hexdigest())
    if name=='cancel_generate' and write:
        from review_custom import Custom
        return handler.send(202,Custom(root).cancel(handler.body().get('id'),user))
    if name=='generate':
        from review_custom import Custom
        custom=Custom(root)
        if write:
            value=handler.body(limit=96*1024)
            if value.get('prompt_mode','exact_english')!='exact_english':raise ValueError('Gadget 任务必须由本地 agent 重写；请提交以 A person 开头的 12–70 词英文提示词，prompt_mode=exact_english。服务器不调用重写 API。')
            value['prompt_mode']='exact_english'
            return handler.send(202,custom.submit(value,user['username'],source='local_agent'))
        result=custom.results(key,int(query.get('after',['0'])[0]),user)
        with closing(custom.db()) as db:row=custom.authorize(db,key,user)
        result['job']={k:row[k] for k in ('id','status','done','n','message','duration','prompt_mode','description','prompt','seed','inference_seed','lineage','rewrite_model','rewrite_meta')}
        result['task']=__import__('gadget_capabilities').task('generate',dict(row),[dict(motion_id=x['motion_id'],source='source?id='+x['motion_id']) for x in result.get('items',[])])
        return handler.send(200,result)
    if name=='import' and write:
        from gadget_imports import Imports
        from g2h.capacity import CapacityUnavailable
        from retarget_limits import MAX_IMPORT_BODY_BYTES
        value=handler.body(limit=MAX_IMPORT_BODY_BYTES)
        if not isinstance(value.get('npz_base64'),str):raise ValueError('缺少npz_base64')
        raw=base64.b64decode(value['npz_base64'],validate=True)
        try:
            imported = Imports(root).save(user['username'],value.get('id'),value.get('text'),raw)
        except CapacityUnavailable as exc:
            return handler.send(503,{'error':str(exc)})
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC,errno.EDQUOT):
                raise
            return handler.send(503,{'error':'服务器写入空间不足，请在空间恢复后重试。'})
        return handler.send(201,imported)
    queue=handler.server.retarget
    if name=='events' and not write:
        from gadget_events import stream_retarget_events
        token_raw = authorization[7:]
        keys_store = Keys(root)
        return stream_retarget_events(
            handler,
            queue,
            user,
            query,
            auth_check=lambda: keys_store.check_active(token_raw, ROUTES[name]),
        )
    if name=='webhooks':
        from gadget_events import Webhooks
        hooks=Webhooks(root)
        if not write:return handler.send(200,{'webhooks':hooks.list(user['username'])})
        return handler.send(201,hooks.create(user['username'],handler.body(limit=64*1024)))
    if name=='webhooks_revoke' and write:
        from gadget_events import Webhooks
        return handler.send(200,Webhooks(root).revoke(user['username'],handler.body().get('id')))
    if name=='retarget_batch_status':
        if write:
            value=handler.body(limit=64*1024)
            ids=value.get('ids')
        else:
            ids=[item.strip() for part in query.get('ids',[]) for item in part.split(',') if item.strip()]
        return handler.send(200,queue.get_many(ids,user))
    if name=='retarget_batch' and write:
        value=handler.body(limit=512*1024)
        allowed_top={'items','robot','robot_version','preset_id','preset_version','parent_job_id','parameters','force_new','reuse_prior_parameters','webhook_url','webhook_secret'}
        unknown=set(value)-allowed_top
        if unknown:raise ValueError('不支持的批量重定向参数: '+', '.join(sorted(unknown)))
        items=value.get('items')
        if not isinstance(items,list) or not 1<=len(items)<=100:
            raise ValueError('items 须为 1–100 个重定向项的列表')
        defaults={k:value[k] for k in ('robot','robot_version','preset_id','preset_version','parent_job_id','parameters','force_new','reuse_prior_parameters') if k in value}
        webhook_url=value.get('webhook_url')
        webhook_secret=value.get('webhook_secret')
        if webhook_secret is not None and webhook_url is None:
            raise ValueError('webhook_secret 需要同时指定 webhook_url')
        if webhook_url is not None:
            from gadget_events import Webhooks, validate_webhook_url, validate_webhook_secret
            validate_webhook_url(webhook_url)
            validate_webhook_secret(webhook_secret)
            Webhooks(root).check_capacity(user['username'])
        submit_kwargs={'reuse_prior_parameters':True} if 'reuse_prior_parameters' in inspect.signature(queue.submit).parameters else {}
        results=[];submitted_ids=[];terminal_rows=[];submitted=0;failed=0
        for idx,raw_item in enumerate(items):
            if not isinstance(raw_item,dict):
                failed+=1;results.append({'index':idx,'ok':False,'status_code':400,'error':'条目必须为对象'})
                continue
            item=dict(defaults);item.update(raw_item)
            if not item.get('id'):
                item['id']=_secrets.token_hex(16)
            mid=item.get('motion_id','')
            try:
                if not isinstance(mid,str) or not mid:
                    raise ValueError('无效motion_id')
                if mid.startswith('mimp'):
                    from gadget_imports import Imports
                    Imports(root).get(mid,user['username'])
                    class _ImpStore:
                        def detail(self,identifier):
                            Imports(root).get(identifier,user['username']);return {'location':{'uploaded':True}}
                    store=_ImpStore()
                elif mid.startswith('ma_'):
                    from review_access import require_motion_access
                    asset_meta=require_motion_access(handler.server.store,mid,user)
                    class _AssetStore:
                        root=handler.server.store.root
                        @staticmethod
                        def detail(_identifier):
                            return {'location':{'sha256':asset_meta['sha256']},'text':asset_meta.get('description',''),'parent_id':asset_meta.get('parent_id')}
                    store=_AssetStore()
                else:
                    from gadget_library import detail
                    detail(handler.server.store,mid,user)
                    store=handler.server.store
                item_kwargs=dict(submit_kwargs)
                if 'reuse_prior_parameters' in item and 'reuse_prior_parameters' in inspect.signature(queue.submit).parameters:
                    item_kwargs['reuse_prior_parameters']=bool(item.pop('reuse_prior_parameters'))
                row=queue.submit(item,user,store,**item_kwargs)
                submitted+=1;submitted_ids.append(row['id'])
                if row.get('status') in ('done','failed','cancelled'):
                    terminal_rows.append(row)
                results.append({'index':idx,'id':row['id'],'motion_id':row['motion_id'],'ok':True,'status':row['status'],'job':row})
            except Forbidden as exc:
                failed+=1
                results.append({'index':idx,'id':item.get('id'),'motion_id':mid,'ok':False,'status_code':403,'error':str(exc),'reason':str(exc)})
            except PermissionError as exc:
                failed+=1
                msg=str(exc)
                is_throttle=type(exc).__name__=='QuotaExceeded' or any(t in msg for t in ('频繁','繁忙','队列已满','每分钟最多'))
                entry={'index':idx,'id':item.get('id'),'motion_id':mid,'ok':False,'status_code':429 if is_throttle else 403,'error':msg,'reason':msg}
                if is_throttle:entry['retry_after_seconds']=int(getattr(exc,'retry_after',0) or 10)
                results.append(entry)
            except (ValueError,KeyError,TypeError) as exc:
                failed+=1
                results.append({'index':idx,'id':item.get('id'),'motion_id':mid,'ok':False,'status_code':400,'error':str(exc),'reason':str(exc)})
            except (OSError,sqlite3.Error) as exc:
                failed+=1
                logging.getLogger('kinora.http').warning(
                    json.dumps({'event':'retarget_batch_item_db_error','index':idx,'exc_type':type(exc).__name__,'sqlite_errorcode':getattr(exc,'sqlite_errorcode',None)}, ensure_ascii=False)
                )
                msg='读取或保存失败，请重试'
                results.append({'index':idx,'id':item.get('id'),'motion_id':mid,'ok':False,'status_code':503,'error':msg,'reason':msg})
            except Exception as exc:
                failed+=1
                logging.getLogger('kinora.http').error(
                    json.dumps({'event':'retarget_batch_item_error','index':idx,'exc_type':type(exc).__name__}, ensure_ascii=False)
                )
                msg='服务器内部错误'
                results.append({'index':idx,'id':item.get('id'),'motion_id':mid,'ok':False,'status_code':500,'error':msg,'reason':msg})
        webhook_info=None
        webhook_error=None
        if webhook_url is not None and submitted_ids:
            from gadget_events import Webhooks, notify_retarget_terminal
            hook_req={'url':webhook_url,'job_ids':submitted_ids}
            if webhook_secret is not None:hook_req['secret']=webhook_secret
            try:
                webhook_info=Webhooks(root).create(user['username'],hook_req)
            except ValueError as exc:
                webhook_error={'status_code':400,'error':str(exc)}
            except (OSError,sqlite3.Error) as exc:
                logging.getLogger('kinora.http').warning(
                    json.dumps({'event':'retarget_batch_webhook_db_error','exc_type':type(exc).__name__,'sqlite_errorcode':getattr(exc,'sqlite_errorcode',None)}, ensure_ascii=False)
                )
                webhook_error={'status_code':503,'error':'作业已提交，但 webhook 注册失败，请稍后单独创建或轮询状态'}
            if webhook_info is not None:
                # Durably requeue any already-terminal jobs in the outbox so reconciliation survives crashes/retries.
                if hasattr(queue, 'requeue_outbox') and hasattr(queue, 'spawn_outbox_drain'):
                    try:
                        if queue.requeue_outbox(submitted_ids):
                            queue.spawn_outbox_drain(limit=min(50, len(submitted_ids)), delays=(0, 1))
                    except (OSError, sqlite3.Error) as exc:
                        logging.getLogger('kinora.http').warning(
                            json.dumps({'event':'retarget_batch_outbox_requeue_error','exc_type':type(exc).__name__}, ensure_ascii=False)
                        )
                else:
                    terminal_by_id={r['id']:r for r in terminal_rows}
                    try:
                        current_rows=queue.get_many(submitted_ids,user).get('items') or []
                    except Exception as exc:
                        logging.getLogger('kinora.http').warning(
                            json.dumps({'event':'retarget_batch_reconcile_read_error','exc_type':type(exc).__name__}, ensure_ascii=False)
                        )
                        current_rows=[]
                    for cur in current_rows:
                        if cur.get('status') in ('done','failed','cancelled'):
                            terminal_by_id[cur['id']]=cur
                    for row in terminal_by_id.values():
                        notify_retarget_terminal(root,row,hooks=[webhook_info])
        payload={'submitted':submitted,'failed':failed,'items':results,'job_ids':submitted_ids}
        if webhook_info is not None:
            payload['webhook']=webhook_info
        if webhook_error is not None:
            payload['webhook_error']=webhook_error
        return handler.send(202 if submitted else 400,payload)
    if name=='retarget':
        if not write:
            row = queue.get(key,user)
            references = [dict(job_id=key,download='download?id='+key)] if row.get('export_verified') is True else []
            row['task'] = __import__('gadget_capabilities').task('retarget',row,references)
            return handler.send(200,row)
        value=handler.body();mid=value.get('motion_id','')
        if not isinstance(mid,str):raise ValueError('无效motion_id')
        if mid.startswith('mimp'):
            from gadget_imports import Imports
            Imports(root).get(mid,user['username'])
            class Store:
                def detail(self,identifier):
                    Imports(root).get(identifier,user['username']);return {'location':{'uploaded':True}}
            store=Store()
        elif mid.startswith('ma_'):
            from review_access import require_motion_access
            asset_meta=require_motion_access(handler.server.store,mid,user)
            class AssetStore:
                root=handler.server.store.root
                @staticmethod
                def detail(_identifier):
                    return {'location':{'sha256':asset_meta['sha256']},'text':asset_meta.get('description',''),'parent_id':asset_meta.get('parent_id')}
            store=AssetStore()
        else:
            from gadget_library import detail
            detail(handler.server.store,mid,user)
            store=handler.server.store
        return handler.send(202,queue.submit(value,user,store,reuse_prior_parameters=True))
    if name=='cancel' and write:return handler.send(202,queue.cancel(handler.body().get('id'),user))
    if name=='download' and not write:return handler.download(queue.result(key,user,'result.npz',require_dynamic=True))
    if name=='public_collections' and not write:
        from public_collections import PublicCollectionMissing, get_collection, list_collections
        try:
            res = get_collection(handler.server.store, user, query) if query.get('id', [''])[0] else list_collections(handler.server.store, user, query)
        except PublicCollectionMissing as exc:
            return handler.send(404, {'error': str(exc)})
        return handler.send(200, res)
    if name=='public_search' and not write:
        from public_collections import semantic_search
        return handler.send(200, semantic_search(handler.server.store, user, query))
    if name in ('motion_digest', 'motion_verdict') and not write:
        from public_collections import PublicCollectionMissing
        from motion_digest import compute_digest
        from motion_verdict import compute_verdict
        try:
            res = compute_digest(handler.server.store, queue, user, query) if name=='motion_digest' else compute_verdict(handler.server.store, queue, user, query)
        except PublicCollectionMissing as exc:
            return handler.send(404, {'error': str(exc)})
        return handler.send(200, res)
    if name=='artifact_revisions' and not write:
        from artifact_revisions import list_revisions
        art_id = (query.get('artifact_id', [''])[0] or '').strip()
        if not art_id:
            cid = (query.get('collection_id', [''])[0] or '').strip()
            iid = (query.get('item_id', [''])[0] or '').strip()
            robot = (query.get('robot', [''])[0] or '').strip()
            if cid and iid and robot:
                art_id = f'public:{cid}:{iid}:{robot}'
        if not art_id:
            raise ValueError('必须提供 artifact_id 或 collection_id + item_id + robot')
        with closing(handler.server.store.reviews()) as db:
            return handler.send(200, list_revisions(db, art_id))
    if name=='motion_repair' and write:
        from artifact_revisions import RevisionConflict
        from motion_repair import repair_public_artifact
        from public_collections import PublicCollectionMissing
        try:
            return handler.send(200, repair_public_artifact(handler.server.store, queue, user, handler.body(limit=16*1024)))
        except PublicCollectionMissing as exc:
            return handler.send(404, {'error': str(exc)})
        except RevisionConflict as exc:
            return handler.send(409, {'error': str(exc)})
    if name=='compile_motion_intent' and write:
        from motion_backend_compiler import compile_motion_intent
        body = handler.body(limit=16*1024)
        src = body.get('intent') if isinstance(body.get('intent'), dict) else str(body.get('text') or '')
        res = compile_motion_intent(
            src,
            backend=str(body.get('backend') or 'auto'),
            project_root=Path(__file__).resolve().parents[1],
            allow_hosted_llm=body.get('allow_hosted_llm', False),
            intended_use=body.get('intended_use'),
            target_robots=body.get('target_robots'),
            duration_s=float(body.get('duration_s') or 8.0),
            seed=int(body.get('seed') if body.get('seed') is not None else 42),
        )
        return handler.send(200 if res.get('ok') else 422, res | {'llm_usage': {'calls': 0, 'tokens': 0}})
    if name=='generate_motion_v2' and write:
        from motion_backend_compiler import compile_motion_intent
        body = handler.body(limit=16*1024)
        src = body.get('intent') if isinstance(body.get('intent'), dict) else str(body.get('text') or '')
        plan = compile_motion_intent(
            src,
            backend=str(body.get('backend') or 'auto'),
            project_root=Path(__file__).resolve().parents[1],
            allow_hosted_llm=body.get('allow_hosted_llm', False),
            intended_use=body.get('intended_use'),
            target_robots=body.get('target_robots'),
            duration_s=float(body.get('duration_s') or 8.0),
            seed=int(body.get('seed') if body.get('seed') is not None else 42),
        )
        if not plan.get('ok'):
            return handler.send(422, {'status': 'REJECTED', 'error': plan.get('error'), 'plan': plan})
        return handler.send(200, {
            'status': 'DRY_RUN' if body.get('dry_run') else ('COMPILED_READY' if plan['backend_available'] else 'BACKEND_UNAVAILABLE'),
            'plan_sha256': plan['plan_sha256'],
            'selected_backend': plan['selected_backend'],
            'model_id': plan['model_id'],
            'condition_coverage': plan['condition_coverage'],
            'rights_meet': plan['rights_meet'],
            'backend_payload': plan['backend_payload'],
        })
    if name=='execute_motion_program' and write:
        from motion_program_executor import execute_motion_program
        body = handler.body(limit=16*1024)
        src = body.get('program') if isinstance(body.get('program'), dict) else (body.get('intent') if isinstance(body.get('intent'), dict) else str(body.get('text') or ''))
        res = execute_motion_program(
            src,
            store_root=handler.server.store.root,
            budget=body.get('budget'),
            allow_hosted_llm=body.get('allow_hosted_llm', False),
            intended_use=body.get('intended_use'),
            dry_run=bool(body.get('dry_run', False)),
            commit_lineage=bool(body.get('commit_lineage', False)),
            owner=user['username'],
        )
        out = {k: v for k, v in res.items() if k != 'human_motion'}
        if 'robot_results' in out and isinstance(out['robot_results'], dict):
            out['verdicts'] = {r: rr.get('verdict') for r, rr in out['robot_results'].items()}
            out['fidelity_reports'] = {r: rr.get('fidelity') for r, rr in out['robot_results'].items()}
            out.pop('robot_results', None)
        return handler.send(200, out)
    if name=='resolve_motion_program' and not write:
        import motion_program_patch as mpp
        try:
            return handler.send(200, mpp.resolve_motion_program(
                handler.server.store.root,
                source_kind=(query.get('source_kind') or [''])[0].strip(),
                motion_id=(query.get('motion_id') or [''])[0].strip(),
                collection_id=(query.get('collection_id') or [''])[0].strip(),
                item_id=(query.get('item_id') or [''])[0].strip(),
                robot=(query.get('robot') or ['casbot02_27dof'])[0].strip(),
                intended_use=(query.get('intended_use') or ['research'])[0].strip(),
                owner=user['username'],
                is_admin=(user.get('role') == 'admin'),
                store=handler.server.store,
            ))
        except mpp.PatchError as exc:
            return handler.send(exc.status_code, exc.to_dict())
    if name=='onboard_motion_program' and write:
        import motion_program_patch as mpp
        body = handler.body(limit=16*1024)
        safe_body = {
            'source_kind': body.get('source_kind'),
            'motion_id': body.get('motion_id'),
            'collection_id': body.get('collection_id'),
            'item_id': body.get('item_id'),
            'robot': body.get('robot') or 'casbot02_27dof',
            'intended_use': body.get('intended_use') or 'research',
        }
        try:
            return handler.send(200, mpp.onboard_motion_program(
                handler.server.store.root,
                safe_body,
                owner=user['username'],
                is_admin=(user.get('role') == 'admin'),
                store=handler.server.store,
            ))
        except mpp.PatchError as exc:
            return handler.send(exc.status_code, exc.to_dict())
    if name=='propose_motion_program' and write:
        import motion_program_patch as mpp
        try:
            return handler.send(200, mpp.propose_motion_program(handler.server.store.root, handler.body(limit=16*1024), owner=user['username']))
        except mpp.PatchError as exc:
            return handler.send(exc.status_code, exc.to_dict())
    if name=='patch_motion_program' and write:
        import motion_program_patch as mpp
        try:
            body = handler.body(limit=16*1024)
            body['_is_admin'] = (user.get('role') == 'admin')
            return handler.send(200, mpp.patch_motion_program(handler.server.store.root, body, owner=user['username']))
        except mpp.PatchError as exc:
            return handler.send(exc.status_code, exc.to_dict())
    if name=='get_motion_program_status' and not write:
        import motion_program_patch as mpp
        pid = (query.get('program_id') or [''])[0].strip()
        jid = (query.get('job_id') or [''])[0].strip()
        try:
            return handler.send(200, mpp.get_motion_program_status(handler.server.store.root, program_id=pid, job_id=jid, owner=user['username']))
        except mpp.PatchError as exc:
            return handler.send(exc.status_code, exc.to_dict())
    if name=='commit_motion_patch' and write:
        import motion_program_patch as mpp
        body = handler.body(limit=8*1024)
        if body.get('user_confirmed') is not True:
            return handler.send(400, {'ok': False, 'error': 'INVALID_PATCH', 'detail': 'Explicit user_confirmed=true required for commit_motion_patch'})
        try:
            return handler.send(200, mpp.commit_motion_patch(handler.server.store.root, body, owner=user['username']))
        except mpp.PatchError as exc:
            return handler.send(exc.status_code, exc.to_dict())
    if name=='revert_motion_revision' and write:
        import motion_program_patch as mpp
        body = handler.body(limit=8*1024)
        if body.get('user_confirmed') is not True:
            return handler.send(400, {'ok': False, 'error': 'INVALID_PATCH', 'detail': 'Explicit user_confirmed=true required for revert_motion_revision'})
        try:
            return handler.send(200, mpp.revert_motion_revision(handler.server.store.root, body, owner=user['username']))
        except mpp.PatchError as exc:
            return handler.send(exc.status_code, exc.to_dict())
    if name=='public_feedback_list' and not write:
        from public_collections import list_feedback
        return handler.send(200, list_feedback(handler.server.store, user, query))
    if name=='public_feedback' and write:
        from public_collections import PublicCollectionMissing, mutate_feedback
        try:
            return handler.send(201, mutate_feedback(handler.server.store, user, handler.body(limit=16*1024)))
        except PublicCollectionMissing as exc:
            return handler.send(404, {'error': str(exc)})
    if name=='public_download' and not write:
        from public_collections import PublicCollectionMissing, download_single
        try:
            raw, filename = download_single(handler.server.store, queue, user, query)
        except PublicCollectionMissing as exc:
            return handler.send(404, {'error': str(exc)})
        return handler.send(200, raw, 'application/octet-stream', attachment=filename)
    if name=='public_batch_download' and not write:
        from public_collections import PublicCollectionMissing, batch_download, semantic_batch_download
        try:
            if query.get('collection_id', [''])[0] and not query.get('q', [''])[0]:
                raw, filename = batch_download(handler.server.store, queue, user, query)
            else:
                raw, filename = semantic_batch_download(handler.server.store, queue, user, query)
        except PublicCollectionMissing as exc:
            return handler.send(404, {'error': str(exc)})
        return handler.send(200, raw, 'application/zip', attachment=filename)
    return handler.send(405,{'error':'Method not allowed'})

def handle_keys(handler,path,write,user):
    keys=Keys(handler.server.store.root)
    if path=='/api/gadget/keys':
        if not write:return handler.send(200,{'keys':keys.list(user['username'])})
        result=keys.create(user['username'],handler.body())
        handler.server.auth.audit('gadget.key.create',user['username'],result['id'],handler.peer())
        return handler.send(201,result)
    if path=='/api/gadget/keys/revoke' and write:
        key=handler.body().get('id')
        if not isinstance(key,str) or not re.fullmatch('[a-f0-9]{24}',key):
            raise ValueError('无效密钥 ID')
        result=keys.revoke(user['username'],key)
        handler.server.auth.audit('gadget.key.revoke',user['username'],key,handler.peer())
        return handler.send(200,result)
    return handler.send(405,{'error':'Method not allowed'})
