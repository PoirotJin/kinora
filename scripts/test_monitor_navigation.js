const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const root=path.resolve(__dirname,'..');
const source=fs.readFileSync(path.join(root,'web/review/app.js'),'utf8');
const html=fs.readFileSync(path.join(root,'web/review/index.html'),'utf8');
const nodes=new Map();const $=id=>{if(!nodes.has(id))nodes.set(id,{id,hidden:true,setAttribute(k,v){this[k]=v;}});return nodes.get(id);};
const buttons=['home','review','gallery','storage','monitor','tasks'].map(id=>$('show-'+id));$('page-nav').querySelectorAll=()=>buttons;
let allowed=true,mon=0,tasks=0;const state={user:{role:'user'},session:1,saving:false,dirty:false,request:0};
const context=vm.createContext({state,$,leave:()=>allowed,closeRetarget(){},window:{},fillReview(){},refreshMonitor(){mon++;},refreshTasks(){tasks++;}});
vm.runInContext(source.slice(source.indexOf('function showOperations('),source.indexOf("$('show-monitor').onclick=()=>showOperations")),context);
context.showOperations('monitor');assert.equal(mon,0);assert.equal($('monitor').hidden,true);
context.showOperations('tasks');assert.equal(tasks,1);assert.equal($('tasks').hidden,false);assert.equal($('monitor').hidden,true);
state.user.role='admin';context.showOperations('monitor');assert.equal(mon,1);assert.equal($('tasks').hidden,true);assert.equal($('monitor').hidden,false);assert.equal($('show-monitor')['aria-pressed'],'true');
allowed=false;context.showOperations('tasks');assert.equal($('monitor').hidden,false);assert.equal(tasks,1);
// Kinora 1.0.3 web/review/index.html is the Admin Ops shell with dedicated monitoring views.
assert(html.includes('src="/admin-ops.js"'));
assert(!html.includes('src="/app.js"'));
assert(!html.includes('id="load-chart"'));
assert(!html.includes('下载最终报告'));
for(const view of ['overview','accounts','services','storage','audit']){
 assert(html.includes(`data-view="${view}"`),'Admin Ops nav missing '+view);
 assert(html.includes(`id="${view}"`),'Admin Ops section missing '+view);
}
assert(html.indexOf('id="resource-cards"')<html.indexOf('id="service-health"'));
assert(html.indexOf('id="service-health"')<html.indexOf('id="pipeline"'));
assert(html.indexOf('id="pipeline"')<html.indexOf('id="production"'));
for(const file of ['production','storage','retarget','gadget','personal','harness'])assert(fs.readFileSync(path.join(root,'web/review/'+file+'.js'),'utf8').includes("'tasks'"),file+' leaves tasks');
const retargetSrc=fs.readFileSync(path.join(root,'web/review/retarget.js'),'utf8');
assert(retargetSrc.includes('closeHarness')&&retargetSrc.includes('closeGadget'),'retarget.js closes harness & gadget');
console.log('monitor navigation: role guard, independent pages, dirty guard, Admin Ops view structure and exit registries passed');
