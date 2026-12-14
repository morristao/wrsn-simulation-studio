// DOM contract tests with Node's built-in VM; no browser or additional packages.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {setImmediate} = require('node:timers/promises');

(async () => {
  const elements = new Map(), intervals = new Map(), stored = new Map();
  let timerId = 0;
  function element() {
    return {value:'', checked:false, disabled:false, textContent:'', style:{}, children:[],
      replaceChildren(...items) { this.children = items; }, append(item) { this.children.push(item); },
      getContext() { return new Proxy({}, {get:()=>()=>{}}); }, reportValidity:()=>true};
  }
  const el = id => { if (!elements.has(id)) elements.set(id, element()); return elements.get(id); };
  el('config'); el('stalled-seconds').value = '900';
  const payload = {name:'UI test', description:'', seed:603, horizon:1, edge_budget:8, interval:0.2};
  el('settings-form').elements = Object.fromEntries(Object.entries(payload).map(([key,value]) => [key,{value}]));
  const id = '00000000-0000-4000-8000-000000000001';
  const frame = seq => ({seq, type:'simulation_snapshot', run_id:id, sim_time:seq,
    status:seq===2?'completed':'running', alive_count:1, sensors:[{position:[1,2],energy_j:10,max_energy_j:10,alive:true}], chargers:[]});
  const row = {id, state:'succeeded', payload, result:frame(2), worker_id:'worker', created_at:'now'};
  let accepted = false, loseResponse = true;
  const submitKeys = [];
  const ctx = vm.createContext({console, window:{}, document:{getElementById:el, createElement:element},
    performance:{now:()=>1000}, location:{hash:''}, history:{replaceState(){}},
    sessionStorage:{getItem:key=>stored.get(key), setItem:(key,value)=>stored.set(key,value), removeItem:key=>stored.delete(key)},
    crypto:{randomUUID:()=> 'request-' + Math.random()},
    setTimeout:()=>0, setInterval:fn=>{intervals.set(++timerId,fn);return timerId;}, clearInterval:id=>intervals.delete(id),
    FormData:class { *[Symbol.iterator]() { yield* Object.entries(payload); } },
    fetch:async (path, options={}) => {
      if (path==='/api/jobs' && options.method==='POST') {
        submitKeys.push(options.headers['Idempotency-Key']); accepted = true;
        if (loseResponse) { loseResponse=false; throw new Error('response lost after commit'); }
        return {ok:true,status:202,text:async()=>JSON.stringify(row)};
      }
      let body;
      if (path.startsWith('/api/jobs?')) body = {items:accepted?[row]:[]};
      else if (path==='/api/jobs/statistics') body = {actual_succeeded:accepted?1:0,actual_failed:0,completed:0,pending_publish:1,pending_statistics:1};
      else if (path.includes('/frames')) body = {items:[frame(1),frame(2)].filter(f=>f.seq>Number(new URL('http://local'+path).searchParams.get('after_seq')||-1))};
      else if (path==='/api/jobs/'+id) body = row;
      else throw new Error('Unexpected request '+path);
      return {ok:true,status:200,text:async()=>JSON.stringify(body)};
    }
  });
  for (const file of ['viewer.js','platform.js']) vm.runInContext(fs.readFileSync('monitor/'+file,'utf8'),ctx);
  const flush = async () => { for(let i=0;i<10;i++) await setImmediate(); };
  await flush();
  el('submit-job').onclick(); await flush();
  assert.match(el('job-message').textContent,/response lost/);
  assert.equal(stored.size,1,'uncertain request survives until acknowledged');
  el('submit-job').onclick(); await flush();
  assert.equal(submitKeys.length,2); assert.equal(submitKeys[0],submitKeys[1]);
  assert.equal(stored.size,0);
  assert.equal(ctx.window.jobViewer.frames.length,2);
  assert.match(el('connection').textContent,/已完成/);
  assert.match(el('statistics').textContent,/Kafka/);
  el('timeline').value='0'; el('timeline').oninput();
  assert.equal(el('status').textContent,'執行中');
  el('view-live').onclick(); assert.equal(el('status').textContent,'已完成');
  el('play').onclick(); assert.equal(el('status').textContent,'執行中');
  for(const fn of [...intervals.values()]) fn();
  assert.equal(el('status').textContent,'已完成');
  assert.equal(el('fail-stopped').disabled,true,'completed jobs cannot be manually failed');
  assert.equal(el('retry-job').disabled,true,'completed jobs cannot be retried');
  row.state='running'; el('refresh-jobs').onclick(); await flush();
  assert.equal(el('fail-stopped').disabled,true);
  el('confirmed-stopped').checked=true; el('confirmed-stopped').onchange();
  assert.equal(el('fail-stopped').disabled,true,'confirmation still requires a reason');
  el('recovery-reason').value='old executor is stopped'; el('recovery-reason').oninput();
  assert.equal(el('fail-stopped').disabled,false);
  await el('jobs').children[0].onclick(); await flush();
  assert.equal(el('confirmed-stopped').checked,false,'selecting a job resets the attestation');
  assert.equal(el('fail-stopped').disabled,true);
  row.state='failed'; el('refresh-jobs').onclick(); await flush();
  assert.equal(el('retry-job').disabled,false);
  console.log('UI contracts passed: uncertain submission, same key, replay seek/play/live, terminal controls');
})().catch(error=>{console.error(error);process.exitCode=1;});
