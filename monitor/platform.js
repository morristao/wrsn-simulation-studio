'use strict';
(() => {
  const el = id => document.getElementById(id), form = el('settings-form');
  const labels = {queued:'排隊中', running:'執行中', succeeded:'已完成', failed:'失敗'};
  let selected = null, selectedId = null, generation = 0, offset = 0, busy = false, received = 0;
  const message = text => { el('job-message').textContent = text; };
  async function api(path, options = {}) {
    const r = await fetch(path, options), text = await r.text();
    let data; try { data = JSON.parse(text); } catch { throw new Error(`HTTP ${r.status}：無法讀取回應，請重試`); }
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }
  function pendingKey(path, body) {
    // Persist uncertain requests through refresh; a new logical run gets a new key.
    const storageKey = 'wrsn-pending:' + path;
    let old; try { old = JSON.parse(sessionStorage.getItem(storageKey)); } catch { /* new intent */ }
    if (!old || old.body !== body) { old = {body, key:crypto.randomUUID()}; sessionStorage.setItem(storageKey, JSON.stringify(old)); }
    return {storageKey, key:old.key};
  }
  async function enqueue(path, payload) {
    const body = JSON.stringify(payload), pending = pendingKey(path, body);
    const row = await api(path, {method:'POST', headers:{'Content-Type':'application/json', 'Idempotency-Key':pending.key}, body});
    sessionStorage.removeItem(pending.storageKey);
    await select(row.id); await listing();
    message('已持久接受任務，等待 Worker 領取。');
  }
  function buttons() {
    el('submit-job').disabled = busy;
    el('fail-stopped').disabled = busy || selected?.state !== 'running' || !el('confirmed-stopped').checked || !el('recovery-reason').value.trim();
    el('retry-job').disabled = busy || selected?.state !== 'failed';
    el('download').disabled = !selected || !window.jobViewer.frames.length;
  }
  async function mutate(action) {
    if (busy) return; busy = true; buttons();
    try { await action(); } catch (error) { message(error.message); }
    finally { busy = false; buttons(); }
  }
  async function select(id) {
    generation++; selectedId = id; selected = null;
    el('confirmed-stopped').checked = false; el('recovery-reason').value = '';
    window.jobViewer.reset(); buttons();
    history.replaceState(null, '', '#job=' + id);
    await detail();
  }
  async function detail() {
    if (!selectedId) return;
    const id = selectedId, current = generation;
    const known = window.jobViewer.frames;
    const after = known.length ? known[known.length-1].seq : -1;
    const [row, replay] = await Promise.all([api('/api/jobs/' + id), api('/api/jobs/' + id + '/frames?after_seq=' + after)]);
    if (current !== generation) return;
    selected = row; received = performance.now();
    el('connection').textContent = `已連線 · ${labels[row.state]} · ${id}`;
    el('job-summary').textContent = `${row.payload.name} · ${labels[row.state]}\n建立：${row.created_at}\n開始：${row.started_at || '尚未開始'}\nWorker：${row.worker_id || '尚未領取'}${row.retry_of ? '\n重送來源：' + row.retry_of : ''}${row.error ? '\n原因：' + row.error : ''}`;
    el('recovery-owner').textContent = `任務：${id} · Worker：${row.worker_id || '尚未領取'} · ${labels[row.state]}`;
    el('result').textContent = JSON.stringify(row, null, 2);
    const bySeq = new Map([...window.jobViewer.frames, ...replay.items].map(frame => [frame.seq, frame]));
    let items = [...bySeq.values()].sort((a, b) => a.seq-b.seq);
    if (items.length > 300) items = [items[0], ...items.slice(-299)];
    if (!items.length && row.result?.type === 'simulation_snapshot') items.push(row.result);
    window.jobViewer.update(items);
    el('notice').textContent = row.error || '每 2 秒同步；快照抽樣保存，最多保留首筆與最近 299 筆。回放不是完整事件紀錄或正式 Alive-AUC。';
    buttons();
  }
  async function listing() {
    const current = ++listing.version;
    const filter = el('stalled-only').checked;
    const seconds = Number(el('stalled-seconds').value);
    if (filter && (!Number.isInteger(seconds) || seconds < 1 || seconds > 2147483647)) throw new Error('門檻必須為正整數秒');
    const data = await api(`/api/jobs?limit=20&offset=${offset}${filter?'&stalled_after_seconds='+seconds:''}`);
    if (current !== listing.version) return;
    el('jobs').replaceChildren(...data.items.map(row => {
      const button = document.createElement('button'); button.type = 'button';
      button.textContent = `${row.name} · ${labels[row.state]} · ${row.id}`;
      button.onclick = () => select(row.id).catch(error => message(error.message)); return button;
    }));
    if (!data.items.length) el('jobs').textContent = '目前沒有符合條件的任務。';
    el('jobs-prev').disabled = offset === 0; el('jobs-next').disabled = data.items.length < 20;
    el('jobs-page').textContent = `第 ${offset/20+1} 頁`;
  }
  listing.version = 0;
  el('submit-job').onclick = () => {
    if (!form.reportValidity()) return;
    const payload = Object.fromEntries(new FormData(form));
    for (const key of ['seed', 'horizon', 'edge_budget', 'interval']) payload[key] = Number(payload[key]);
    mutate(() => enqueue('/api/jobs', payload));
  };
  el('confirmed-stopped').onchange = buttons; el('recovery-reason').oninput = buttons;
  el('fail-stopped').onclick = () => mutate(async () => {
    if (!selected || !el('confirmed-stopped').checked) return;
    await api('/api/jobs/' + selected.id + '/fail-stopped', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({worker_id:selected.worker_id, confirmed_stopped:true, reason:el('recovery-reason').value.trim()})});
    await detail(); await listing(); message('已保留原任務並標記失敗；可用原設定重新送件。');
  });
  el('retry-job').onclick = () => mutate(() => enqueue('/api/jobs/' + selected.id + '/retry', {}));
  el('refresh-jobs').onclick = () => refresh().catch(error => message(error.message));
  el('stalled-only').onchange = el('stalled-seconds').onchange = () => { offset = 0; listing().catch(error => message(error.message)); };
  el('jobs-prev').onclick = () => { offset = Math.max(0, offset-20); listing().catch(error => message(error.message)); };
  el('jobs-next').onclick = () => { offset += 20; listing().catch(error => message(error.message)); };
  el('download').onclick = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify({job:selected, frames:window.jobViewer.frames, sampled:true})], {type:'application/json'}));
    const a = document.createElement('a'); a.href = url; a.download = `wrsn-${selected.id}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  async function refresh() {
    await listing(); await detail();
    const s = await api('/api/jobs/statistics');
    el('statistics').textContent = `DB 任務：成功 ${s.actual_succeeded}／失敗 ${s.actual_failed}。事件投影：已統計 ${s.completed}／待發布 ${s.pending_publish}／待統計 ${s.pending_statistics}。Kafka 為可選功能；未啟動時事件會保留待發。`;
  }
  setInterval(() => { el('age').textContent = received ? ((performance.now()-received)/1000).toFixed(1) : '—'; }, 500);
  (async () => {
    const match = location.hash.match(/^#job=([0-9a-f-]{36})$/);
    if (match) { try { await select(match[1]); } catch (error) { message(error.message); } }
    async function poll() { try { await refresh(); } catch (error) { message(error.message); } setTimeout(poll, 2000); }
    await poll(); buttons();
  })();
})();
