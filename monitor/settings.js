'use strict';
(() => {
  const el = id => document.getElementById(id);
  const form = el('settings-form');
  const platform = document.documentElement.dataset.platform === 'jobs';
  let selected = null, offset = 0;
  const fields = ['name', 'description', 'seed', 'horizon', 'edge_budget', 'interval'];
  const defaults = {name:platform?'短程流程測試':'', description:'', seed:603, horizon:platform?1:30000, edge_budget:platform?8:2048, interval:0.2};
  const message = value => { el('settings-message').textContent = value; };
  async function api(path='', options={}) {
    const r = await fetch('/api/settings' + path, options);
    if (r.status === 204) return null;
    const text = await r.text();
    let data;
    try { data = JSON.parse(text); }
    catch { throw new Error(`HTTP ${r.status}：請求無法處理`); }
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }
  function edit(row) {
    selected = row;
    for (const key of fields) form.elements[key].value = (row || defaults)[key];
    el('settings-delete').disabled = !row;
    el('settings-command').textContent = platform
      ? `直接以表單參數提交；${row ? '已載入設定版本 ' + row.version : '短程預設僅供流程測試'}，不會更動既有任務。`
      : row
      ? `DATABASE_URL 已設定後，下次啟動：\n.venv/bin/python scripts/monitor.py --config-id ${row.id}\n目前讀取版本：${row.version}；執行中的模擬不受修改影響。`
      : '新增設定後，選取該設定可取得啟動指令。';
  }
  async function load() {
    const data = await api(`?limit=20&offset=${offset}`);
    el('settings-list').replaceChildren(...data.items.map(row => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = `${row.name} · v${row.version}`;
      button.onclick = async () => {
        try { edit(await api('/' + row.id)); message('已讀取設定'); }
        catch (error) { message(error.message); }
      };
      return button;
    }));
    el('settings-prev').disabled = offset === 0;
    el('settings-next').disabled = data.items.length < 20;
    el('settings-page').textContent = `第 ${offset / 20 + 1} 頁`;
  }
  let busy = false;
  async function mutation(action) {
    if (busy) return;
    busy = true;
    el('settings-fields').disabled = true;
    try { await action(); }
    catch (error) { message(error.message); }
    finally { busy = false; el('settings-fields').disabled = false; }
  }
  form.onsubmit = event => {
    event.preventDefault();
    mutation(async () => {
      const data = Object.fromEntries(fields.map(key => [key,
        ['name','description'].includes(key) ? form.elements[key].value : Number(form.elements[key].value)]));
      if (selected) data.version = selected.version;
      const row = await api(selected ? '/' + selected.id : '', {
        method: selected ? 'PUT' : 'POST', headers: {'Content-Type':'application/json'}, body:JSON.stringify(data)
      });
      edit(row);
      await load();
      message('已儲存至 PostgreSQL；下次啟動時可載入');
    });
  };
  el('settings-new').onclick = () => { if (!busy) { edit(null); message('建立新設定'); } };
  el('settings-delete').onclick = () => mutation(async () => {
    if (!selected || !confirm(`刪除設定「${selected.name}」？`)) return;
    await api('/' + selected.id + '?version=' + selected.version, {method:'DELETE'});
    edit(null); offset=0; await load(); message('已刪除設定');
  });
  el('settings-refresh').onclick = () => load().catch(error => message(error.message));
  el('settings-prev').onclick = () => { offset=Math.max(0,offset-20); load().catch(error=>message(error.message)); };
  el('settings-next').onclick = () => { offset+=20; load().catch(error=>message(error.message)); };
  edit(null);
  load().catch(error => message(error.message));
})();
