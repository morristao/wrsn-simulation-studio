'use strict';
// Reuse the original monitor's Canvas presentation for durable job snapshots.
window.jobViewer = (() => {
  const el = id => document.getElementById(id);
  let frames = [], index = 0, timer = null, following = true;
  const names = {starting:'準備中', running:'執行中', completed:'已完成', failed:'失敗'};
  function pause() { clearInterval(timer); timer = null; el('play').textContent = '播放回放'; }
  function draw() {
    el('timeline').disabled = frames.length === 0;
    el('timeline').max = Math.max(0, frames.length - 1);
    el('timeline').value = index;
    const state = frames[index];
    const c = el('map'), g = c.getContext('2d'), chart = el('chart'), p = chart.getContext('2d');
    g.clearRect(0, 0, c.width, c.height); p.clearRect(0, 0, chart.width, chart.height);
    el('frame-position').textContent = state ? `${following?'最新':'回放'} · ${index + 1} / ${frames.length} · 序號 ${state.seq}` : '尚無快照';
    el('status').textContent = state ? names[state.status] || state.status : '等待快照';
    el('time').textContent = state ? Number(state.sim_time).toFixed(1) : '—';
    el('alive').textContent = state?.sensors?.length ? `${state.alive_count} / ${state.sensors.length}` : '—';
    el('cars').replaceChildren(); el('details').textContent = '';
    if (!state) return;
    const meta = state.metadata || {}, dims = meta.field_dimensions || [1000, 1000];
    const scale = Math.min((c.width - 50) / dims[0], (c.height - 50) / dims[1]);
    const pos = xy => [25 + xy[0] * scale, c.height - 25 - xy[1] * scale];
    g.strokeStyle = '#30445b'; g.strokeRect(25, c.height-25-dims[1]*scale, dims[0]*scale, dims[1]*scale);
    for (const s of state.sensors || []) {
      const [x, y] = pos(s.position), f = Math.max(0, Math.min(1, s.energy_j/s.max_energy_j));
      g.fillStyle = s.alive ? `hsl(155 65% ${25+f*45}%)` : '#667080';
      g.beginPath(); g.arc(x, y, 4, 0, 2*Math.PI); g.fill();
    }
    for (const car of state.chargers || []) {
      const [x, y] = pos(car.position);
      g.strokeStyle = '#ffb45e'; g.beginPath(); g.arc(x, y, car.radius_m*scale, 0, 2*Math.PI); g.stroke();
      g.fillStyle = '#ffb45e'; g.fillRect(x-5, y-5, 10, 10);
      const li = document.createElement('li'); li.textContent = `車 ${car.id}：${car.energy_j.toFixed(1)} / ${car.max_energy_j.toFixed(1)} J`; el('cars').append(li);
    }
    p.strokeStyle = '#30445b'; p.strokeRect(45, 20, 530, 300);
    p.fillStyle = '#b4c5d8'; p.font = '18px system-ui'; p.fillText('100%', 0, 30); p.fillText('0%', 12, 320);
    p.fillText('0 s', 45, 350); p.fillText(`${Number(state.sim_time).toFixed(0)} s`, 440, 350);
    p.strokeStyle = '#65e1b2'; p.lineWidth = 3; p.beginPath();
    frames.slice(0, index+1).filter(f => f.sensors?.length).forEach((f, i) => {
      const x = 45 + 530*f.sim_time/Math.max(1, state.sim_time), y = 320 - 300*f.alive_count/f.sensors.length;
      i ? p.lineTo(x, y) : p.moveTo(x, y);
    }); p.stroke();
    el('details').style.whiteSpace = 'pre-wrap';
    el('details').textContent = `Run: ${state.run_id}\nSeed: ${meta.seed??'—'}\nEdge budget: ${meta.edge_budget??'—'}\nScenario SHA-256: ${meta.scenario_sha256??'—'}`;
  }
  el('timeline').oninput = () => { pause(); following = false; index = Number(el('timeline').value); draw(); };
  el('play').onclick = () => {
    if (timer) { pause(); return; }
    if (!frames.length) return;
    following = false; if (index >= frames.length-1) index = 0; draw(); el('play').textContent = '暫停回放';
    timer = setInterval(() => { if (index >= frames.length-1) { pause(); return; } index++; draw(); }, 500);
  };
  el('view-live').onclick = () => { pause(); following = true; index = Math.max(0, frames.length-1); draw(); };
  return {
    reset() { pause(); frames = []; index = 0; following = true; draw(); },
    update(items) {
      const oldSeq = frames[index]?.seq;
      frames = items;
      index = following ? Math.max(0, frames.length-1) : Math.max(0, frames.findIndex(f => f.seq === oldSeq));
      draw();
    },
    get frames() { return frames; }
  };
})();
