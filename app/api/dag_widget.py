"""Self-contained dark-mode DAG Visualizer floating widget injected into Swagger UI (/docs)."""

from __future__ import annotations

DAG_WIDGET_SNIPPET = """
<style>
  #dag-fab {
    position: fixed;
    right: 22px;
    bottom: 22px;
    z-index: 9999;
    background: linear-gradient(135deg, #1f6feb 0%, #6e40c9 100%);
    color: #fff;
    border: 1px solid #388bfd;
    border-radius: 999px;
    padding: 10px 18px;
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    box-shadow: 0 8px 28px rgba(31, 111, 235, 0.45);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }
  #dag-fab:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 32px rgba(110, 64, 201, 0.55);
  }
  #dag-panel {
    position: fixed;
    right: 22px;
    bottom: 72px;
    width: min(740px, calc(100vw - 44px));
    height: 460px;
    z-index: 9998;
    background: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 14px;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.85);
    display: none;
    flex-direction: column;
    overflow: hidden;
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
  }
  #dag-panel.open { display: flex; }
  .dag-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 14px;
    background: #161b22;
    border-bottom: 1px solid #262c3a;
    gap: 8px;
  }
  .dag-title { font-size: 13px; font-weight: 700; color: #f0f6fc; }
  .dag-controls {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 8px 14px;
    background: #11151d;
    border-bottom: 1px solid #21262d;
    align-items: center;
  }
  .dag-controls input, .dag-controls select {
    background: #0b0d12;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 12px;
  }
  .dag-controls select { flex: 1; min-width: 180px; }
  .dag-btn {
    background: #21262d;
    color: #e6edf3;
    border: 1px solid #384152;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
    font-weight: 600;
  }
  .dag-btn:hover { background: #2d3543; }
  .dag-btn-primary {
    background: #1f6feb;
    border-color: #388bfd;
    color: #fff;
  }
  .dag-btn-primary:hover { background: #388bfd; }
  .dag-canvas-wrap {
    flex: 1;
    overflow: auto;
    position: relative;
    background: radial-gradient(circle at 1px 1px, #1f2633 1px, transparent 0);
    background-size: 20px 20px;
  }
  .dag-footer {
    padding: 6px 14px;
    font-size: 11px;
    color: #8b949e;
    background: #161b22;
    border-top: 1px solid #21262d;
    display: flex;
    justify-content: space-between;
    gap: 10px;
  }
  .dag-legend { display: flex; gap: 10px; flex-wrap: wrap; }
  .dag-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
</style>

<button id="dag-fab" title="Open Visual DAG Graph">🔀 DAG Visualizer</button>

<div id="dag-panel">
  <div class="dag-header">
    <span class="dag-title">🔀 Live DAG Task Visualizer (Sequential &amp; Parallel Waves)</span>
    <button class="dag-btn" id="dag-close">✕</button>
  </div>
  <div class="dag-controls">
    <input id="dag-apikey" type="text" value="acme-admin-key" placeholder="X-API-Key" style="width:135px" />
    <select id="dag-task-select"><option value="">— Click Refresh to load tasks —</option></select>
    <button class="dag-btn" id="dag-refresh">↻ Refresh</button>
    <button class="dag-btn dag-btn-primary" id="dag-run-demo">⚡ Run Parallel Demo</button>
  </div>
  <div class="dag-canvas-wrap" id="dag-canvas-wrap">
    <div style="padding:32px;text-align:center;color:#8b949e;font-size:13px;">
      Select a task above or click <b>⚡ Run Parallel Demo</b> to see parallel &amp; sequential DAG waves live.
    </div>
  </div>
  <div class="dag-footer">
    <div class="dag-legend">
      <span><i class="dag-dot" style="background:#3fb950"></i>completed</span>
      <span><i class="dag-dot" style="background:#d29922"></i>waiting_confirmation</span>
      <span><i class="dag-dot" style="background:#58a6ff"></i>running</span>
      <span><i class="dag-dot" style="background:#f85149"></i>failed/deferred</span>
      <span><i class="dag-dot" style="background:#6e7681"></i>pending</span>
    </div>
    <span id="dag-meta">Ready</span>
  </div>
</div>

<script>
(function() {
  const fab = document.getElementById('dag-fab');
  const panel = document.getElementById('dag-panel');
  const closeBtn = document.getElementById('dag-close');
  const apiKeyInput = document.getElementById('dag-apikey');
  const selectEl = document.getElementById('dag-task-select');
  const refreshBtn = document.getElementById('dag-refresh');
  const demoBtn = document.getElementById('dag-run-demo');
  const canvasWrap = document.getElementById('dag-canvas-wrap');
  const metaEl = document.getElementById('dag-meta');

  const STATUS_COLOR = {
    completed: '#3fb950',
    waiting_confirmation: '#d29922',
    running: '#58a6ff',
    failed: '#f85149',
    deferred: '#f85149',
    skipped: '#a371f7',
    pending: '#6e7681'
  };

  function esc(str) {
    return String(str || '').replace(/[&<>"']/g, s => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[s]));
  }

  async function apiFetch(path, opts = {}) {
    const key = apiKeyInput.value.trim();
    const headers = Object.assign({'X-API-Key': key, 'Content-Type': 'application/json'}, opts.headers || {});
    const res = await fetch(path, Object.assign({}, opts, {headers}));
    if (!res.ok) throw new Error('HTTP ' + res.status);
    return res.json();
  }

  async function loadTasks(selectId) {
    metaEl.textContent = 'Loading tasks...';
    try {
      const tasks = await apiFetch('/tasks?limit=30');
      selectEl.innerHTML = '';
      if (!tasks.length) {
        selectEl.innerHTML = '<option value="">No tasks yet — click ⚡ Run Parallel Demo</option>';
        metaEl.textContent = '0 tasks';
        return;
      }
      tasks.forEach(t => {
        const opt = document.createElement('option');
        opt.value = t.id;
        opt.textContent = `[${t.status}] ${t.title} (${t.total_steps} steps)`;
        selectEl.appendChild(opt);
      });
      if (selectId) selectEl.value = selectId;
      await renderSelected();
    } catch (e) {
      metaEl.textContent = 'Error: ' + e.message;
    }
  }

  async function renderSelected() {
    const tid = selectEl.value;
    if (!tid) return;
    metaEl.textContent = 'Loading DAG...';
    try {
      const dag = await apiFetch(`/tasks/${tid}/dag`);
      drawDAG(dag);
      metaEl.textContent = `Waves: ${dag.total_waves} | Parallel: ${dag.has_parallel_steps ? 'YES ⚡' : 'No'} | Status: ${dag.status}`;
    } catch (e) {
      metaEl.textContent = 'Error: ' + e.message;
    }
  }

  function drawDAG(dag) {
    const colW = 240, rowH = 112, padX = 28, padY = 44, nodeW = 196, nodeH = 78;
    const waves = dag.waves || [];
    const maxRows = Math.max(1, ...waves.map(w => w.length));
    const width = Math.max(680, padX * 2 + waves.length * colW);
    const height = Math.max(300, padY + maxRows * rowH + 24);

    const nodesById = {};
    (dag.nodes || []).forEach(n => { nodesById[n.id] = n; });

    const pos = {};
    waves.forEach((wKeys, wi) => {
      const totalH = wKeys.length * rowH;
      const startY = padY + (maxRows * rowH - totalH) / 2;
      wKeys.forEach((k, ri) => {
        pos[k] = { x: padX + wi * colW, y: startY + ri * rowH };
      });
    });

    let svg = `<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">`;
    svg += `<defs><marker id="dag-arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#58a6ff"/></marker></defs>`;

    // Wave column headers
    waves.forEach((wKeys, wi) => {
      const x = padX + wi * colW;
      const isPar = wKeys.length > 1;
      const label = isPar ? `WAVE ${wi + 1} · ⚡ PARALLEL (${wKeys.length})` : `WAVE ${wi + 1}`;
      svg += `<text x="${x + 4}" y="22" fill="${isPar ? '#d2a8ff' : '#8b949e'}" font-size="11" font-weight="700">${label}</text>`;
      if (wi > 0) {
        svg += `<line x1="${x - 22}" y1="12" x2="${x - 22}" y2="${height - 12}" stroke="#21262d" stroke-dasharray="4 4"/>`;
      }
    });

    // Curved edges
    (dag.edges || []).forEach(e => {
      const a = pos[e.from], b = pos[e.to];
      if (!a || !b) return;
      const x1 = a.x + nodeW, y1 = a.y + nodeH / 2;
      const x2 = b.x - 4, y2 = b.y + nodeH / 2;
      const mx = (x1 + x2) / 2;
      svg += `<path d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" fill="none" stroke="#58a6ff" stroke-width="2" marker-end="url(#dag-arrow)" opacity="0.85"/>`;
    });

    // Nodes
    (dag.nodes || []).forEach(n => {
      const p = pos[n.id];
      if (!p) return;
      const col = STATUS_COLOR[n.status] || '#6e7681';
      const provText = n.provider ? `${n.provider}${n.model_name ? ' · ' + n.model_name : ''}` : 'no LLM call';
      const msText = n.execution_time_ms != null ? `${n.execution_time_ms}ms` : '';
      const spreadBadge = n.parallel_dispatch ? ' ⚡' : '';

      svg += `<g transform="translate(${p.x},${p.y})">`;
      svg += `<rect width="${nodeW}" height="${nodeH}" rx="10" fill="#161b22" stroke="${col}" stroke-width="1.8"/>`;
      svg += `<circle cx="14" cy="18" r="4.5" fill="${col}"/>`;
      svg += `<text x="25" y="22" fill="#f0f6fc" font-size="12" font-weight="700">${esc(n.id.slice(0, 22))}</text>`;
      svg += `<text x="12" y="40" fill="#79c0ff" font-size="11">agent: ${esc(n.agent_name)}${spreadBadge}</text>`;
      svg += `<text x="12" y="56" fill="#9aa7b8" font-size="10">${esc(provText.slice(0, 29))}</text>`;
      svg += `<text x="12" y="70" fill="${col}" font-size="10" font-weight="600">${esc(n.status)} ${esc(msText)}</text>`;
      svg += `</g>`;
    });

    svg += `</svg>`;
    canvasWrap.innerHTML = svg;
  }

  fab.addEventListener('click', () => {
    panel.classList.toggle('open');
    if (panel.classList.contains('open')) loadTasks();
  });
  closeBtn.addEventListener('click', () => panel.classList.remove('open'));
  refreshBtn.addEventListener('click', () => loadTasks(selectEl.value));
  selectEl.addEventListener('change', renderSelected);

  demoBtn.addEventListener('click', async () => {
    demoBtn.disabled = true;
    demoBtn.textContent = 'Running...';
    metaEl.textContent = 'Executing parallel multi-agent DAG...';
    try {
      const created = await apiFetch('/tasks', {
        method: 'POST',
        body: JSON.stringify({
          title: 'Parallel Growth Audit (2 Clouds)',
          goal: 'Վերլուծել վաճառքները և գտնել Երևանի ատամնաբուժարաններ միաժամանակ, ապա կազմել վաճառքի պլան։',
          task_type: 'growth_overview_parallel',
          input_payload: { query: 'ստոմատոլոգիա Երևան', limit: 3, propose_deal: false, offline_only: true }
        })
      });
      await loadTasks(created.id);
    } catch (e) {
      metaEl.textContent = 'Demo error: ' + e.message;
    } finally {
      demoBtn.disabled = false;
      demoBtn.textContent = '⚡ Run Parallel Demo';
    }
  });
})();
</script>
"""
