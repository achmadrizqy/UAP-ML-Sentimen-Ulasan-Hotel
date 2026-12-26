(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const pct = (v, d = 1) => (v * 100).toFixed(d) + '%';
  const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const EXAMPLES = [
    'The staff were incredibly friendly and the room was spotless.',
    'The room was dirty and the staff were rude. Never again.',
    'Great location and a lovely breakfast, but the bathroom was small and noisy.',
    'Not bad at all, we really enjoyed our stay.',
    'Nothing to complain about, everything was perfect.',
    'Terrible experience. The air conditioning was broken and nobody helped us.',
  ];

  // Ikon statis (aman: bukan dari input pengguna)
  const ICONS = {
    positive: '<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="24" cy="24" r="20"/><path d="M15 25l6 6 12-13"/></svg>',
    negative: '<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="24" cy="24" r="20"/><path d="M17 17l14 14M31 17L17 31"/></svg>',
    ambiguous: '<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="24" cy="24" r="20"/><path d="M19 19c0-3 2.5-5 5-5s5 2 5 4.5c0 4-5 4-5 8"/><circle cx="24" cy="34" r="1.2" fill="currentColor"/></svg>',
  };

  const landing = $('#landing');
  const appEl = $('#app');
  const review = $('#review');
  const countEl = $('#count');
  const analyzeBtn = $('#analyze');
  const errorEl = $('#error');
  const loadingEl = $('#loading');
  const resultsEl = $('#results');
  const verdictEl = $('#verdict');
  const agreeEl = $('#agree');
  const detailHead = $('#detail-head');
  let current = { text: '', models: [] };
  let entered = false;

  /* ---------- landing: sentuh di mana saja ---------- */
  function enter() {
    if (entered) return;
    entered = true;
    document.body.classList.remove('is-landing');
    appEl.hidden = false;
    window.scrollTo(0, 0);
    const finish = () => {
      landing.hidden = true;
      const h = $('#app h1');
      if (h) h.focus({ preventScroll: true });
    };
    if (reduceMotion) {
      finish();
    } else {
      landing.classList.add('leaving');
      setTimeout(finish, 560);
    }
  }
  landing.addEventListener('click', enter);
  document.addEventListener('keydown', (e) => {
    if (!entered && (e.key === 'Enter' || e.key === ' ' || e.key === 'ArrowDown')) {
      e.preventDefault();
      enter();
    }
  });
  if (location.hash === '#app') enter();   // lewati landing (berguna saat pengembangan)
  else landing.focus({ preventScroll: true });

  /* ---------- tabs ---------- */
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === 'tab-' + btn.dataset.tab));
    });
  });

  /* ---------- input ---------- */
  review.addEventListener('input', () => (countEl.textContent = review.value.length));
  review.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') analyze();
  });
  $('#clear').addEventListener('click', () => {
    review.value = '';
    countEl.textContent = 0;
    clearResults();
    errorEl.hidden = true;
    review.focus();
  });
  EXAMPLES.forEach((t) => {
    const b = el('button', 'chip', t.length > 42 ? t.slice(0, 40) + '...' : t);
    b.type = 'button';
    b.title = t;
    b.addEventListener('click', () => {
      review.value = t;
      countEl.textContent = t.length;
      analyze();
    });
    $('#examples').appendChild(b);
  });
  analyzeBtn.addEventListener('click', analyze);

  function clearResults() {
    resultsEl.replaceChildren();
    verdictEl.replaceChildren();
    verdictEl.hidden = true;
    agreeEl.hidden = true;
    detailHead.hidden = true;
  }

  /* ---------- api ---------- */
  async function post(url, body) {
    const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || 'Terjadi kesalahan pada server.');
    return data;
  }

  async function analyze() {
    const text = review.value.trim();
    errorEl.hidden = true;
    if (text.length < 3) {
      showError('Tulis ulasan terlebih dahulu (minimal 3 karakter).');
      return;
    }
    analyzeBtn.disabled = true;
    loadingEl.hidden = false;
    try {
      const data = await post('/api/predict', { text });
      current = { text: data.text, models: Object.keys(data.results) };
      renderResults(data);
    } catch (e) {
      showError(e.message);
    } finally {
      analyzeBtn.disabled = false;
      loadingEl.hidden = true;
    }
  }

  function showError(msg) {
    errorEl.textContent = msg;
    errorEl.hidden = false;
  }

  /* ---------- render prediksi ---------- */
  function renderVerdict(data) {
    const v = data.verdict;
    const entries = Object.values(data.results);
    verdictEl.replaceChildren();

    const card = el('section', 'verdict ' + v.kind);
    card.setAttribute('aria-live', 'polite');
    const icon = el('div', 'v-icon');
    icon.innerHTML = ICONS[v.kind];
    card.appendChild(icon);

    const body = el('div', 'v-body');
    body.appendChild(el('div', 'v-kicker', entries.length > 1 ? 'Hasil kesepakatan kedua model' : 'Hasil model'));
    body.appendChild(el('div', 'v-label', v.label));
    body.appendChild(el('div', 'v-sub',
      v.kind === 'ambiguous'
        ? 'Tidak dikategorikan sebagai positif maupun negatif'
        : 'Keyakinan rata-rata ' + pct(v.confidence)));

    const chips = el('div', 'v-chips');
    entries.forEach((r) => {
      const chip = el('span', 'v-chip');
      chip.append(r.name + ': ');
      chip.appendChild(el('b', r.label === 'Positif' ? 'pos' : 'neg', r.label));
      chip.append(' ' + pct(r.confidence, 0));
      chips.appendChild(chip);
    });
    body.appendChild(chips);
    card.appendChild(body);
    verdictEl.appendChild(card);
    verdictEl.hidden = false;

    agreeEl.className = 'agree ' + (v.kind === 'ambiguous' ? 'no' : 'yes');
    agreeEl.textContent = v.reason;
    agreeEl.hidden = false;
  }

  function renderResults(data) {
    resultsEl.replaceChildren();
    renderVerdict(data);
    detailHead.hidden = false;

    Object.entries(data.results).forEach(([key, r]) => {
      const card = el('article', 'card');
      const head = el('div', 'res-head');
      head.appendChild(el('h3', '', r.name));
      head.appendChild(el('span', 'badge ' + (r.label === 'Positif' ? 'pos' : 'neg'), r.label));
      card.appendChild(head);

      const big = el('div', 'big', pct(r.confidence));
      big.appendChild(el('small', '', '  keyakinan'));
      card.appendChild(big);

      const meter = el('div', 'meter');
      const n = el('div', 'n'); n.style.width = pct(1 - r.prob_positive);
      const p = el('div', 'p'); p.style.width = pct(r.prob_positive);
      meter.append(n, p);
      card.appendChild(meter);
      const legend = el('div', 'meter-legend');
      legend.append(el('span', '', 'Negatif ' + pct(1 - r.prob_positive)), el('span', '', 'Positif ' + pct(r.prob_positive)));
      card.appendChild(legend);

      const stats = el('div', 'stats');
      stats.appendChild(el('span', '', 'Waktu prediksi: ' + r.latency_ms + ' ms'));
      card.appendChild(stats);

      const btn = el('button', 'btn small', 'Jelaskan kata berpengaruh (LIME)');
      btn.type = 'button';
      const box = el('div', 'explain-box');
      box.hidden = true;
      btn.addEventListener('click', () => explain(key, btn, box));
      card.append(btn, box);
      resultsEl.appendChild(card);
    });
  }

  /* ---------- LIME ---------- */
  async function explain(key, btn, box) {
    btn.disabled = true;
    const old = btn.textContent;
    btn.textContent = 'Menghitung... (bisa beberapa detik)';
    try {
      const data = await post('/api/explain', { text: current.text, model: key });
      renderExplain(box, data);
      box.hidden = false;
    } catch (e) {
      box.replaceChildren(el('p', 'alert', e.message));
      box.hidden = false;
    } finally {
      btn.disabled = false;
      btn.textContent = old;
    }
  }

  function renderExplain(box, data) {
    box.replaceChildren();
    const weights = new Map(data.words.map((w) => [w.word.toLowerCase(), w.weight]));
    const maxAbs = Math.max(...data.words.map((w) => Math.abs(w.weight)), 1e-9);

    box.appendChild(el('p', 'muted small', 'Hijau mendorong ke Positif, merah mendorong ke Negatif (LIME, ' + data.seconds + ' detik).'));

    const hl = el('div', 'hl');
    current.text.split(/(\w+)/).forEach((tok) => {
      const w = weights.get(tok.toLowerCase());
      if (w === undefined || !/\w/.test(tok)) {
        hl.appendChild(document.createTextNode(tok));
        return;
      }
      const mark = el('mark', '', tok);
      const a = 0.15 + 0.55 * (Math.abs(w) / maxAbs);
      mark.style.background = w > 0 ? `rgba(22,163,74,${a})` : `rgba(220,38,38,${a})`;
      mark.title = (w > 0 ? '+' : '') + w.toFixed(3);
      hl.appendChild(mark);
    });
    box.appendChild(hl);

    const list = el('div', 'words');
    [...data.words].sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).forEach((w) => {
      const row = el('div', 'word-row');
      row.appendChild(el('span', 'w', w.word));
      const bar = el('div', 'word-bar');
      const fill = el('span');
      const half = (Math.abs(w.weight) / maxAbs) * 50;
      fill.style.width = half + '%';
      fill.style.left = w.weight > 0 ? '50%' : 50 - half + '%';
      fill.style.background = w.weight > 0 ? 'var(--pos)' : 'var(--neg)';
      bar.append(fill, el('span', 'mid'));
      row.appendChild(bar);
      row.appendChild(el('span', 'v', (w.weight > 0 ? '+' : '') + w.weight.toFixed(3)));
      list.appendChild(row);
    });
    box.appendChild(list);
  }

  /* ---------- status + tab perbandingan ---------- */
  async function loadStatus() {
    const statusEl = $('#status');
    try {
      const s = await (await fetch('/api/status')).json();
      statusEl.replaceChildren();
      [['bilstm', 'BiLSTM'], ['distilbert', 'DistilBERT']].forEach(([k, name]) => {
        const ok = k in s.loaded;
        const pill = el('span', 'pill ' + (ok ? 'ok' : 'bad'), name + (ok ? ' siap' : ' tidak tersedia'));
        if (!ok && s.errors[k]) pill.title = s.errors[k];
        statusEl.appendChild(pill);
      });
      if (typeof s.ambiguous_below === 'number') $('#thr').textContent = Math.round(s.ambiguous_below * 100);
      renderMetrics(s.metrics);
    } catch {
      $('#status').textContent = 'Gagal menghubungi server.';
    }
  }

  function renderMetrics(m) {
    const a = m.bilstm, b = m.distilbert;
    const barsEl = $('#metrics-bars');
    barsEl.replaceChildren();
    if (!a && !b) {
      barsEl.appendChild(el('p', 'muted', 'File hasil evaluasi belum ada di folder results/.'));
      return;
    }
    const keys = [['accuracy', 'Accuracy'], ['precision_macro', 'Precision (macro)'], ['recall_macro', 'Recall (macro)'], ['f1_macro', 'F1 (macro)']];
    const scale = (v) => Math.max(0, Math.min(100, ((v - 0.8) / 0.2) * 100));
    keys.forEach(([k, label]) => {
      const wrap = el('div', 'metric');
      wrap.appendChild(el('div', 'name', label));
      [[a, 'a'], [b, 'b']].forEach(([mm, cls]) => {
        if (!mm) return;
        const row = el('div', 'bar');
        row.appendChild(el('span', '', mm.model));
        const track = el('div', 'track');
        const fill = el('div', 'fill ' + cls);
        fill.style.width = scale(mm[k]) + '%';
        track.appendChild(fill);
        row.appendChild(track);
        row.appendChild(el('span', 'val', pct(mm[k], 2)));
        wrap.appendChild(row);
      });
      barsEl.appendChild(wrap);
    });

    const table = $('#metrics-table');
    table.replaceChildren();
    const head = el('tr');
    ['Model', 'Parameter', 'Waktu training', 'Epoch', 'Test loss'].forEach((h) => head.appendChild(el('th', '', h)));
    table.appendChild(head);
    [a, b].filter(Boolean).forEach((mm) => {
      const tr = el('tr');
      [mm.model, mm.n_params.toLocaleString('id-ID'), mm.train_minutes + ' menit', mm.epochs_run, mm.test_loss.toFixed(4)]
        .forEach((v) => tr.appendChild(el('td', '', String(v))));
      table.appendChild(tr);
    });
  }

  loadStatus();
})();
