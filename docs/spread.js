/* The figure on the front page: negative binomial probabilities for two cell types with one mean and two dispersions.
   variance = mean + dispersion x mean^2; dispersion 0 is the Poisson distribution. */
(() => {
  const $ = (id) => document.getElementById(id), K = 40, s = { m: 6, a: 0.05, b: 0.9 };
  const pmf = (m, d) => {
    const p = [d > 1e-9 ? Math.exp(-Math.log1p(d * m) / d) : Math.exp(-m)];
    for (let k = 0; k < K; k++) p.push(p[k] * (1 + k * d) * m / ((k + 1) * (1 + d * m)));
    return p;
  };
  const variance = (m, d) => m + d * m * m;
  const num = (v) => v >= 99.95 ? v.toFixed(0) : v.toFixed(1);
  const el = (n, a, t) => `<${n} ${Object.entries(a).map(([k, v]) => `${k}="${typeof v === 'number' ? +v.toFixed(2) : v}"`).join(' ')}>${t ?? ''}</${n}>`;
  const field = $('field'), dist = $('dist'), mv = $('mv'), mean = $('mean'), knob = $('om');

  function draw() {
    const { m, a, b } = s, W = field.clientWidth, band = field.querySelector('.band').clientHeight, H = field.clientHeight;
    const step = W / (K + 1), x = (k) => (k + 0.5) * step, end = field.querySelector('.read').offsetLeft - 12, pa = pmf(m, a), pb = pmf(m, b);
    const top = Math.max(0.2, Math.max(...pa, ...pb) / 0.88), h = (p) => p / top * (band - 6), gap = step > 14 ? 3 : step > 9 ? 2 : 1.4;
    let o = '';
    for (const [d, p, up, c] of [[a, pa, 1, 'a'], [b, pb, 0, 'b']]) {
      const sd = Math.sqrt(variance(m, d)), l = Math.max(0, x(m - sd)), r = Math.min(W, x(m + sd)), y0 = up ? band : H - band;
      o += el('rect', { x: l, y: up ? 0 : y0, width: r - l, height: band, fill: `var(--${c}-zone)` });
      const marks = top > 0.3 ? [0.1, 0.2, 0.3, 0.4, 0.5] : [0.05, 0.1, 0.15];
      for (const g of marks) if (h(g) < band - 18) o += el('line', { x1: 0, x2: end, y1: up ? y0 - h(g) : y0 + h(g), y2: up ? y0 - h(g) : y0 + h(g), stroke: 'var(--ink)', 'stroke-opacity': 0.22 })
        + el('text', { x: end, y: (up ? y0 - h(g) : y0 + h(g)) + (up ? -5 : 15), 'text-anchor': 'end', 'font-size': 13 }, `${Math.round(g * 100)} %`);
      p.forEach((q, k) => { const t = Math.max(h(q), 0.6), zero = k === 0; o += el('rect', { x: x(k) - step / 2 + gap / 2 + (zero ? 1 : 0), y: (up ? y0 - t : y0) + (zero ? 1 : 0), width: step - gap - (zero ? 2 : 0), height: Math.max(0.5, t - (zero ? 2 : 0)), fill: zero ? 'var(--page)' : `var(--${c})`, stroke: zero ? `var(--${c})` : 'none', 'stroke-width': 2 }); });
      const tail = 1 - p.reduce((u, v) => u + v, 0); if (tail > 0.0005) o += el('text', { x: W - 6, y: up ? y0 - 12 : y0 + (step > 12 ? 24 : 19), 'text-anchor': 'end', 'font-size': 13 }, `${(tail * 100).toFixed(1)} % above ${K}`);
      o += el('g', { class: 'grip', 'data-d': c, style: 'cursor:ew-resize' }, el('rect', { x: r - 14, y: up ? 0 : y0, width: 28, height: band, fill: 'transparent' }) + el('line', { x1: r, x2: r, y1: up ? 0 : y0, y2: up ? band : H, stroke: `var(--${c})`, 'stroke-width': 2 }) + el('circle', { cx: r, cy: up ? 26 : H - 26, r: 8, fill: 'var(--page)', stroke: `var(--${c})`, 'stroke-width': 3 }));
    }
    for (let k = 0; k <= K; k += step > 12 ? 5 : 10) if ((step > 12 || k !== 30) && (k !== 35 || step > 18.4) && Math.abs(x(k) - x(m)) > 36) o += el('text', { x: x(k), y: band + (H - 2 * band) / 2 + 6, 'text-anchor': k === K ? 'end' : 'middle', 'font-size': 16 }, k === K ? `${K} counts` : k);
    o += el('line', { x1: x(m), x2: x(m), y1: 0, y2: H, stroke: 'var(--ink)', 'stroke-width': 3 });
    dist.innerHTML = dist.querySelector('title').outerHTML + o;
    mean.style.left = `${x(1) - 26}px`; mean.style.width = `${x(10) - x(1) + 52}px`; knob.style.left = `${x(m)}px`;
    chart(); words();
  }

  function chart() {
    const { m, a, b } = s, W = mv.clientWidth, H = mv.clientHeight, L = 44, R = 8, T = 34, B = 40, vmax = 110;
    const X = (v) => L + v / 10 * (W - L - R), Y = (v) => H - B - v / vmax * (H - T - B);
    const curve = (d) => 'M' + Array.from({ length: 51 }, (_, i) => `${X(i / 5).toFixed(1)} ${Y(variance(i / 5, d)).toFixed(1)}`).join('L');
    let o = el('text', { x: 0, y: 16, 'font-size': 16, 'font-weight': 600 }, 'Variance versus mean');
    for (const v of [0, 25, 50, 75, 100]) o += el('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: 'var(--line)' }) + el('text', { x: L - 9, y: Y(v) + 5, 'text-anchor': 'end', 'font-size': 14 }, v);
    for (const v of [0, 2, 4, 6, 8, 10]) o += el('text', { x: X(v), y: H - B + 22, 'text-anchor': 'middle', 'font-size': 14 }, v);
    o += el('line', { x1: X(m), x2: X(m), y1: T, y2: H - B, stroke: 'var(--ink)', 'stroke-width': 3 });
    o += el('path', { d: curve(0), fill: 'none', stroke: 'var(--ink)', 'stroke-width': 1.5, 'stroke-dasharray': '2 5' }) + el('text', { x: m > 7.2 ? X(m) - 9 : W - R, y: Y(m > 7.2 ? m : 10) + 19, 'text-anchor': 'end', 'font-size': 14 }, 'Poisson');
    const same = Math.abs(a - b) < 0.015; // then both colours stay visible
    for (const [d, c] of [[a, 'a'], [b, 'b']]) o += el('path', { d: curve(d), fill: 'none', stroke: `var(--${c})`, 'stroke-width': 4, 'stroke-dasharray': same && c === 'b' ? '9 9' : 'none' });
    for (const [d, c] of [[a, 'a'], [b, 'b']]) o += el('circle', { cx: X(m), cy: Y(variance(m, d)), r: same && c === 'b' ? 4.5 : 9, fill: `var(--${c})`, stroke: 'var(--page)', 'stroke-width': same && c === 'b' ? 0 : 3 });
    mv.innerHTML = mv.querySelector('title').outerHTML + o;
  }

  function words() {
    const { m, a, b } = s, va = variance(m, a), vb = variance(m, b), z = (d) => (pmf(m, d)[0] * 100).toFixed(1);
    const set = (i, t) => { $(i).textContent = t; };
    set('va', num(va)); set('vb', num(vb)); set('za', z(a)); set('zb', z(b)); set('oa', a.toFixed(2)); set('ob', b.toFixed(2)); set('om', m.toFixed(1));
    set('fa1', num(va)); set('fb1', num(vb)); set('fa3', a.toFixed(2)); set('fb3', b.toFixed(2));
    for (const i of ['fa2', 'fb2']) set(i, m.toFixed(1)); for (const i of ['fa4', 'fb4']) set(i, m.toFixed(1) + '²');
    const r = Math.max(va, vb) / Math.min(va, vb); $('plate-h').innerHTML = r < 1.05 ? 'Equal mean, <b>equal</b> variance' : `Equal mean, <b>${r.toFixed(1)}\u00a0times</b> the variance`;
    mean.setAttribute('aria-valuetext', `mean ${m.toFixed(1)}`);
    $('da').setAttribute('aria-valuetext', `dispersion ${a.toFixed(2)}, variance ${num(va)}`); $('db').setAttribute('aria-valuetext', `dispersion ${b.toFixed(2)}, variance ${num(vb)}`);
    dist.querySelector('title').textContent = `Two count distributions with average ${m.toFixed(1)}. Cell type A has variance ${num(va)} and ${z(a)} percent of cells at zero, cell type B has variance ${num(vb)} and ${z(b)} percent of cells at zero.`;
    mv.querySelector('title').textContent = `Variance against average: at average ${m.toFixed(1)} the curve of cell type A is at ${num(va)}, the curve of cell type B at ${num(vb)}, the Poisson line at ${num(m)}.`;
  }

  const sync = () => { mean.value = s.m; $('da').value = s.a; $('db').value = s.b; draw(); };
  let moved = false;
  mean.addEventListener('input', () => { moved = true; s.m = +mean.value; draw(); });
  $('da').addEventListener('input', (e) => { moved = true; s.a = +e.target.value; draw(); });
  $('db').addEventListener('input', (e) => { moved = true; s.b = +e.target.value; draw(); });

  // the edge of the darker zone can be pulled as well
  dist.addEventListener('pointerdown', (e) => {
    const g = e.target.closest('.grip'); if (!g) return; const d = g.dataset.d; e.preventDefault(); moved = true;
    const move = (ev) => { const q = field.getBoundingClientRect(), sd = Math.max(0, (ev.clientX - q.left) / (q.width / (K + 1)) - 0.5 - s.m); s[d] = Math.min(1, Math.max(0, Math.round((sd * sd - s.m) / (s.m * s.m) * 100) / 100)); sync(); };
    const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up); removeEventListener('pointercancel', up); };
    addEventListener('pointermove', move); addEventListener('pointerup', up); addEventListener('pointercancel', up);
  });

  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($(b.dataset.copy).textContent); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren($(b.dataset.copy)); b.textContent = 'Selected'; }
    setTimeout(() => { b.textContent = 'Copy'; }, 1600);
  }));

  new ResizeObserver(draw).observe(field); draw();
  // once at the start: the lower distribution widens while the average stays
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const t0 = performance.now(), end = s.b, go = (t) => { if (moved) return; const u = Math.min(1, Math.max(0, (t - t0) / 1100)), v = 1 - (1 - u) ** 3; s.b = +(s.a + (end - s.a) * v).toFixed(2); sync(); if (u < 1) requestAnimationFrame(go); };
    requestAnimationFrame(go);
  }
})();
