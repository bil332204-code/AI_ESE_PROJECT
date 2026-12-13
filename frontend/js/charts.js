/* Minimal SVG charts for ALERT-GSG (no dependencies).
   Rules: thin bars capped at 24px with 4px rounded data ends, 2px lines, >=8px markers
   with a surface ring, hairline grid, one axis, a legend for >=2 series, tooltips on hover,
   text in ink colours (never the series colour). */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const INK = "#14261d", INK2 = "#5b6b63", GRID = "#e7e4da", AXIS = "#c9c4b6";

  function el(tag, attrs = {}, parent) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function text(parent, x, y, s, attrs = {}) {
    const t = el("text", { x, y, fill: INK2, "font-size": 12, ...attrs }, parent);
    t.textContent = s;
    return t;
  }
  let tipEl;
  function tip(html, ev) {
    if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "viz-tip"; document.body.appendChild(tipEl); }
    if (html === null) { tipEl.style.display = "none"; return; }
    tipEl.innerHTML = html;
    tipEl.style.display = "block";
    const w = tipEl.offsetWidth;
    tipEl.style.left = Math.min(ev.clientX + 14, window.innerWidth - w - 10) + "px";
    tipEl.style.top = ev.clientY + 14 + "px";
  }
  const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
  function niceMax(v) {
    if (v <= 0) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }
  // Rounded data end, square at the baseline (horizontal bar growing to the right).
  function hbarPath(x0, y, w, h, r) {
    r = Math.max(0, Math.min(r, h / 2, w));
    if (w <= 0) return "";
    return `M${x0},${y} H${x0 + w - r} Q${x0 + w},${y} ${x0 + w},${y + r} V${y + h - r} Q${x0 + w},${y + h} ${x0 + w - r},${y + h} H${x0} Z`;
  }

  /** Horizontal bar chart with optional error bars.
   *  rows: [{label, value, sd, color, emphasis, note}] */
  function barChart(container, rows, opts = {}) {
    container.innerHTML = "";
    rows = [...rows].sort((a, b) => b.value - a.value);
    const W = opts.width || 900, barH = 20, gap = 14, left = opts.left || 210, right = 70, top = 8;
    const H = top + rows.length * (barH + gap) + 34;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "bar chart" }, container);
    const maxV = niceMax(Math.max(...rows.map((r) => r.value + (r.sd || 0)), opts.minMax || 0));
    const minV = Math.min(0, ...rows.map((r) => r.value));
    const x = (v) => left + ((v - minV) / (maxV - minV)) * (W - left - right);
    const fmt = opts.pct === false ? (v) => v.toFixed(2) : (v) => pct(v, 0);
    for (let i = 0; i <= 5; i++) {
      const v = minV + ((maxV - minV) * i) / 5, xx = x(v);
      el("line", { x1: xx, x2: xx, y1: top - 4, y2: H - 28, stroke: GRID, "stroke-width": 1 }, svg);
      text(svg, xx, H - 12, fmt(v), { "text-anchor": "middle", "font-size": 11 });
    }
    if (opts.xLabel) text(svg, left + (W - left - right) / 2, H, opts.xLabel, { "text-anchor": "middle", "font-size": 11.5 });
    el("line", { x1: x(0), x2: x(0), y1: top - 4, y2: H - 28, stroke: AXIS, "stroke-width": 1 }, svg);
    rows.forEach((r, i) => {
      const y = top + i * (barH + gap);
      const g = el("g", { class: "bar" }, svg);
      text(g, left - 10, y + barH / 2 + 4, r.label, { "text-anchor": "end", fill: r.emphasis ? INK : INK2, "font-weight": r.emphasis ? 700 : 400, "font-size": 13 });
      const w = x(r.value) - x(0);
      if (w >= 0) el("path", { d: hbarPath(x(0), y, w, barH, 4), fill: r.color || "#b9b9b9" }, g);
      else el("rect", { x: x(r.value), y, width: -w, height: barH, fill: r.color || "#b9b9b9", rx: 3 }, g);
      if (r.sd) {
        // whiskers are clipped at the plot edge so they never run into the labels
        const rawA = x(r.value - r.sd), a = Math.max(left, rawA), b = x(r.value + r.sd), cy = y + barH / 2;
        el("line", { x1: a, x2: b, y1: cy, y2: cy, stroke: INK2, "stroke-width": 1 }, g);
        if (rawA >= left) el("line", { x1: a, x2: a, y1: cy - 4, y2: cy + 4, stroke: INK2, "stroke-width": 1 }, g);
        el("line", { x1: b, x2: b, y1: cy - 4, y2: cy + 4, stroke: INK2, "stroke-width": 1 }, g);
      }
      text(g, Math.max(x(r.value), x(r.value + (r.sd || 0))) + 8, y + barH / 2 + 4, fmt(r.value), { fill: INK, "font-size": 12.5, "font-weight": r.emphasis ? 700 : 500 });
      const hit = el("rect", { x: 0, y: y - gap / 2, width: W, height: barH + gap, fill: "transparent" }, g);
      hit.addEventListener("mousemove", (ev) => tip(`<strong>${r.label}</strong><br>${fmt(r.value)}${r.sd ? " ± " + fmt(r.sd) : ""}${r.note ? "<br>" + r.note : ""}`, ev));
      hit.addEventListener("mouseleave", () => tip(null));
    });
  }

  /** Line chart. series: [{name, color, points:[{x, y}]}] */
  function lineChart(container, series, opts = {}) {
    container.innerHTML = "";
    const W = opts.width || 560, H = opts.height || 330, left = 54, right = 22, top = 46, bottom = 46;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "line chart" }, container);
    const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
    const fx = opts.logX ? Math.log2 : (v) => v;
    const x0 = fx(xs[0]), x1 = fx(xs[xs.length - 1]);
    const x = (v) => left + ((fx(v) - x0) / (x1 - x0 || 1)) * (W - left - right);
    const yMax = niceMax(Math.max(...series.flatMap((s) => s.points.map((p) => p.y))));
    const y = (v) => top + (1 - v / yMax) * (H - top - bottom);
    for (let i = 0; i <= 4; i++) {
      const v = (yMax * i) / 4;
      el("line", { x1: left, x2: W - right, y1: y(v), y2: y(v), stroke: GRID, "stroke-width": 1 }, svg);
      text(svg, left - 8, y(v) + 4, opts.pct === false ? v.toFixed(2) : pct(v, 0), { "text-anchor": "end", "font-size": 11 });
    }
    xs.forEach((v) => text(svg, x(v), H - bottom + 18, String(v), { "text-anchor": "middle", "font-size": 11.5 }));
    if (opts.xLabel) text(svg, left + (W - left - right) / 2, H - 6, opts.xLabel, { "text-anchor": "middle", "font-size": 11.5 });
    // legend (one row above the plot)
    let lx = left;
    series.forEach((s) => {
      el("line", { x1: lx, x2: lx + 16, y1: 14, y2: 14, stroke: s.color, "stroke-width": 2.5, "stroke-linecap": "round" }, svg);
      const t = text(svg, lx + 22, 18, s.name, { fill: INK, "font-size": 12 });
      // getComputedTextLength is 0 while the page is hidden: fall back to an estimate
      const w = (t.getComputedTextLength && t.getComputedTextLength()) || s.name.length * 6.6;
      lx += 34 + w;
    });
    series.forEach((s) => {
      const d = s.points.map((p, i) => `${i ? "L" : "M"}${x(p.x)},${y(p.y)}`).join(" ");
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      s.points.forEach((p) => el("circle", { cx: x(p.x), cy: y(p.y), r: 4.5, fill: s.color, stroke: "#fff", "stroke-width": 2 }, svg));
    });
    // crosshair + tooltip
    const cross = el("line", { y1: top, y2: H - bottom, stroke: AXIS, "stroke-width": 1, visibility: "hidden" }, svg);
    const hit = el("rect", { x: left, y: top, width: W - left - right, height: H - top - bottom, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (ev) => {
      const r = svg.getBoundingClientRect();
      const mx = ((ev.clientX - r.left) / r.width) * W;
      const nearest = xs.reduce((a, b) => (Math.abs(x(b) - mx) < Math.abs(x(a) - mx) ? b : a));
      cross.setAttribute("x1", x(nearest)); cross.setAttribute("x2", x(nearest)); cross.setAttribute("visibility", "visible");
      const lines = series
        .map((s) => ({ s, p: s.points.find((p) => p.x === nearest) }))
        .filter((o) => o.p)
        .sort((a, b) => b.p.y - a.p.y)
        .map((o) => `<span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${o.s.color};margin-right:6px"></span>${o.s.name}: <strong>${opts.pct === false ? o.p.y.toFixed(2) : pct(o.p.y)}</strong>`);
      tip(`<strong>${opts.xName || "x"} = ${nearest}</strong><br>${lines.join("<br>")}`, ev);
    });
    hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tip(null); });
  }

  /** Small grouped columns for the cell drawer (dark background). data: [{label, a, b}] */
  function sparkColumns(container, data, opts = {}) {
    container.innerHTML = "";
    const W = 330, H = 74, bottom = 16, n = data.length;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, container);
    const max = Math.max(1, ...data.map((d) => Math.max(d.a, d.b)));
    const bw = Math.min(14, (W / n - 8) / 2);
    data.forEach((d, i) => {
      const cx = (i + 0.5) * (W / n);
      const hb = ((H - bottom - 4) * d.b) / max, ha = ((H - bottom - 4) * d.a) / max;
      el("rect", { x: cx - bw - 1, y: H - bottom - hb, width: bw, height: Math.max(hb, 0.5), rx: 2, fill: "rgba(255,255,255,0.35)" }, svg);
      el("rect", { x: cx + 1, y: H - bottom - ha, width: bw, height: Math.max(ha, 0.5), rx: 2, fill: opts.color || "#ffd34d" }, svg);
      const t = el("text", { x: cx, y: H - 3, fill: "#a9bcb2", "font-size": 9.5, "text-anchor": "middle" }, svg);
      t.textContent = d.label;
      const hit = el("rect", { x: cx - W / n / 2, y: 0, width: W / n, height: H, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", (ev) => tip(`${d.title || d.label}<br>All alerts: ${d.b}<br>High-confidence: ${d.a}`, ev));
      hit.addEventListener("mouseleave", () => tip(null));
    });
  }

  window.Charts = { barChart, lineChart, sparkColumns, pct };
})();
