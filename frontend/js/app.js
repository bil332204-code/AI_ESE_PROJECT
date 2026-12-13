/* ALERT-GSG dashboard: talks to the FastAPI backend (backend/app.py). */
(function () {
  "use strict";

  // ------------------------------------------------------------------ constants
  const POLICY_COLORS = {
    "ALERT-GSG": "#257de0",
    "Recent alerts (4 wk)": "#f47230",
    "Static Stackelberg": "#00b894",
    "Hotspot (all history)": "#f2a600",
  };
  const GREY = "#b9b9b9";
  const MAP_OURS = "#3ea2ff";
  const RISK = "#ff4f8b";
  const ALERT_HI = "#ffd34d";
  const STATE_COLORS = { Dormant: "#6b8f7e", Displaced: "#f2a600", Active: "#ff4f8b" };
  const BASEMAPS = {
    satellite: [
      ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", { maxZoom: 18, attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics, GIS User Community" }],
      ["https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}", { maxZoom: 18, opacity: 0.85 }],
    ],
    terrain: [["https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", { maxZoom: 17, attribution: "&copy; OpenStreetMap contributors, SRTM | &copy; OpenTopoMap (CC-BY-SA)" }]],
    dark: [["https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors &copy; CARTO" }]],
  };

  // ------------------------------------------------------------------ helpers
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const fmtInt = (v) => Math.round(v).toLocaleString("en-US");
  const pct = (v, d = 0) => (v * 100).toFixed(d) + "%";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (!r.ok) {
      let msg = r.statusText;
      try { msg = (await r.json()).detail || msg; } catch (e) { /* not json */ }
      throw new Error(msg);
    }
    return r.json();
  }
  const baseColor = (name) => POLICY_COLORS[name] || "#d9d9d9";
  const dispName = (name) => (S.meta && S.meta.display_names && S.meta.display_names[name]) || name;
  const isYear = () => S.meta && S.meta.period_unit === "year";
  const unitWord = () => (isYear() ? "year" : "week");

  // ------------------------------------------------------------------ state
  const S = {
    sid: null, meta: null, weeks: [], idx: 0, plan: "topk", baseline: "Recent alerts (4 wk)",
    heat: "risk", cache: new Map(), playing: null, view: null, drawerCell: null,
  };

  // ------------------------------------------------------------------ router
  const views = ["map", "results", "method", "about"];
  function route() {
    const v = (location.hash || "#map").slice(1);
    const view = views.includes(v) ? v : "map";
    $$(".view").forEach((s) => (s.hidden = s.dataset.view !== view));
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === view));
    if (view === "map" && map) setTimeout(() => map.invalidateSize(), 50);
    if (view === "results") renderResults();
    if (view === "method") renderMethod();
  }
  window.addEventListener("hashchange", route);

  // ------------------------------------------------------------------ map setup
  let map, baseLayers = [], renderer;
  const L_ = {};
  function initMap() {
    map = L.map("map", { zoomControl: true, preferCanvas: true, attributionControl: true }).setView([34.06, 73.4], 11);
    renderer = L.canvas({ padding: 0.5 });
    for (const k of ["context", "heat", "alerts", "future", "truth", "base", "ours", "routes", "posts", "whatif"]) L_[k] = L.layerGroup().addTo(map);
    setBasemap("satellite");
    map.on("click", onMapClick);
  }
  function setBasemap(key) {
    baseLayers.forEach((l) => map.removeLayer(l));
    baseLayers = BASEMAPS[key].map(([url, o]) => L.tileLayer(url, { ...o, subdomains: "abc" }).addTo(map));
    baseLayers.forEach((l) => l.bringToBack());
    $$("[data-base]").forEach((b) => b.classList.toggle("active", b.dataset.base === key));
  }
  function cellBounds(c) {
    const g = S.meta.grid;
    const r = Math.floor(c / g.n_cols), col = c % g.n_cols;
    const s = g.lat0 + r * g.dlat, w = g.lon0 + col * g.dlon;
    return [[s, w], [s + g.dlat, w + g.dlon]];
  }
  function insetBounds(c, f) {
    const [[s, w], [n, e]] = cellBounds(c);
    const dy = (n - s) * f, dx = (e - w) * f;
    return [[s + dy, w + dx], [n - dy, e - dx]];
  }
  function cellAt(latlng) {
    const g = S.meta.grid;
    const r = Math.floor((latlng.lat - g.lat0) / g.dlat), c = Math.floor((latlng.lng - g.lon0) / g.dlon);
    if (r < 0 || c < 0 || r >= g.n_rows || c >= g.n_cols) return -1;
    return r * g.n_cols + c;
  }

  // ------------------------------------------------------------------ scenario
  async function loadScenarioList() {
    const list = await api("/api/scenarios");
    const sel = $("#scenario-select");
    sel.innerHTML = list
      .map((s) => `<option value="${s.id}" ${s.available ? "" : "disabled"}>${esc(s.name)}${s.available ? "" : " (data not downloaded)"}</option>`)
      .join("");
    const first = list.find((s) => s.available);
    sel.value = first.id;
    sel.addEventListener("change", () => loadScenario(sel.value));
    return first.id;
  }

  async function loadScenario(sid) {
    stopPlay();
    $("#map-loading").hidden = false;
    closeDrawer();
    S.sid = sid;
    S.cache.clear();
    try {
      S.meta = await api(`/api/scenario/${sid}`);
    } catch (e) {
      $("#map-loading").textContent = "Could not load scenario: " + e.message;
      return;
    }
    const m = S.meta;
    $("#scenario-name").textContent = m.name;
    $("#scenario-desc").textContent = m.description;
    const kind = $("#scenario-kind");

    $$(".sim-only").forEach((e) => (e.hidden = !m.has_truth));
    const banner = $("#sim-banner");
    banner.hidden = m.kind === "real";
    banner.textContent = m.kind === "hansen"
      ? "Real data: Hansen/UMD annual forest loss 2001–2024. Each year is planned using only earlier years."
      : "Simulated scenario: synthetic forest placed on Galiyat. Ground truth is known.";
    kind.textContent = m.kind === "simulated" ? "Simulated" : "Real data";
    kind.classList.toggle("real", m.kind !== "simulated");
    const yr = m.period_unit === "year";
    $("#week-eyebrow").textContent = yr ? "Decision year" : "Decision week";
    $("#score-eyebrow").textContent = yr ? "This year · future forest-loss pixels covered" : "This week · future high-confidence alert pixels covered";
    $("#lbl-alerts").textContent = yr ? "Recorded forest loss (last 4 years)" : "Visible alerts (last 4 weeks)";
    $("#lbl-future").textContent = yr ? "Reveal this year's loss" : "Reveal future alerts";
    $("#spark-title").textContent = yr ? "Forest-loss pixels in this cell, last 8 years" : "Alert pixels in this cell, last 8 weeks";
    $("#routes-toggle").hidden = !m.routes_available;
    $("#week-hint").innerHTML = yr
      ? "Each year, ALERT-GSG plans using only loss recorded in earlier years. The scores show how much of <em>that</em> year's real forest loss each plan would have covered."
      : "Each week, ALERT-GSG decides using only alerts already published. The scores show the <em>future</em> alerts each plan would have covered.";
    $("#lbl-risk").textContent = yr ? "Risk (HMM, next year)" : "Risk (HMM, next week)";
    $("#cum-eyebrow").textContent = yr ? "Cumulative since the first decision year" : "Cumulative since the first decision week";
    $("#legend-hi").textContent = yr ? "Recorded forest loss (point per cell-year)" : "High-confidence alert";
    $("#legend-lo-row").hidden = yr;
    $("#whatif-card-text").textContent = yr ? "Loss in this year's busiest cells moves 2–3 km. Which planner follows it?" : "Offenders in this week's busiest cells move 2–3 km. Which planner follows them?";
    $("#whatif-note").textContent = yr
      ? "Forest loss that would have appeared in this year's busiest cells over the next 4 years is moved 2–3 km, as if those groups displaced. Both planners then re-plan each year on the changed data. The arrows on the map show the moves."
      : "Alerts that would have appeared in this week's busiest cells over the next 4 weeks are moved 2–3 km, as if those groups displaced. Both planners then re-plan each week on the changed alert stream. The arrows on the map show the moves.";
    if (!m.routes_available) { $("#lyr-routes").checked = false; $("#routes-panel").hidden = true; L_.routes.clearLayers(); }
    $("#scenario-region").textContent = `${m.grid.n_rows} × ${m.grid.n_cols} km grid · K = ${m.K} patrol cells / ${yr ? "year" : "week"}`;

    S.weeks = [];
    for (let w = m.decision_weeks[0]; w <= m.decision_weeks[1]; w++) S.weeks.push(w);
    const slider = $("#week-slider");
    slider.max = S.weeks.length - 1;
    $("#slider-min").textContent = m.dates[S.weeks[0]];
    $("#slider-max").textContent = m.dates[S.weeks[S.weeks.length - 1]];

    const bsel = $("#baseline-select");
    bsel.innerHTML = m.baselines.map((b) => `<option value="${esc(b)}" ${b === S.baseline ? "selected" : ""}>${esc(dispName(b))}</option>`).join("");

    // no animation: drawing thousands of cells right after would interrupt it
    map.fitBounds(m.bounds, { padding: [20, 20], animate: false });
    drawContext();
    S.idx = Math.min(yr ? 4 : 48, S.weeks.length - 1);
    slider.value = S.idx;
    await showWeek(S.idx);
    $("#map-loading").hidden = true;
  }

  function drawContext() {
    const m = S.meta;
    L_.context.clearLayers();
    L_.posts.clearLayers();
    L.rectangle(m.bounds, { color: "#d4af37", weight: 1.5, dashArray: "6 5", fill: false, interactive: false }).addTo(L_.context);
    if ($("#lyr-forest").checked && m.forest_cells) {
      m.forest_cells.forEach((c) => L.rectangle(cellBounds(c), { renderer, stroke: false, fillColor: "#3ddc84", fillOpacity: 0.13, interactive: false }).addTo(L_.context));
      (m.road_cells || []).forEach((c) => L.rectangle(cellBounds(c), { renderer, stroke: false, fillColor: "#e0a96d", fillOpacity: 0.45, interactive: false }).addTo(L_.context));
    }
    const icon = L.divIcon({
      className: "post-icon",
      html: '<svg width="20" height="20" viewBox="0 0 20 20"><path d="M10 1 19 18H1z" fill="#d4af37" stroke="#0a2419" stroke-width="1.5"/></svg>',
      iconSize: [20, 20], iconAnchor: [10, 12],
    });
    m.posts.forEach((p) => L.marker([p.lat, p.lon], { icon, keyboard: false }).bindTooltip(`Ranger post${m.posts_assumed ? " (assumed location)" : ""}`, { className: "cell-tip" }).addTo(L_.posts));
    togglePosts();
  }

  // ------------------------------------------------------------------ week rendering
  async function getWeek(i) {
    const w = S.weeks[i];
    const key = `${w}|${S.plan}|${S.baseline}`;
    if (!S.cache.has(key)) {
      const p = api(`/api/scenario/${S.sid}/week/${w}?plan=${S.plan}&baseline=${encodeURIComponent(S.baseline)}`);
      S.cache.set(key, p);
      p.catch(() => S.cache.delete(key));
    }
    return S.cache.get(key);
  }

  async function showWeek(i) {
    S.idx = i;
    $("#week-slider").value = i;
    const view = await getWeek(i);
    if (S.idx !== i) return; // a newer request superseded this one
    S.view = view;
    render();
    if (i + 1 < S.weeks.length) getWeek(i + 1); // prefetch
    if ($("#lyr-routes").checked) drawRoutes();
    if (S.drawerCell !== null) openCell(S.drawerCell);
  }

  function render() {
    const v = S.view, m = S.meta;
    if (isYear()) {
      $("#week-date").textContent = v.date;
      $("#week-label").textContent = `Year ${v.week + 1} of ${m.dates.length} · planned with loss up to ${m.dates[v.week - 1]}`;
    } else {
      $("#week-date").textContent = new Date(v.date + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
      $("#week-label").textContent = `Week ${v.week} of ${m.dates.length}`;
    }

    // heat layer
    L_.heat.clearLayers();
    if (S.heat !== "none") {
      const maxR = Math.max(1e-6, ...v.cells.map((c) => c[1]));
      for (const [cell, risk, unc, pact, cov] of v.cells) {
        let op, color;
        // Only meaningful risk is drawn, so quiet forest stays visible.
        if (S.heat === "risk") { if (risk / maxR < 0.06) continue; op = 0.8 * Math.sqrt(risk / maxR); color = RISK; }
        else { if (pact < 0.02) continue; op = 0.1 + 0.6 * unc; color = "#ffffff"; }
        L.rectangle(cellBounds(cell), { renderer, stroke: false, fillColor: color, fillOpacity: op, interactive: false }).addTo(L_.heat);
      }
    }
    $("#legend-heat").textContent = S.heat === "uncertainty" ? "Uncertainty of the belief (low → high)" : `Predicted risk next ${unitWord()} (low → high)`;
    $(".lg.ramp").classList.toggle("unc", S.heat === "uncertainty");

    // alerts visible to the planner
    L_.alerts.clearLayers();
    if ($("#lyr-alerts").checked) {
      for (const a of v.alerts) {
        const hi = a.conf !== "low";
        const op = Math.max(0.35, 1 - a.age * 0.18);
        L.circleMarker([a.lat, a.lon], hi
          ? { renderer, radius: 3.6, color: "#3b2f00", weight: 1, fillColor: ALERT_HI, fillOpacity: op, opacity: op, interactive: false }
          : { renderer, radius: 2.6, color: "#ffffff", weight: 1.3, fill: false, opacity: op, interactive: false }).addTo(L_.alerts);
      }
    }
    // future alerts (revealed)
    L_.future.clearLayers();
    if ($("#lyr-future").checked) {
      for (const a of v.future_alerts) L.circleMarker([a.lat, a.lon], { renderer, radius: 3, color: "#0a2419", weight: 1, fillColor: "#a3e635", fillOpacity: 0.95, interactive: false }).addTo(L_.future);
    }
    // true logging (simulation only)
    L_.truth.clearLayers();
    if ($("#lyr-truth").checked && v.truth) {
      for (const [cell, n] of v.truth) {
        const [[s, w], [nn, e]] = cellBounds(cell);
        L.circleMarker([(s + nn) / 2, (w + e) / 2], { renderer, radius: 5 + Math.min(n, 4), color: "#ff3b30", weight: 2.5, fill: false, interactive: false }).addTo(L_.truth);
      }
    }
    // patrol plans
    L_.ours.clearLayers();
    L_.base.clearLayers();
    const bcol = baseColor(S.baseline);
    if ($("#lyr-base").checked) {
      v.baseline.cells.forEach((c) => L.rectangle(insetBounds(c, 0.14), { color: bcol, weight: 2, dashArray: "5 4", fill: false, interactive: false }).addTo(L_.base));
    }
    if ($("#lyr-ours").checked) {
      const cov = new Map(v.cells.map((c) => [c[0], c[4]]));
      v.ours.cells.forEach((c) =>
        L.rectangle(cellBounds(c), { color: MAP_OURS, weight: 3, fillColor: MAP_OURS, fillOpacity: 0.12 })
          .bindTooltip(`ALERT-GSG patrol cell${isYear() ? " (this year)" : ""}${S.plan === "randomised" ? ` · coverage ${pct(cov.get(c) || 0)}` : ""}<br>Click for the explanation`, { className: "cell-tip", sticky: true })
          .on("click", (e) => { L.DomEvent.stopPropagation(e); openCell(c); })
          .addTo(L_.ours));
    }

    // scores
    $("#score-ours").textContent = fmtInt(v.ours.caught);
    $("#score-base").textContent = fmtInt(v.baseline.caught);
    $("#score-base-label").textContent = dispName(v.baseline.name);
    $("#swatch-base").style.background = bcol;
    $("#score-total").textContent = isYear()
      ? `of ${fmtInt(v.future_total)} forest-loss pixels recorded in ${v.date}`
      : `of ${fmtInt(v.future_total)} high-confidence alert pixels in week ${v.week}`;
    const tot = Math.max(1, v.cum_total);
    $("#cum-ours").style.width = pct(v.ours.cum_caught / tot, 1);
    $("#cum-base").style.width = pct(v.baseline.cum_caught / tot, 1);
    $("#cum-base").style.background = bcol;
    $("#cum-ours-text").textContent = `ALERT-GSG ${fmtInt(v.ours.cum_caught)} of ${fmtInt(v.cum_total)} (${pct(v.ours.cum_caught / tot, 1)})`;
    $("#cum-base-text").textContent = `${dispName(v.baseline.name)} ${fmtInt(v.baseline.cum_caught)} (${pct(v.baseline.cum_caught / tot, 1)})`;
    document.querySelector(".lg.box.base").style.borderColor = bcol;
    $("#legend-base").textContent = `${dispName(v.baseline.name)} patrol cell`;
  }

  function togglePosts() {
    if ($("#lyr-posts").checked) map.addLayer(L_.posts); else map.removeLayer(L_.posts);
  }

  // ------------------------------------------------------------------ play
  function stopPlay() {
    if (S.playing) clearInterval(S.playing);
    S.playing = null;
    $("#btn-play").classList.remove("playing");
    $("#btn-play").innerHTML = "&#9654;";
  }
  function togglePlay() {
    if (S.playing) return stopPlay();
    $("#btn-play").classList.add("playing");
    $("#btn-play").innerHTML = "&#10074;&#10074;";
    S.playing = setInterval(() => {
      if (S.idx >= S.weeks.length - 1) return stopPlay();
      showWeek(S.idx + 1);
    }, 1100);
  }

  // ------------------------------------------------------------------ cell drawer
  function onMapClick(e) {
    if (!S.meta) return;
    const c = cellAt(e.latlng);
    if (c >= 0) openCell(c);
  }
  async function openCell(cell) {
    S.drawerCell = cell;
    const w = S.weeks[S.idx];
    let d;
    try {
      d = await api(`/api/scenario/${S.sid}/cell/${cell}?week=${w}&plan=${S.plan}`);
    } catch (e) { return; }
    const dr = $("#cell-drawer");
    dr.hidden = false;
    $("#cell-title").textContent = `Cell ${d.row + 1}-${d.col + 1} · ${d.lat.toFixed(3)}° N, ${d.lon.toFixed(3)}° E`;
    $("#cell-head").textContent = d.selected ? `In this ${unitWord()}'s patrol plan` : d.coverage > 0 ? "In the randomised plan" : `Not patrolled this ${unitWord()}`;
    $("#cell-states").innerHTML = Object.entries(d.state_probs)
      .map(([k, p]) => `<div class="state-bar"><span>${k}</span><span class="state-track"><span class="state-fill" style="width:${(p * 100).toFixed(1)}%;background:${STATE_COLORS[k]}"></span></span><span class="v">${pct(p)}</span></div>`)
      .join("");
    const kv = [
      ["Risk rank", `${d.rank} of ${S.meta.grid.n_rows * S.meta.grid.n_cols}`],
      ["Uncertainty", d.uncertainty < 0.35 ? "Low" : d.uncertainty < 0.7 ? "Moderate" : "High"],
      ["Neighbour activity", d.neighbour_level],
      [S.plan === "randomised" ? "Coverage probability" : "Patrolled", S.plan === "randomised" ? pct(d.coverage) : d.selected ? "Yes" : "No"],
    ];
    if (d.true_logging_this_week !== undefined) kv.push(["True logging (hidden)", d.true_logging_this_week ? `${d.true_logging_this_week} event(s)` : "None"]);
    $("#cell-kv").innerHTML = kv.map(([k, v]) => `<div><div class="k">${k}</div><div class="v">${esc(v)}</div></div>`).join("");
    $("#cell-text").textContent = d.text;
    $("#cell-reasons").innerHTML = d.reasons.map((r) => `<li>${esc(r)}</li>`).join("");
    Charts.sparkColumns($("#cell-spark"), d.history.map((h) => (isYear()
      ? { label: "'" + h.date.slice(2), title: `Year ${h.date}`, a: h.high, b: h.all }
      : { label: h.date.slice(5), title: `Week of ${h.date}`, a: h.high, b: h.all })));
    $("#cell-random").textContent = d.why_random || (isYear() ? "Bars: forest-loss pixels recorded in each year." : "Yellow: high-confidence alert pixels; light: all alert pixels.");
  }
  function closeDrawer() {
    S.drawerCell = null;
    $("#cell-drawer").hidden = true;
  }

  // ------------------------------------------------------------------ routes
  async function drawRoutes() {
    L_.routes.clearLayers();
    const panel = $("#routes-panel");
    if (!$("#lyr-routes").checked) { panel.hidden = true; return; }
    const w = S.weeks[S.idx];
    let r;
    try { r = await api(`/api/scenario/${S.sid}/routes/${w}?plan=${S.plan}`); } catch (e) { return; }
    if (S.weeks[S.idx] !== w) return;
    const dayColors = ["#ffffff", "#ffd34d", "#a3e635", "#7dd3fc", "#f0abfc"];
    r.teams.forEach((t) => {
      t.days.forEach((day, di) => {
        const pts = [[t.post.lat, t.post.lon], ...day.map((c) => [c.lat, c.lon]), [t.post.lat, t.post.lon]];
        L.polyline(pts, { color: dayColors[di % dayColors.length], weight: 2.5, dashArray: "2 6", lineCap: "round", interactive: false }).addTo(L_.routes);
        day.forEach((c, k) => L.marker([c.lat, c.lon], { icon: L.divIcon({ className: "day-label", html: `${di + 1}`, iconSize: [18, 18] }), interactive: false, keyboard: false }).addTo(L_.routes));
      });
    });
    const saved = r.baseline_hours > 0 ? (1 - r.total_hours / r.baseline_hours) : 0;
    panel.hidden = false;
    $("#routes-body").innerHTML = `
      <div>${r.feasible ? "CSP: all patrol cells assigned to a team" : "CSP: no feasible assignment"} (${r.csp_nodes} search nodes)${r.dropped.length ? `, ${r.dropped.length} unreachable` : ""}.</div>
      <div>GA route: <strong>${r.total_hours.toFixed(1)} h</strong> walking/driving vs ${r.baseline_hours.toFixed(1)} h nearest-neighbour${saved > 0.001 ? ` (−${pct(saved)})` : ""}.</div>
      <table><tr><th>Team (post)</th><th>Days</th><th>Hours</th></tr>
      ${r.teams.map((t, i) => `<tr><td>Team ${i + 1}</td><td>${t.days.length}</td><td>${t.hours.toFixed(1)}</td></tr>`).join("")}</table>
      <div class="muted" style="margin-top:6px">Limits: ${r.constraints.shift_hours} h shift, ${r.constraints.days} days/week, walk ${r.constraints.walk_kmh} km/h, drive ${r.constraints.drive_kmh} km/h. Numbers on the map = day of the week.</div>`;
  }

  // ------------------------------------------------------------------ what-if
  async function runWhatIf() {
    const btn = $("#btn-whatif");
    btn.disabled = true;
    btn.textContent = "Simulating…";
    try {
      const w = S.weeks[S.idx];
      const r = await api(`/api/scenario/${S.sid}/whatif`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ week: w }) });
      L_.whatif.clearLayers();
      if (!r.moves.length) {
        $("#whatif-summary").textContent = r.message || "No active cells to displace this week.";
        $("#whatif-table").innerHTML = "";
      } else {
        r.moves.forEach((mv) => {
          L.polyline([mv.from_ll, mv.to_ll], { color: "#ffffff", weight: 3, opacity: 0.95 }).addTo(L_.whatif);
          L.circleMarker(mv.to_ll, { radius: 7, color: "#ffffff", weight: 2.5, fillColor: RISK, fillOpacity: 1 }).bindTooltip("Displaced offenders", { className: "cell-tip" }).addTo(L_.whatif);
          L.circleMarker(mv.from_ll, { radius: 5, color: "#ffffff", weight: 2, fill: false }).addTo(L_.whatif);
        });
        const t = r.totals;
        const share = (x) => (t.displaced ? pct(x / t.displaced) : "–");
        const u = r.unit || "week";
        $("#whatif-summary").innerHTML = `Offenders from <strong>${r.moves.length}</strong> active cells moved 2–3 km. Over the next ${r.weeks.length} ${u}s they produced <strong>${fmtInt(t.displaced)}</strong> ${u === "year" ? "forest-loss" : "high-confidence alert"} pixels in their new cells. ALERT-GSG's plans covered <strong>${fmtInt(t.ours)} (${share(t.ours)})</strong>; the recent-alerts baseline covered <strong>${fmtInt(t.baseline)} (${share(t.baseline)})</strong>.`;
        $("#whatif-table").innerHTML = `<table class="data"><tr><th>${u === "year" ? "Year" : "Week"}</th><th>Displaced ${u === "year" ? "loss" : "alert"} pixels</th><th>ALERT-GSG covered</th><th>Recent alerts covered</th></tr>${r.weeks
          .map((x) => `<tr><td>${x.date}</td><td>${fmtInt(x.displaced_alerts)}</td><td>${fmtInt(x.ours_caught)}</td><td>${fmtInt(x.baseline_caught)}</td></tr>`)
          .join("")}</table>`;
      }
      $("#whatif-modal").hidden = false;
    } catch (e) {
      alert("What-if failed: " + e.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "What if offenders move?";
    }
  }

  // ------------------------------------------------------------------ results page
  let RESULTS = null, resScn = "realistic";
  const SCN_TEXT = {
    realistic: "Realistic world: half of the logging groups do hit-and-run logging (move every 1–3 weeks), 25 cells produce recurring false alarms, alerts are published 5–25 days late.",
    easy: "Easy world: settled logging groups (about 11 weeks per site), few false alarms, 2–14 day publication delay.",
  };
  async function renderResults() {
    if (!RESULTS) {
      try { RESULTS = await api("/api/results"); } catch (e) { $("#res-tiles").innerHTML = `<p>Results not available: ${esc(e.message)}. Run <code>python scripts/run_evaluation.py</code>.</p>`; return; }
    }
    const sim = RESULTS[`simulation_${resScn}`];
    $("#res-scenario-text").textContent = SCN_TEXT[resScn];
    if (!sim) { $("#res-tiles").innerHTML = "<p>No simulation results yet. Run <code>python scripts/run_evaluation.py</code>.</p>"; return; }
    const rp = Object.fromEntries(sim.replay.map((r) => [r.policy, r]));
    const cl = sim.closed_loop ? Object.fromEntries(sim.closed_loop.map((r) => [r.policy, r])) : {};
    const baselines = ["Recent alerts (4 wk)", "Hotspot (all history)", "Static Stackelberg", "Random"];
    const bestB = baselines.reduce((a, b) => (rp[b].coverage_mean > rp[a].coverage_mean ? b : a));
    const ours = rp["ALERT-GSG"];
    const bestClB = baselines.filter((b) => cl[b]).reduce((a, b) => (cl[b].loss_reduction_vs_no_patrol > cl[a].loss_reduction_vs_no_patrol ? b : a), "Recent alerts (4 wk)");
    const tiles = [
      ["Future alerts covered", pct(ours.coverage_mean, 1), `vs ${pct(rp[bestB].coverage_mean, 1)} for the best baseline (${bestB}): ${((ours.coverage_mean - rp[bestB].coverage_mean) * 100).toFixed(1)} points better`],
      ["Test worlds won", `${sim.wins_vs[bestB]}/${sim.seeds.length}`, `ALERT-GSG covers more future alerts than ${bestB} in this many unseen worlds`],
      ["Brier skill (calibration)", ours.brier_skill.toFixed(3), `vs ${rp[bestB].brier_skill.toFixed(3)} for ${bestB}; higher = better-calibrated risk`],
      cl["ALERT-GSG"] ? ["Logging prevented (offenders adapt)", pct(cl["ALERT-GSG"].loss_reduction_vs_no_patrol), `vs ${pct(cl[bestClB].loss_reduction_vs_no_patrol)} for ${bestClB}: within noise (±${pct(cl["ALERT-GSG"].loss_reduction_vs_no_patrol_sd)} between worlds)`] : null,
    ].filter(Boolean);
    $("#res-tiles").innerHTML = tiles.map(([l, v, d]) => `<div class="tile"><div class="t-label">${l}</div><div class="t-value">${v}</div><div class="t-delta">${esc(d)}</div></div>`).join("");

    const barRows = (rows, key, sdKey) => rows.map((r) => ({ label: r.policy, value: r[key], sd: r[sdKey] || 0, color: POLICY_COLORS[r.policy] || GREY, emphasis: r.policy === "ALERT-GSG" }));
    Charts.barChart($("#chart-replay"), barRows(sim.replay, "coverage_mean", "coverage_mean_sd"), { xLabel: "Share of next week's high-confidence alert pixels inside the K = 6 patrolled cells", title: "Replay coverage" });
    $("#table-replay").innerHTML = table(sim.replay, [["policy", "Policy"], ["coverage_mean", "Coverage@K", pct1], ["precision_mean", "Precision@K", pct1], ["true_loss_coverage", "True-loss coverage", pct1], ["shift_week_coverage", "Shift-week coverage", pct1], ["response_delay_days", "Response delay (days)", (v) => v.toFixed(1)], ["brier_skill", "Brier skill", (v) => v.toFixed(3)]], "coverage_mean");
    if (sim.closed_loop) {
      const rows = sim.closed_loop.filter((r) => r.policy !== "No patrol");
      Charts.barChart($("#chart-closed"), barRows(rows, "loss_reduction_vs_no_patrol", "loss_reduction_vs_no_patrol_sd"), { xLabel: "Reduction in true logging events compared with no patrols", title: "Closed loop" });
      $("#table-closed").innerHTML = table(sim.closed_loop, [["policy", "Policy"], ["loss_reduction_vs_no_patrol", "Logging prevented", pct1], ["true_loss_events", "True loss events", (v) => v.toFixed(0)], ["groups_caught", "Groups caught", (v) => v.toFixed(1)], ["displacements", "Displacements", (v) => v.toFixed(0)]], "loss_reduction_vs_no_patrol");
    }
    const series = Object.entries(sim.budget).map(([name, pts]) => ({ name, color: POLICY_COLORS[name] || GREY, points: Object.entries(pts).map(([k, v]) => ({ x: +k, y: v })).sort((a, b) => a.x - b.x) }));
    Charts.lineChart($("#chart-budget"), series, { logX: true, xLabel: "Patrol budget K (1 km cells per week)", xName: "K", title: "Budget sweep" });
    Charts.barChart($("#chart-ablation"), sim.ablations.map((a) => ({ label: a.variant, value: a.coverage, sd: a.coverage_sd || 0, color: a.variant === "ALERT-GSG" ? POLICY_COLORS["ALERT-GSG"] : GREY, emphasis: a.variant === "ALERT-GSG", note: `Brier skill ${a.brier_skill.toFixed(3)}` })), { left: 190, width: 560, xLabel: "Coverage@K", title: "Ablations" });

    const studies = [[`randomisation_${resScn}`, "Second validation worlds (11–20)"], [`randomisation_${resScn}_final`, "Final test worlds (21–30)"]].filter(([k]) => RESULTS[k]);
    $("#randomisation").innerHTML = studies.length
      ? `<p class="muted">Paired closed-loop runs (each world × 3 random replicates). Randomised Stackelberg coverage (λ = 2) minus risk-ranked top-K (λ = 0).</p>
        <table class="data"><tr><th>Worlds</th><th>Runs</th><th>Risk-ranked (λ=0)</th><th>Randomised (λ=2)</th><th>Difference (95% CI)</th><th>Randomised better in</th></tr>
        ${studies.map(([k, label]) => { const r = RESULTS[k], d = r.lambda2_minus_lambda0; return `<tr><td>${label}</td><td>${r.runs_per_lambda}</td><td>${pct(r.lambda0_mean, 1)}</td><td>${pct(r.lambda2_mean, 1)}</td><td>${(d.mean_diff * 100).toFixed(1)} pts (${(d.ci95[0] * 100).toFixed(1)} to ${(d.ci95[1] * 100).toFixed(1)})</td><td>${pct(r.lambda2_better_share)} of runs</td></tr>`; }).join("")}</table>
        <div class="callout"><strong>Finding:</strong> game theory says randomising patrols protects against offenders who know and exploit the <em>patrol strategy</em>. Our simulated offenders react to the patrols they actually observe. Against them, and especially against hit-and-run groups, skipping this week's hottest cells costs more than unpredictability gains. ALERT-GSG therefore defaults to risk-ranked patrols and keeps randomisation as an option.</div>`
      : "<p class='muted'>Run <code>python scripts/randomisation_study.py</code> to fill this section.</p>";

    const real = Object.keys(RESULTS).filter((k) => k.startsWith("real_")).sort((a, b) => (a.includes("hazara") ? -1 : 1) - (b.includes("hazara") ? -1 : 1));
    const box = $("#real-results");
    box.innerHTML = "";
    if (!real.length) {
      box.innerHTML = `<div class="callout">No real-data results yet. Run <code>python scripts/prepare_hansen.py --download</code> and <code>python scripts/run_evaluation.py --no-sim --hansen hazara diamer</code>.</div>`;
    }
    real.forEach((k) => {
      const r = RESULTS[k];
      const sec = document.createElement("div");
      sec.className = "real-block";
      box.appendChild(sec);
      if (r.kind !== "hansen") {
        sec.innerHTML = `<h3>${esc(r.region_name)}</h3>${table(r.replay, [["policy", "Policy"], ["coverage_mean", "Coverage@K", pct1], ["precision_mean", "Precision@K", pct1], ["brier_skill", "Brier skill", (v) => v.toFixed(3)]], "coverage_mean")}`;
        return;
      }
      const names = r.display_names || {};
      const nm = (p) => names[p] || p;
      const d = r.data_summary;
      const ours = r.replay.find((x) => x.policy === "ALERT-GSG");
      const best = r.replay.filter((x) => !x.policy.startsWith("ALERT-GSG")).reduce((a, b) => (b.coverage_mean > a.coverage_mean ? b : a));
      const win = ours.coverage_mean >= best.coverage_mean;
      const bs = r.bootstrap[best.policy];
      const clear = win && bs.ci95[0] > 0;
      const verdict = clear ? "Success" : win ? "Best, but within noise" : "Failure case";
      const beaten = Object.entries(r.bootstrap).filter(([p, v]) => !p.startsWith("ALERT-GSG") && v.ci95[0] > 0).map(([p]) => nm(p));
      sec.innerHTML = `
        <h3>${esc(r.region_name)}</h3>
        <p class="muted">${esc(d.dataset)}. ${d.forest_cells.toLocaleString()} forested 1 km cells, ${d.loss_pixels.toLocaleString()} lost 30 m pixels (≈ ${Math.round(d.loss_hectares).toLocaleString()} ha) in ${d.years[0]}–${d.years[1]}.
        Trained on ${d.train_years[0]}–${d.train_years[1]}; every year from ${d.decision_years[0]} is planned with only earlier years. K = ${r.K} cells per year.</p>
        <div class="chart"></div>
        <div class="callout ${win ? "" : "warn"}"><strong>${verdict}:</strong> ${win
          ? `ALERT-GSG covers ${pct(ours.coverage_mean, 1)} of next year's forest loss vs ${pct(best.coverage_mean, 1)} for the best baseline (${esc(nm(best.policy))}); difference ${(bs.mean_diff * 100).toFixed(1)} pts (95% CI ${(bs.ci95[0] * 100).toFixed(1)} to ${(bs.ci95[1] * 100).toFixed(1)})${clear ? "" : ", so the margin over this baseline is not statistically clear"}. ${beaten.length ? `It clearly beats (95% CI above zero): ${beaten.map(esc).join(", ")}. ` : ""}Its risk is far better calibrated (Brier skill ${ours.brier_skill.toFixed(3)} vs ${best.brier_skill.toFixed(3)}).`
          : `here the simple ${esc(nm(best.policy))} baseline wins (${pct(best.coverage_mean, 1)} vs ${pct(ours.coverage_mean, 1)} for ALERT-GSG; difference ${(bs.mean_diff * 100).toFixed(1)} pts, 95% CI ${(bs.ci95[0] * 100).toFixed(1)} to ${(bs.ci95[1] * 100).toFixed(1)}). Recorded loss is very sparse and keeps recurring in the same few cells, which a long-memory hotspot rule captures better than an HMM with a 3-year memory.`}</div>`;
      Charts.barChart(sec.querySelector(".chart"), r.replay.map((x) => ({ label: nm(x.policy), value: x.coverage_mean, sd: x.coverage_std || 0, color: POLICY_COLORS[x.policy] || GREY, emphasis: x.policy === "ALERT-GSG", note: `Brier skill ${x.brier_skill.toFixed(3)}` })), { xLabel: "Share of next year's forest-loss pixels inside the K patrolled cells (mean ± SD over years)", title: r.region_name });
    });
    box.insertAdjacentHTML("beforeend", `<p class="small muted">Real weekly DIST-ALERT alerts can be added with <code>scripts/download_gfw.py</code> once a Global Forest Watch API key is active; the same pipeline then also tests the confidence and delay components on real alerts.</p>`);

    $("#figure-grid").innerHTML = (RESULTS.figures || []).map((f) => `<a href="/figures/${f}" target="_blank" rel="noopener"><img src="/figures/${f}" alt="${esc(f)}" loading="lazy"><span>${esc(f)}</span></a>`).join("");
  }
  const pct1 = (v) => (v === null || v === undefined || Number.isNaN(v) ? "–" : pct(v, 1));
  function table(rows, cols, sortKey) {
    const sorted = [...rows].sort((a, b) => (b[sortKey] ?? -1) - (a[sortKey] ?? -1));
    return `<table class="data"><tr>${cols.map((c) => `<th>${c[1]}</th>`).join("")}</tr>${sorted
      .map((r) => `<tr class="${r.policy === "ALERT-GSG" ? "ours" : ""}">${cols.map(([k, , f]) => `<td>${f ? f(r[k]) : esc(r[k])}</td>`).join("")}</tr>`)
      .join("")}</table>`;
  }

  // ------------------------------------------------------------------ method page
  let METHOD = null, HMM_META = null;
  const PIPELINE = [
    ["Satellite alerts", "Data", "Global Forest Watch DIST-ALERT / integrated alerts: date, location and confidence of each disturbed 10–30 m pixel.", "gfw_loader.py · download_gfw.py"],
    ["Grid & weekly bins", "Preprocessing", "1 km cells, weekly bins. Only alerts already published at decision time are used, so no look-ahead.", "preprocess.py"],
    ["Fuzzy reliability", "Fuzzy logic", "Sugeno rules weigh each alert by confidence, nearby supporting alerts and tree cover. Isolated noise counts little.", "fuzzy.py"],
    ["Alert HMM", "HMMs · Bayesian inference", "Hidden Dormant / Displaced / Active state per cell; Baum-Welch training and forward filtering written by us. Neighbour input models displacement; a publication-mixture handles delay.", "hmm.py"],
    ["Stackelberg LP", "Game theory · LP", "Coverage LP over predicted risk (HiGHS). λ = 0 gives risk-ranked patrols; λ > 0 randomises against strategic offenders.", "stackelberg.py"],
    ["CSP feasibility", "Constraint satisfaction", "Backtracking with MRV and forward checking assigns cells to ranger teams within shift length, days and terrain.", "routing.py"],
    ["Genetic algorithm", "Evolutionary search", "Order crossover and inversion mutation optimise each team's weekly route and day split.", "routing.py"],
    ["Weekly plan + explanation", "Explainability", "Patrol cells, routes, risk map with uncertainty, and a plain-language reason for every cell.", "service.py · this dashboard"],
  ];
  const SYLLABUS = [
    ["Hidden Markov models", "Offender activity is hidden; alerts are noisy observations. Forward filtering gives a belief, Baum-Welch learns parameters without labels."],
    ["Probability & Bayesian reasoning", "Belief updates, a publication-delay mixture model and calibrated risk (Brier score)."],
    ["Game theory", "Stackelberg security game, zero-sum minimax and general-sum SSE via multiple LPs."],
    ["Linear programming", "Coverage allocation under a patrol budget, solved with HiGHS."],
    ["Constraint satisfaction", "Team assignment with reachability, shift and day constraints; MRV + forward checking."],
    ["Genetic algorithms", "Route ordering with OX crossover, swap / inversion mutation, tournament selection, elitism."],
    ["Fuzzy logic", "Alert reliability from linguistic rules over confidence, support and forest cover."],
    ["Search & evaluation", "Rolling-origin backtest, ablations, validation vs test worlds, bootstrap confidence intervals."],
    ["AI ethics", "Explanations for every cell, honest uncertainty, no deterrence claims, risk of harm to communities."],
  ];
  async function renderMethod() {
    $("#pipeline").innerHTML = PIPELINE.map(([t, topic, p, f]) => `<div class="step"><h3>${t}</h3><span class="topic">${topic}</span><p>${p}</p><span class="file">${f}</span></div>`).join("");
    $("#syllabus").innerHTML = SYLLABUS.map(([t, p]) => `<div class="syl"><strong>${t}</strong><p>${p}</p></div>`).join("");
    if (!METHOD) { try { METHOD = await api("/api/method"); } catch (e) { return; } }
    const rules = METHOD.fuzzy_rules;
    const sup = ["isolated", "some support", "clustered"], conf = ["low", "high", "highest"];
    $("#fuzzy-table").innerHTML = `<table class="data"><tr><th>Confidence ↓ / Support →</th>${sup.map((s) => `<th>${s}</th>`).join("")}</tr>${conf
      .map((c) => `<tr><td><strong>${c}</strong></td>${sup.map((s) => { const v = rules.find((r) => r.confidence === c && r.support === s).reliability; return `<td style="background:rgba(29,98,71,${(v * 0.35).toFixed(2)})">${v.toFixed(2)}</td>`; }).join("")}</tr>`)
      .join("")}</table><p class="small muted">Example: a low-confidence, isolated alert gets weight 0.10; a highest-confidence alert inside a cluster gets 1.00.</p>`;
    if (!HMM_META) {
      try { HMM_META = S.sid === "sim-realistic" && S.meta ? S.meta.model : (await api("/api/scenario/sim-realistic")).model; } catch (e) { return; }
    }
    const T = HMM_META.transitions;
    const NB = [["no", "none"], ["some", "some"], ["high", "high"]];
    const HI = [["no recent history", "no"], ["recent history of alerts", "yes"]];
    const hasHist = Object.keys(T).some((k) => k.includes("history"));
    const sel = { nb: 0, hi: 0 };
    const box = $("#hmm-input");
    box.classList.remove("segmented", "small");
    box.innerHTML = `<div class="hmm-controls"><span class="muted small">Neighbour alerts last week</span><div class="segmented small" data-k="nb">${NB.map((n, i) => `<button class="seg ${i === 0 ? "active" : ""}" data-i="${i}">${n[1]}</button>`).join("")}</div>
      ${hasHist ? `<span class="muted small">Cell had alerts in last 6 months</span><div class="segmented small" data-k="hi">${HI.map((h, i) => `<button class="seg ${i === 0 ? "active" : ""}" data-i="${i}">${h[1]}</button>`).join("")}</div>` : ""}</div>`;
    const key = () => (hasHist ? `${NB[sel.nb][0]} neighbour alerts, ${HI[sel.hi][0]}` : `${NB[sel.nb][0]} neighbour alerts`);
    box.querySelectorAll(".segmented").forEach((grp) => grp.querySelectorAll(".seg").forEach((b) => b.addEventListener("click", () => {
      sel[grp.dataset.k] = +b.dataset.i;
      grp.querySelectorAll(".seg").forEach((x) => x.classList.toggle("active", x === b));
      drawHmm(T[key()] || Object.values(T)[0]);
    })));
    drawHmm(T[key()] || Object.values(T)[0]);
  }
  function drawHmm(A) {
    const names = HMM_META.states;
    const pos = [[110, 210], [300, 70], [490, 210]];
    const col = [STATE_COLORS.Dormant, STATE_COLORS.Displaced, STATE_COLORS.Active];
    let s = `<svg viewBox="0 0 600 300" role="img" aria-label="HMM transition diagram"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#5b6b63"/></marker></defs>`;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      if (i === j) continue;
      const [x1, y1] = pos[i], [x2, y2] = pos[j];
      const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy), nx = -dy / len, ny = dx / len, off = 12;
      const sx = x1 + (dx / len) * 46 + nx * off, sy = y1 + (dy / len) * 46 + ny * off, ex = x2 - (dx / len) * 46 + nx * off, ey = y2 - (dy / len) * 46 + ny * off;
      const p = A[i][j], w = 0.8 + Math.min(4, p * 20);
      const highlight = i === 0 && p > 0.004;
      s += `<line x1="${sx}" y1="${sy}" x2="${ex}" y2="${ey}" stroke="${highlight ? "#d4af37" : "#5b6b63"}" stroke-width="${w}" marker-end="url(#ah)" opacity="${p < 0.001 ? 0.25 : 0.9}"/>`;
      const lab = p < 0.001 ? "<0.1%" : p < 0.1 ? (p * 100).toFixed(1) + "%" : (p * 100).toFixed(0) + "%";
      s += `<text x="${(sx + ex) / 2 + nx * 14}" y="${(sy + ey) / 2 + ny * 14 + 4}" font-size="12" text-anchor="middle" fill="${highlight ? "#8a6a12" : "#4b5d54"}" font-weight="${highlight ? 700 : 400}">${lab.replace("<", "&lt;")}</text>`;
    }
    pos.forEach(([x, y], i) => {
      s += `<circle cx="${x}" cy="${y}" r="44" fill="${col[i]}" opacity="0.16" stroke="${col[i]}" stroke-width="2.5"/>`;
      s += `<text x="${x}" y="${y - 2}" text-anchor="middle" font-size="15" font-weight="700" fill="#14261d">${names[i]}</text>`;
      s += `<text x="${x}" y="${y + 17}" text-anchor="middle" font-size="12" fill="#4b5d54">stay ${(A[i][i] * 100).toFixed(0)}%</text>`;
    });
    s += `</svg>`;
    $("#hmm-diagram").innerHTML = s + `<p class="small muted">Gold arrows: how often a quiet (Dormant) cell becomes active next week under this input. Compare "no neighbour alerts" with "high neighbour alerts": activity spreads from busy neighbours (displacement).</p>`;
  }

  // ------------------------------------------------------------------ wiring
  function wire() {
    $("#week-slider").addEventListener("input", (e) => { stopPlay(); showWeek(+e.target.value); });
    $("#btn-prev").addEventListener("click", () => { stopPlay(); if (S.idx > 0) showWeek(S.idx - 1); });
    $("#btn-next").addEventListener("click", () => { stopPlay(); if (S.idx < S.weeks.length - 1) showWeek(S.idx + 1); });
    $("#btn-play").addEventListener("click", togglePlay);
    $$("[data-plan]").forEach((b) => b.addEventListener("click", () => {
      S.plan = b.dataset.plan;
      $$("[data-plan]").forEach((x) => { x.classList.toggle("active", x === b); x.setAttribute("aria-checked", x === b); });
      showWeek(S.idx);
    }));
    $("#baseline-select").addEventListener("change", (e) => { S.baseline = e.target.value; showWeek(S.idx); });
    $$("input[name=heat]").forEach((r) => r.addEventListener("change", () => { S.heat = r.value; render(); }));
    ["#lyr-alerts", "#lyr-ours", "#lyr-base", "#lyr-future", "#lyr-truth"].forEach((id) => $(id).addEventListener("change", render));
    $("#lyr-routes").addEventListener("change", drawRoutes);
    $("#lyr-forest").addEventListener("change", drawContext);
    $("#lyr-posts").addEventListener("change", togglePosts);
    $$("[data-base]").forEach((b) => b.addEventListener("click", () => setBasemap(b.dataset.base)));
    $("#drawer-close").addEventListener("click", closeDrawer);
    $("#btn-whatif").addEventListener("click", runWhatIf);
    $("#whatif-close").addEventListener("click", () => ($("#whatif-modal").hidden = true));
    $("#whatif-modal").addEventListener("click", (e) => { if (e.target.id === "whatif-modal") e.currentTarget.hidden = true; });
    $$("#res-scenario .seg").forEach((b) => b.addEventListener("click", () => {
      resScn = b.dataset.scn;
      $$("#res-scenario .seg").forEach((x) => x.classList.toggle("active", x === b));
      renderResults();
    }));
    document.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key === "ArrowRight") $("#btn-next").click();
      if (e.key === "ArrowLeft") $("#btn-prev").click();
      if (e.key === " " && location.hash.startsWith("#map")) { e.preventDefault(); togglePlay(); }
      if (e.key === "Escape") { closeDrawer(); $("#whatif-modal").hidden = true; }
    });
  }

  async function main() {
    initMap();
    wire();
    route();
    const sid = await loadScenarioList();
    await loadScenario(sid);
  }
  main().catch((e) => { $("#map-loading").textContent = "Error: " + e.message; console.error(e); });
})();
