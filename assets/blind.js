// ===========================================================
//                  Report Data and Formatting
// ===========================================================
(function report() {
  "use strict";
  const $ = id => document.getElementById(id);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const {arms, decisions, posts} = window.blindRun;
  const {v5, fields, records} = window.blindData;
  const cifs = window.blindCifs;
  const names = ["几何随机", "热力学排序", "全代理局部编辑", "宏观规划", "固定双路由基线", "连续会话选择策略"];
  const colors = ["#8a8379", "#b38a2f", "#8765a3", "#398277", "#466e9a", "#cc542d"];
  const diagnostics = {
    odd_filling: "奇电子",
    even_common_balance: "偶电子 · 常用价态配平",
    even_broad_balance_only: "偶电子 · 仅扩展价态配平",
    even_unbalanced: "偶电子 · 仍未配平",
  };
  // 按导出序号关联末态测量，保留冻结数据的字段与顺序。
  const rows = window.blindRun.rows.map((source, i) => {
    if (source.id !== records[i][0] || !cifs[source.id]) throw new Error("Candidate order mismatch");
    const row = {...source};
    fields.forEach((key, j) => { row[key] = records[i][j]; });
    // 分解能以 meV/atom 记录，深稳阈值包含等号，且须先满足严格拓扑判据。
    row.deep = row.T && row.mp <= -25;
    row.denseShift = row.Jshift && row.dense;
    row.noPair = row.denseShift && !row.corePair;
    return row;
  });
  const fmt = n => n.toLocaleString("en-US");
  const signed = n => (n > 0 ? "+" : "") + n;
  const sum = (list, key) => list.reduce((n, r) => n + r[key], 0);
  const label = s => ({TI_or_TCI: "TI/TCI", trivial: "Trivial", TSM: "TSM"})[s];
  const chemistry = formula => formula.replace(/\d+/g, n => `<sub>${n}</sub>`);
  const mode = r => r.mode === "local" ? "局部对称替位" : "最短轴 2× 扩胞";
  const level = r => r.I ? "I · 高置信" : r.deep ? "T<sub>deep</sub> · 深稳"
    : r.T ? "T · 严格" : r.S ? "S · 普通" : "未命中";
  const pct = (a, b) => (100 * a / b).toFixed(2) + "%";
  const count = fn => rows.filter(fn).length;
  const table = (head, data, id = "") => `<table><thead><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr></thead>
    <tbody${id ? ` id="${id}"` : ""}>${data.map(row =>
      `<tr>${row.map(x => `<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table>`;


// ===========================================================
//                Display and Inline Mathematics
// ===========================================================
  function typeset(root) {
    // 只替换正文的文本节点，避免解析图形属性、代码或 KaTeX 自身的标注。
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (node.data.includes("$") && !node.parentElement.closest("svg, code, .katex")) nodes.push(node);
    }
    for (const node of nodes) {
      const fragment = document.createDocumentFragment();
      let start = 0;
      for (const match of node.data.matchAll(/\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g)) {
        fragment.append(node.data.slice(start, match.index));
        const span = document.createElement("span");
        const displayMode = match[1] !== undefined;
        window.katex.render((match[1] ?? match[2]).trim(), span, {
          displayMode, throwOnError: true, trust: false, output: "htmlAndMathml",
        });
        start = match.index + match[0].length;
        if (!displayMode) {
          // 将紧跟公式的闭标点与公式放在同一个行内片段，避免独自落到下一行。
          span.className = "math-run";
          const tail = node.data.slice(start).match(/^[。，；：、）】》]+/);
          if (tail) {
            span.append(tail[0]);
            start += tail[0].length;
          }
        }
        fragment.append(span);
      }
      fragment.append(node.data.slice(start));
      node.replaceWith(fragment);
    }
  }
  typeset(document.querySelector("main"));


// ===========================================================
//                  Navigation and Deep Links
// ===========================================================
  const nav = all("#navigation button");
  const sections = all("main > section");
  function menu(open) {
    $("toggle").setAttribute("aria-expanded", String(open));
    $("navigation").classList.toggle("expanded", open);
  }
  function anchorTarget(hash) {
    return hash === "#viewer" ? $("candidates") : $(hash.slice(1));
  }
  function navigate() {
    if (location.hash === "#summary" || location.hash === "#nextstage") {
      history.replaceState(history.state, "", "#overview");
    }
    const target = anchorTarget(location.hash);
    const section = target?.closest("main > section") || $("overview");
    sections.forEach(s => { s.hidden = s !== section; });
    nav.forEach(b => {
      const active = b.dataset.view === section.id;
      b.classList.toggle("active", active);
      if (active) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
    menu(false);
    drawVisible();
    if (target && section.contains(target) && target !== section) target.scrollIntoView();
    else window.scrollTo(0, 0);
  }
  nav.forEach(b => b.onclick = () => {
    if (location.hash === "#" + b.dataset.view) navigate();
    else location.hash = b.dataset.view;
  });
  $("toggle").onclick = () => menu($("toggle").getAttribute("aria-expanded") !== "true");
  document.addEventListener("keydown", e => { if (e.key === "Escape") menu(false); });
  document.addEventListener("click", e => { if (!e.target.closest(".masthead")) menu(false); });
  window.addEventListener("hashchange", navigate);
  for (const link of all(".links a")) {
    link.onclick = event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (location.hash !== link.hash) history.pushState(null, "", link.hash);
      const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
      anchorTarget(link.hash).scrollIntoView({behavior: reduce ? "instant" : "smooth"});
    };
  }


// ===========================================================
//                Headline Counts and V5 Results
// ===========================================================
  const best = arms.at(-1);
  const E = rows.length, T = count(r => r.T), deep = count(r => r.deep), I = count(r => r.I);
  const ratio = (n, total = E) => (100 * n / total).toFixed(1) + "%";
  const formulas = subset => new Set(subset.map(r => r.formula)).size;
  // 分类以全部有效导出为分母，另按同一保存胞标签统计严格命中。
  const parts = [
    ["TI_or_TCI", "TI/TCI", "#5b9a8b"],
    ["TSM", "TSM", "#d97757"],
    ["trivial", "Trivial（平庸）", "#7a7870"],
  ].map(([key, name, color]) => ({
    name, color, n: count(r => r.label === key), hits: count(r => r.label === key && r.T),
  }));
  document.querySelector(".composition").innerHTML = parts.map(({n, color}) =>
    `<span style="flex:${n};--segment:${color}"></span>`).join("");
  $("compositionKey").innerHTML = parts.map(({name, color, n, hits}) =>
    `<div style="--segment:${color}"><dt>${name}</dt><dd><b>${n}</b>（${ratio(n)}）</dd>
      <dd><small>严格命中 ${hits}</small></dd></div>`).join("");

  // 对保存胞对应的原胞检查绝缘填充。倍数与空间群 220 特例同 physics/filling.py。
  const multiples = new Map();
  for (const [multiple, groups] of [
    [4, [4, 7, 9, 11, 13, 14, 15, 17, 18, 20, 24, 26, 27, 28, 30, 31, 32, 34,
      36, 37, 39, 40, 41, 43, 45, 46, 48, 49, 50, 51, 53, 55, 58, 59, 63,
      64, 66, 67, 68, 70, 72, 74, 77, 80, 84, 85, 86, 88, 90, 93, 94, 98,
      100, 101, 102, 103, 104, 105, 108, 109, 112, 113, 114, 116, 117, 118,
      120, 122, 124, 125, 126, 127, 128, 129, 131, 132, 134, 136, 137, 140,
      141, 158, 159, 161, 163, 165, 167, 173, 176, 182, 184, 185, 186, 188,
      190, 192, 193, 194, 199, 201, 203, 208, 210, 214, 218, 219, 220, 222,
      223, 224, 226, 227]],
    [8, [19, 29, 33, 52, 54, 56, 57, 60, 61, 62, 73, 76, 78, 91, 92, 95, 96,
      106, 110, 130, 133, 135, 138, 142, 198, 205, 206, 212, 213, 228, 230]],
    [6, [144, 145, 151, 152, 153, 154, 171, 172, 180, 181]],
    [12, [169, 170, 178, 179]],
  ]) {
    for (const group of groups) multiples.set(group, multiple);
  }
  const fill = count(r => r.T && r.label === "TI_or_TCI" && r.primitive_Z > 0
    && r.primitive_Z % (multiples.get(r.sg) ?? 2) === 0 && !(r.sg === 220 && r.primitive_Z === 4));
  const cached = sum(posts, "cached"), input = sum(posts, "input");
  const under100 = count(r => r.mp < 100);
  const stats = {
    exportRate: pct(E, best.F), rateS: ratio(best.S), compositionValid: Math.round(E * v5.composition_validity),
    novel: Math.round(E * v5.overall_novelty), below: count(r => r.mp <= -25), negative: count(r => r.mp < 0),
    under30: count(r => r.mp < 30), under100, rate100: ratio(under100),
    E, F: best.F, S: count(r => r.S), formulas: formulas(rows),
    T, rateT: ratio(T), TI: parts[0].hits, TSM: parts[1].hits, strictFormulas: formulas(rows.filter(r => r.T)),
    gain: T - arms[4].T, gainEnergy: T - arms[1].T, valid: Math.round(E * v5.structural_validity),
    deep, rateDeep: ratio(deep), shareDeep: ratio(deep, T), shallow: T - deep,
    I, rateI: ratio(I), dual: count(r => r.dual_I), fill, low: count(r => r.T && r.moment < 0.10),
    J: formulas(rows.filter(r => r.J)), Jshift: formulas(rows.filter(r => r.Jshift)),
    calls: posts.length, cache: pct(cached, input),
  };
  if (sum(parts, "n") !== E || sum(parts, "hits") !== T || best.N !== E || fill !== stats.TI
      || ["S", "T", "TI", "TSM", "I", "dual", "J", "Jshift", "calls"].some(k => stats[k] !== best[k])) {
    throw new Error("Frozen benchmark and candidate counts disagree");
  }
  for (const key of ["mean", "median", "std", "min", "max"]) {
    const value = 1000 * v5.stability_stats[key + "_e_hull"];
    stats[key] = (key !== "std" && value > 0 ? "+" : "") + value.toFixed(2);
  }
  for (const node of all("[data-stat]")) {
    const key = node.dataset.stat;
    if (!Object.prototype.hasOwnProperty.call(stats, key)) throw new Error(`Unknown report statistic: ${key}`);
    node.textContent = fmt(stats[key]);
  }
  const columns = all("#benchmark-table th").map(th => th.textContent);
  $("strategies").innerHTML = arms.map((a, i) => {
    const values = [names[i], fmt(a.F) + " / " + fmt(a.N), a.S, a.T + "（" + ratio(a.T, a.N) + "）",
      a.TI + " · " + a.TSM, a.I + "（" + a.dual + "）", a.Jshift, a.calls];
    return "<tr>" + values.map((v, j) => `<td data-label="${columns[j]}">${v}</td>`).join("") + "</tr>";
  }).join("");


// ===========================================================
//                    Responsive SVG Charts
// ===========================================================
  const charts = [];
  function watch(el, draw) {
    charts.push([el, draw]);
  }
  function drawVisible() {
    for (const [el, draw] of charts) if (el.clientWidth) draw(el.clientWidth);
  }
  function svg(w, h, title, body) {
    return `<svg role="img" aria-label="${title}" width="100%" viewBox="0 0 ${w} ${h}">${body}</svg>`;
  }
  function text(x, y, value, size = 14, align = "start", weight = 500) {
    return `<text x="${x}" y="${y}" text-anchor="${align}" font-size="${size}" font-weight="${weight}" fill="#3d3d3a">${value}</text>`;
  }
  function bars(id, data, title, total, showRate = true) {
    const el = $(id);
    watch(el, width => {
      // 条长按总体计数统一缩放。筛选链从结构切换到化学式后仅比较绝对个数。
      const w = Math.max(width, 270);
      const step = id === "armBars" && window.innerWidth > 935 ? 66 : 49;
      const h = data.length * step + 4;
      const content = data.map(([name, n, color], i) => {
        const length = (w - 8) * n / total, y = step * i + 3;
        const value = showRate ? `${fmt(n)} · ${(100 * n / total).toFixed(1)}%` : fmt(n);
        return text(4, y + 16, name) + text(w - 4, y + 16, value, 14, "end", 600)
          + `<rect x="4" y="${y + 24}" width="${w - 8}" height="11" rx="3" fill="#f0eee6"/>
            <rect x="4" y="${y + 24}" width="${length}" height="11" rx="3" fill="${color || "#d97757"}"/>`;
      }).join("");
      el.innerHTML = svg(w, h, title, content);
    });
  }
  const metricLabels = {T: "严格拓扑", S: "普通", I: "高置信"};
  function switches(el, onChange) {
    const buttons = Object.entries(metricLabels).map(([key, name]) => {
      const button = document.createElement("button");
      button.textContent = key + " · " + name;
      button.dataset.metric = key;
      button.onclick = () => {
        buttons.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
        onChange(key);
      };
      el.append(button);
      return button;
    });
    buttons[0].click();
  }


// ===========================================================
//               Cumulative Hits and Final Counts
// ===========================================================
  function curves(box) {
    box.innerHTML = `<div class="switches" aria-label="曲线指标"></div>
      <div class="plot"></div><dl class="curve-values"></dl>`;
    const plot = box.querySelector(".plot"), legend = box.querySelector("dl");
    let metric;
    function graph(width) {
      if (!width) return;
      // 三档指标共享相同的导出预算与纵轴范围，直接比较整程累计命中数。
      const w = Math.max(270, width), h = Math.min(270, Math.max(200, w * .43));
      const top = 15, right = 24, left = 43, bottom = h - 35;
      const x = n => left + n / best.N * (w - left - right);
      const y = n => bottom - n / best.N * (bottom - top);
      const parts = [];
      for (let i = 0; i <= 5; i++) {
        const value = i * best.N / 5;
        parts.push(`<path d="M${left} ${y(value)}H${w - right}" stroke="#e5e2d8"/>`,
          text(left - 8, y(value) + 4, fmt(value), 12, "end"));
      }
      const ticks = window.innerWidth < 350 ? 2 : 5;
      for (let i = 0; i <= ticks; i++) {
        const n = i * best.N / ticks;
        parts.push(text(x(n), h - 10, fmt(n), 12, "middle"));
      }
      arms.forEach((a, i) => {
        const points = a.curve.map((v, j) => x(j + 1).toFixed(2) + "," + y(v[metric]).toFixed(2)).join(" ");
        parts.push(`<polyline points="${left},${bottom} ${points}" stroke="${colors[i]}" stroke-width="${i === 5 ? 2.9 : 1.9}" fill="none"/>`);
      });
      arms.forEach((a, i) => {
        const end = y(a.curve.at(-1)[metric]).toFixed(2);
        parts.push(`<circle cx="${x(a.N)}" cy="${end}" r="3.8" fill="${colors[i]}" stroke="#ffffff"/>`);
      });
      plot.innerHTML = svg(w, h, "按导出序号累计的六组命中数", parts.join(""));
    }
    watch(plot, graph);
    switches(box.querySelector(".switches"), key => {
      // 图例与端点均取最后一次有效导出的累计值，策略顺序不随指标切换。
      metric = "STI".indexOf(key);
      legend.innerHTML = [5, 4, 3, 2, 1, 0].map(i =>
        `<div><dt style="--series:${colors[i]}">${names[i]}</dt><dd>${arms[i].curve.at(-1)[metric]}</dd></div>`).join("");
      graph(plot.clientWidth);
    });
  }
  all(".curves").forEach(curves);


// ===========================================================
//         Element Coverage and Physical Distributions
// ===========================================================
  const symbols = "Ag Al As Au B Ba Be Bi Br C Ca Cd Cl Co Cs Cu F Fe Ga Ge H Hf Hg I In Ir K La Li Lu Mg Mo N Na Nb Ni O Os P Pb Pd Pt Rb Re Rh Ru S Sb Sc Se Si Sn Sr Ta Te Ti Tl V W Y Zn Zr".split(" ");
  const elements = new Map(symbols.map(s => [s, new Set()]));
  function atomSites(cif) {
    return cif.split("_atom_site_occupancy")[1].trim().split("\n").map(line => line.trim().split(/\s+/));
  }
  // 对每个结构按元素去重。直接读取 CIF 的位点符号，避免将 Hf 算作 H。
  for (const row of rows) {
    for (const [symbol] of atomSites(cifs[row.id])) elements.get(symbol).add(row.id);
  }
  for (const s of symbols) $("element").add(new Option(`${s} · ${elements.get(s).size}`, s));
  const frequency = [...elements].sort((a, b) => b[1].size - a[1].size);
  for (const [symbol, ids] of frequency) {
    const button = document.createElement("button");
    button.dataset.element = symbol;
    button.dataset.band = [1, 10, 25, 50, 100, 150].filter(min => ids.size >= min).length;
    button.innerHTML = `<strong>${symbol}</strong><span>${ids.size}</span>`;
    button.setAttribute("aria-label", `含 ${symbol} 的结构 · ${ids.size} 个`);
    button.onclick = () => {
      $("filters").reset();
      $("element").value = symbol;
      filter();
      location.hash = "viewer";
    };
    $("elements").append(button);
  }
  bars("tiers", Object.entries(diagnostics).map(([id, name], i) =>
    [name, count(r => r.J && r.electronic_tier === id), ["#a49780", "#438277", "#6a8ea7", "#d97757"][i]]),
    "联合凸包化学式的电子诊断", best.J);
  bars("volumes", [[5, 10], [10, 15], [15, 20], [20, 25], [25, 30], [30, 50]].map(([a, b]) =>
    [`${a} 至 ${b}`, count(r => r.volume_per_atom >= a && r.volume_per_atom < b), "#64889e"]), "每原子体积分布", best.N);
  const volumes = rows.map(r => r.volume_per_atom);
  const [minimum, maximum] = [Math.min(...volumes), Math.max(...volumes)].map(v => v.toFixed(2));
  $("moments").textContent = String.raw`各区间包含左端点，不含右端点。每原子体积为 $${minimum}$ 至 $${maximum}\,\text{\AA}^3/\mathrm{atom}$。`;
  // 体积分布的上下界来自末态测量值，写入后再排版单位。
  typeset($("moments"));
  bars("funnel", [
    ["有效导出 E", best.N, "#938b7e"], ["普通 S.U.N. S", best.S, "#8099aa"], ["严格拓扑 T", best.T],
    ["联合凸包 J", best.J], ["能量上移 J⁺", best.Jshift], ["参考相覆盖检查", window.blindRun.dense, "#52837b"],
    ["排除同族共存", window.blindRun.noPair, "#31665d"],
  ], "热力学筛选的保留数", best.N, false);
  const classes = ["TI_or_TCI", "TSM", "trivial"];
  $("matrix").innerHTML = table(["原胞", ...classes.map(label)], classes.map(p =>
    [label(p), ...classes.map(c => count(r => r.primitive === p && r.conventional === c))]))
    + `<p class="note">对角线表示两种晶胞的预测类别相同，共 ${fmt(count(r => r.primitive === r.conventional))} 个末态。</p>`;


// ===========================================================
//              Panel Comparisons and Attribution
// ===========================================================
  const headings = all("#comparison th").map(h => h.textContent);
  $("panels").innerHTML = arms.map((a, i) => {
    const values = [a.F, a.N, a.S, a.T, a.TSM, a.TI, a.I, a.dual, [a.C, a.TC, a.IC].join(" / "), a.J, a.Jshift, a.calls];
    return `<tr><td>${names[i]}</td>${values.map((n, j) =>
      `<td data-label="${headings[j + 1]}">${n}</td>`).join("")}</tr>`;
  }).join("");
  const comparisons = arms.map((a, i) => [names[i], a.T, colors[i]]);
  bars("armBars", comparisons, "六组完整运行的命中数", best.N);
  switches($("groupMetric"), key => {
    comparisons.forEach((row, i) => { row[1] = arms[i][key]; });
    const max = Math.max(...arms.map(a => a[key]));
    const leaders = names.filter((_, i) => arms[i][key] === max);
    $("groupSummary").textContent = `${leaders.join("和")}${leaders.length > 1 ? "均" : ""}得到 ${max} 个${metricLabels[key]}命中，为六组最高值。连续会话选择策略比固定双路由基线多 ${best[key] - arms[4][key]} 个。`;
    drawVisible();
  });
  // 同一实验图组中的终值和累计曲线始终对照同一筛选指标。
  for (const button of all(".comparison-visuals [data-metric]")) {
    button.addEventListener("click", () => {
      const other = document.querySelector(`.comparison-visuals [data-metric="${button.dataset.metric}"][aria-pressed="false"]`);
      if (other) other.click();
    });
  }
  function audit(key) {
    all("#voteMode button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.pool === key)));
    // 三种方法比较同一组备选。原候选分解能是否为正，按替换前的结构弛豫结果判定。
    const selected = decisions.votes.filter(v => key === "all" || (key === "diff" ? v.differs : v.swap && v.unstable));
    const totals = ["R", "M", "L"].map(k => [0, 1, 2].map(i => sum(selected.map(v => v[k]), i)));
    const delta = totals[2].map((n, i) => "STI"[i] + " " + signed(n - totals[1][i])).join("，");
    const methods = ["固定双路由基线", "最低静态能（min-E）", "语言模型（LLM）"];
    $("voteTable").innerHTML = table(["选择方式", "S", "T", "I"], methods.map((s, i) => [s, ...totals[i]]), "votes")
      + `<p class="note">模型相对最低静态能的净变化为 ${delta}。</p>`;
  }
  all("#voteMode button").forEach(b => b.onclick = () => audit(b.dataset.pool));
  audit("all");


// ===========================================================
//              Session Cache and Request History
// ===========================================================
  const peak = Math.ceil(Math.max(...posts.map(p => p.input)) / 4000) * 4000;
  $("postScale").innerHTML = [0, 1, 2, 3, 4].map(i =>
    `<span style="bottom:${i * 25}%">${fmt(peak * i / 4)}</span>`).join("");
  for (const n of [1, 10, 20, 25, 30, posts.length]) {
    const tick = document.createElement("span");
    tick.style.gridColumn = n;
    tick.textContent = n;
    $("postTicks").append(tick);
  }
  const detail = p => `第 ${p.i} 次${p.cut ? " · 压缩后" : ""}　输入 ${fmt(p.input)}，缓存命中 ${fmt(p.cached)}（${pct(p.cached, p.input)}），输出 ${p.output}，耗时 ${p.http.toFixed(2)} 秒`;
  function inspectPost(p) {
    $("postIndex").value = p.i;
    $("postDetail").textContent = detail(p);
    [...$("postBars").children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === p.i - 1)));
  }
  posts.forEach(p => {
    const b = document.createElement("button");
    b.setAttribute("aria-label", detail(p));
    b.innerHTML = `<i style="height:${100 * (p.input - p.cached) / peak}%"></i><i style="height:${100 * p.cached / peak}%"></i>`;
    b.onclick = b.onpointerenter = b.onfocus = () => inspectPost(p);
    $("postBars").append(b);
  });
  $("postIndex").oninput = e => inspectPost(posts[e.target.value - 1]);
  inspectPost(posts.find(p => p.cut));
  $("billing").textContent = `剔除首次请求，缓存命中率为 ${pct(cached - posts[0].cached, input - posts[0].input)}（${fmt(cached - posts[0].cached)} / ${fmt(input - posts[0].input)}）。全程未缓存输入 ${fmt(input - cached)} 个词元，输出 ${fmt(sum(posts, "output"))} 个，请求共耗时 ${sum(posts, "http").toFixed(2)} 秒。`;


// ===========================================================
//            Periodic Cell Projection and Rotation
// ===========================================================
  function crystalView(canvas, key) {
    const ctx = canvas.getContext("2d");
    const palette = ["#2378a2", "#db7545", "#5b9881", "#916bbe", "#ac476c", "#c59c2e"];
    let sites = [], corners = [], yaw, pitch, distance, drag;
    function reset() {
      yaw = .64;
      pitch = .54;
      drag = null;
      draw();
    }
    function readCell(cif) {
      const get = k => Number(cif.match(new RegExp("_cell_" + k + "\\s+(\\S+)"))[1]);
      const [a, b, c] = ["a", "b", "c"].map(k => get("length_" + k));
      const [alpha, beta, gamma] = ["alpha", "beta", "gamma"].map(k => get("angle_" + k) * Math.PI / 180);
      // 由三条晶格矢量及夹角重建斜晶胞。居中后作循环换轴，保留右手系。
      const cx = c * Math.cos(beta);
      const cy = (c * Math.cos(alpha) - cx * Math.cos(gamma)) / Math.sin(gamma);
      const cz = Math.sqrt(c * c - cx * cx - cy * cy);
      const lattice = [[a, 0, 0], [b * Math.cos(gamma), b * Math.sin(gamma), 0], [cx, cy, cz]];
      const atoms = atomSites(cif);
      const symbols = [...new Set(atoms.map(atom => atom[0]))];
      const fractional = atoms.map(atom => atom.slice(3, 6).map(Number));
      // 表格保留 CIF 位点顺序。晶格矢量按行存放，显示时消除浮点舍入产生的负零。
      const fixed = (n, digits) => n.toFixed(digits).replace(/^-0(?=\.0+$)/, "0");
      $("lattice").innerHTML = table(["矢量", "x", "y", "z"], lattice.map((v, i) =>
        ["abc"[i], ...v.map(n => fixed(n, 5))]));
      $("coords").innerHTML = table(["位点", "a", "b", "c"], fractional.map((v, i) =>
        [i + " " + atoms[i][0], ...v.map(n => fixed(n, 6))]));
      $("coords").scrollTop = 0;
      function cart(frac) {
        // 正交化后只在绘图坐标系平移晶胞中心，并循环换轴，保留晶格手性。
        const [x, y, z] = [0, 1, 2].map(k =>
          lattice.reduce((acc, v, j) => acc + (frac[j] - .5) * v[k], 0));
        return [z, x, y];
      }
      corners = Array.from({length: 8}, (_, i) => cart([i & 1, (i >> 1) & 1, i >> 2]));
      distance = Math.max(...corners.map(p => Math.hypot(...p)));
      key.replaceChildren(...symbols.map((s, i) => {
        const item = document.createElement("b");
        item.textContent = s + " × " + atoms.filter(atom => atom[0] === s).length;
        item.style.setProperty("--color", palette[i]);
        return item;
      }));
      sites = atoms.map((atom, i) => ({
        pos: cart(fractional[i]),
        color: palette[symbols.indexOf(atom[0])],
      }));
      reset();
    }
    function draw() {
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (!width || !height || !sites.length) return;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, width / 2, height / 2);
      // 晶胞与原子共用一次正交投影，按深度从远到近绘制位点。
      function rotate([x, y, z]) {
        const u = x * Math.cos(yaw) - z * Math.sin(yaw);
        const v = x * Math.sin(yaw) + z * Math.cos(yaw);
        return [u, y * Math.cos(pitch) - v * Math.sin(pitch), y * Math.sin(pitch) + v * Math.cos(pitch)];
      }
      const box = corners.map(rotate);
      const pad = Math.min(36, width * .09);
      const scale = Math.min(...[width, height].map((size, i) =>
        (size / 2 - pad) / Math.max(...box.map(p => Math.abs(p[i])))));
      ctx.scale(scale, scale);
      for (let i = 0; i < 8; i++) {
        for (const k of [1, 2, 4]) {
          if (i & k) continue;
          const front = box[i][2] + box[i + k][2] > 0;
          ctx.lineWidth = (front ? 1.4 : 1.1) / scale;
          ctx.strokeStyle = front ? "#453f37" : "#918a7c";
          ctx.beginPath();
          ctx.moveTo(box[i][0], box[i][1]);
          ctx.lineTo(box[i + k][0], box[i + k][1]);
          ctx.stroke();
        }
      }
      const points = sites.map(site => ({p: rotate(site.pos), color: site.color}));
      points.sort((a, b) => a.p[2] - b.p[2]);
      for (const {p: [x, y, z], color} of points) {
        const r = Math.min(24 / scale, .62) * (.96 + .14 * z / distance);
        const light = ctx.createRadialGradient(x - r * .37, y - r * .43, 0, x, y, r);
        light.addColorStop(0, "#fff");
        light.addColorStop(.30, color);
        light.addColorStop(.62, color);
        light.addColorStop(1, color.replace(/[0-9a-f]{2}/g, channel =>
          Math.round(parseInt(channel, 16) * .66).toString(16).padStart(2, "0")));
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = light;
        ctx.fill();
      }
    }
    canvas.onpointerdown = e => {
      canvas.setPointerCapture(e.pointerId);
      drag = [e.clientX, e.clientY, yaw, pitch];
    };
    canvas.onpointermove = e => {
      if (!drag) return;
      yaw = drag[2] + (e.clientX - drag[0]) * .01;
      pitch = drag[3] + (e.clientY - drag[1]) * .01;
      draw();
    };
    canvas.onlostpointercapture = () => { drag = null; };
    canvas.onkeydown = e => {
      if (!e.key.startsWith("Arrow")) return;
      e.preventDefault();
      yaw += (e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0) * .15;
      pitch += (e.key === "ArrowDown" ? 1 : e.key === "ArrowUp" ? -1 : 0) * .15;
      draw();
    };
    $("resetView").onclick = reset;
    new ResizeObserver(draw).observe(canvas);
    return readCell;
  }


// ===========================================================
//               Candidate Details and Downloads
// ===========================================================
  const view = crystalView($("cell"), $("legend"));
  function download(file, text, mime) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], {type: mime}));
    a.download = file;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  const energy = value => {
    const rounded = value.toFixed(2);
    return Number(rounded) === 0 ? "0.00" : signed(rounded);
  };
  const magnitude = (value, prefix = "") => value > 0 && value < 0.00005
    ? "&lt; 0.0001" : prefix + value.toFixed(4);
  function show(r) {
    $("inspector").hidden = !r;
    if (!r) return;
    for (const row of all("#results tr[data-id]")) {
      const current = row.dataset.id === r.id;
      row.classList.toggle("selected", current);
      row.querySelector("button").setAttribute("aria-pressed", String(current));
    }
    $("formula").innerHTML = chemistry(r.formula);
    $("identity").textContent = `编号 ${r.id} · 母体 ${r.root} · ${mode(r)} · 第 ${r.wave} 轮 · 保存胞 / 原胞 / 惯用胞：${[r.label, r.primitive, r.conventional].map(label).join(" · ")}`;
    const facts = [
      `<i>E</i><sub>d</sub> = ${energy(r.mp)} meV/atom`,
      `<i>f</i><sub>max</sub> ${magnitude(r.force, "= ")} eV/Å`,
      `|μ|<sub>max</sub> ${magnitude(r.moment, "= ")} μ<sub>B</sub>`,
      `空间群 ${r.sg} 号`, `惯用胞非平庸概率 <i>p</i><sub>conv</sub> = ${r.probability.toFixed(2)}`,
    ];
    const flags = [
      [r.S, "普通 S.U.N. S"], [r.T, "严格拓扑 T"], [r.deep, "深稳 T<sub>deep</sub>"], [r.I, "高置信 I"],
      [r.dual_I, "双胞均判 TI/TCI"], [r.J, "联合凸包 J"], [r.Jshift, "上移凸包 J⁺"],
    ];
    $("facts").innerHTML = facts.map(v => `<span>${v}</span>`).join("")
      + flags.filter(([ok]) => ok).map(([, v]) => `<span data-flag>${v}</span>`).join("");
    const change = r.swap ? `连续会话选择的替代结构 · 备选组 ${r.swap}` : "未替换原候选";
    $("trace").innerHTML = `<p><b>来源与电子填充</b>母体 ${r.root} · ${mode(r)} · ${change}。原胞电子数 ${r.primitive_Z}，${diagnostics[r.electronic_tier]}。</p>
      <p><b>结构与相竞争</b>${r.sites} 个位点 · 每原子体积 ${r.volume_per_atom.toFixed(3)} Å<sup>3</sup> · 6 Å 近邻图${r.connected ? "连通" : "不连通"}。
      联合凸包距离 <i>d</i>(0) = ${r.hull.toFixed(3)} meV/atom，上移 +${window.blindRun.offset.toFixed(2)} meV/atom 后 <i>d</i>(Δ) = ${r.shifted.toFixed(3)} meV/atom。</p>`;
    $("download").onclick = () => download(r.id + ".cif", cifs[r.id], "chemical/x-cif");
    view(cifs[r.id]);
  }
  function openCandidate(id) {
    // 导出序号与候选编号不相等。恢复原始排序后，再按该结构的实际序号定位。
    $("filters").reset();
    filtered = rows;
    const index = rows.findIndex(r => r.id === id);
    page = Math.floor(index / size);
    render(rows[index]);
    if (location.hash === "#inspector") navigate();
    else location.hash = "inspector";
  }
  $("example").onclick = () => openCandidate("D000154");


// ===========================================================
//               Candidate Filters and Pagination
// ===========================================================
  for (const [key,name] of Object.entries(diagnostics)) $("tier").add(new Option(name,key));
  let filtered = rows, page = 0;
  const size = 8;
  function render(selection) {
    const first = page * size;
    const visible = filtered.slice(first, first + size);
    $("results").innerHTML = visible.map(r =>
      `<tr data-id="${r.id}"><td><button>${chemistry(r.formula)}</button></td><td>${r.id}</td><td>${r.root}</td>
      <td>${r.sg}</td><td>${label(r.label)}</td><td>${energy(r.mp)}</td><td>${magnitude(r.force)}</td>
      <td>${magnitude(r.moment)}</td><td>${level(r)}</td></tr>`).join("")
      || '<tr><td colspan="9">未找到匹配结构，请调整筛选条件。</td></tr>';
    show(selection || visible.find(r => r.I) || visible[0]);
    $("range").textContent = filtered.length ? `第 ${first+1}–${first+visible.length} 条，共 ${fmt(filtered.length)} 条` : "0 条结果";
    $("page").textContent = `${filtered.length ? page+1 : 0} / ${Math.ceil(filtered.length/size)}`;
    $("prev").disabled = page === 0;
    $("next").disabled = first + size >= filtered.length;
    $("export").disabled = !filtered.length;
  }
  function filter() {
    const [raw,flag,category,route,order,tier,element] = ["query","level","label","route","sort","tier","element"].map(id=>$(id).value.trim());
    const q=raw.toLowerCase();
    filtered=rows.filter(r=>(!flag || r[flag]) && (!category || r.label===category)
      && (!route || r.mode===route) && (!tier || r.electronic_tier===tier)
      && (!element || elements.get(element).has(r.id))
      && (/^(sg\s*)?\d+$/.test(q) ? String(r.sg)===q.replace(/^sg\s*/,"")
          : [r.id,r.formula,r.root].some(x=>x.toLowerCase().includes(q))));
    if (order) filtered.sort((a,b)=>a[order]-b[order]);
    page=0;
    render();
  }
  $("results").onclick = e => {
    const target = e.target.closest("tr[data-id]");
    if (target) show(filtered.find(r => r.id === target.dataset.id));
  };
  $("filters").oninput = filter;
  $("filters").querySelector('button[type="reset"]').onclick = () => setTimeout(filter, 0);
  $("filters").onsubmit = e => e.preventDefault();
  $("prev").onclick = () => { page--; render(); };
  $("next").onclick = () => { page++; render(); };
  $("export").onclick = () => {
    const fields = Object.keys(rows[0]);
    const units = {mp:"mp_meV_atom", hull:"hull_meV_atom", shifted:"shifted_meV_atom", moment:"moment_muB", force:"force_eV_A",
      filtered_fmax:"filtered_fmax_eV_A", volume_per_atom:"volume_per_atom_A3"};
    const csv = [fields.map(k => units[k] || k), ...filtered.map(r => fields.map(k => r[k]))];
    const text = csv.map(row => row.map(x => `"${String(x).replaceAll('"','""')}"`).join(",")).join("\r\n");
    download("CrystalScout-candidates.csv", "\uFEFF" + text, "text/csv;charset=utf-8");
  };
  render();


// ===========================================================
//               Initial View and Layout Changes
// ===========================================================
  navigate();
  window.addEventListener("resize", drawVisible);
  document.fonts.ready.then(drawVisible);
})();
