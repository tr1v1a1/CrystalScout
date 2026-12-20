'use strict';
const $ = id => document.getElementById(id);

const names = {
    overview: '结果与候选',
    experiments: '实验对照',
    physics: '物理检查',
    method: '方法与计分',
    summary: '总结与计划'
};
const INK = '#3d3d3a';        // 图中文字
const MUTED = '#5e5d59';      // 次要文字
const GRID = '#e8e6dc';       // 网格线
const ACCENT = '#d97757';     // 正文重点
const NEUTRAL = '#b9b5aa';    // 柱图默认色
const physicalLabels = {
    joint: '联合凸包低磁矩',
    pressure: '能量上移后保留',
    pairs: '排除稀疏及同族共存'
};
const classNames = {
    trivial: '平庸',
    TSM: '拓扑半金属（TSM）',
    TI_or_TCI: '拓扑绝缘体类（TI/TCI）'
};

const BLUE = '#6a9bcc';
const DEEP = '#2f5f8f';
const tiers = ['价态平衡且 p ≥ 0.5', '仅价态平衡', '仅 p ≥ 0.5', '仅含典型阴离子', '其余金属或半金属', '奇电子金属或半金属'];

// Decode the compact export once. All counts, filters and curves share these records.
const {fields, labels: classes} = window.STAGE_V2;
const rows = window.STAGE_V2.rows.map(record => {
    const row = Object.fromEntries(fields.map((key, i) => [key, record[i]]));
    for (const key of ['label', 'primitive', 'conventional']) row[key] = classes[row[key]];
    for (const key of ['ordinary', 'strict', 'invest', 'joint', 'pressure', 'dense', 'pairs', 'new_root', 'over30']) {
        row[key] = Boolean(row[key]);
    }
    row.tier = tiers[row.tier];
    return row;
});

const display = v => (
    v === null || v === undefined ? '未提供'
        : typeof v === 'boolean' ? (v ? '是' : '否')
            : typeof v === 'number' ? Number(v.toFixed(3)).toLocaleString('zh-CN')
                : v
);
// 能量近零值用科学记数法，避免 1.26e-5 显示成 0.0000 或 -7.99e-6 显示成 -0.0000
function formatEnergy(v) {
    if (v === null || v === undefined) return '未提供';
    if (v === 0) return '0';
    if (Math.abs(v) < 1e-4) return v.toExponential(2);
    return v.toFixed(4);
}
const displayClass = v => classNames[v] || display(v);
// 化学式中的计量数写成下标，如 Zr2CuBiSb2 → Zr₂CuBiSb₂
const formulaHTML = f => String(f).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'})[c])
    .replace(/([A-Za-z)\]])(\d+(?:\.\d+)?)/g, '$1<sub>$2</sub>');

function el(tag, text, parent) {
    const node = document.createElement(tag);
    node.textContent = text;
    if (parent) parent.append(node);
    return node;
}

//============================================================
//                       视图切换与页内锚点路由
//============================================================
function openView(targetId) {
    const raw = targetId || 'overview';
    let sectionId = Object.hasOwn(names, raw) ? raw : 'overview';
    let anchor = null;
    if (!Object.hasOwn(names, raw)) {
        const node = $(raw);
        const owner = node && node.closest('main > section');
        if (owner && names[owner.id]) {
            sectionId = owner.id;
            anchor = node;
        }
    }
    for (const k of Object.keys(names)) {
        $(k).hidden = k !== sectionId;
        const tab = document.querySelector('[data-view="' + k + '"]');
        tab.classList.toggle('active', k === sectionId);
        tab.setAttribute('aria-current', k === sectionId ? 'page' : 'false');
    }
    $('toggle').setAttribute('aria-expanded', 'false');
    document.body.classList.remove('open');
    if (anchor) {
        const disclosure = anchor.closest('details');
        if (disclosure) disclosure.open = true;
        requestAnimationFrame(() => anchor.scrollIntoView({behavior: 'auto', block: 'start'}));
    } else {
        window.scrollTo(0, 0);
    }
}

// Embedded HTML previews can intercept hyperlinks or disallow URL changes.
// Always display the target directly, even on a repeat click.
const embedded = window.self !== window.top;
function navigateTo(id) {
    openView(id);
    if (!embedded && location.hash !== '#' + id) {
        history.pushState(null, '', '#' + id);
    }
}

if (embedded) {
    for (const link of document.querySelectorAll('a[href^="#"]')) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = link.className;
        button.classList.add('page-link');
        button.append(...link.childNodes);
        const id = link.hash.slice(1);
        button.onclick = () => navigateTo(id);
        link.replaceWith(button);
    }
} else {
    window.addEventListener('click', event => {
        if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        const link = event.target.closest('a[href^="#"]');
        if (!link) return;
        event.preventDefault();
        navigateTo(link.hash.slice(1));
    }, true);
}

for (const [id, name] of Object.entries(names)) {
    const b = el('button', name, document.querySelector('nav'));
    b.dataset.view = id;
    b.onclick = () => navigateTo(id);
}
onhashchange = () => openView(location.hash.slice(1));
$('toggle').onclick = () => {
    $('toggle').setAttribute('aria-expanded', String(document.body.classList.toggle('open')));
};
openView(location.hash.slice(1));

//============================================================
//                       SVG 绘图工具
//============================================================
function svgNode(tag, attrs, parent, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
}

const chartLayouts = new WeakMap();
const activeLayouts = new Map();
const chartObserver = new ResizeObserver(entries => {
    for (const {target, contentRect} of entries) {
        if (contentRect.width > 0 && chartLayouts.has(target)) {
            chartLayouts.get(target)(contentRect.width);
        }
    }
});

function plot(target, title, draw, ariaSummary) {
    const figure = el('figure', '', $(target));
    figure.className = 'chart';
    const caption = el('figcaption', '', figure);
    for (const part of title.split(/(?=（)/)) {
        el('span', part, caption).className = 'title-chunk';
    }
    const svg = svgNode('svg', {role: 'img', 'aria-label': ariaSummary || title}, figure);
    let previousWidth;
    function layout(width) {
        width = Math.round(width);
        if (width === previousWidth) return;
        previousWidth = width;
        svg.replaceChildren();
        if (ariaSummary) svgNode('title', {}, svg, ariaSummary);
        const height = draw(svg, width);
        svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
    }
    layout(svg.clientWidth || 610);
    chartLayouts.set(svg, layout);
    activeLayouts.set(svg, () => {
        if (!svg.isConnected) {
            activeLayouts.delete(svg);
            chartObserver.unobserve(svg);
            return;
        }
        previousWidth = undefined;
        layout(svg.clientWidth || 610);
    });
    chartObserver.observe(svg);
    return figure;
}

function line(s, x1, y1, x2, y2, stroke = GRID) {
    return svgNode('line', {x1, y1, x2, y2, stroke}, s);
}

function txt(s, x, y, value, anchor = 'start', size = 16, fill = INK) {
    return svgNode('text', {x, y, 'text-anchor': anchor, 'font-size': size, fill}, s, value);
}

// 计数轴取整：把最大值向上取到 4 等分后仍为“好看”刻度的上限
function niceMax(v, limit) {
    if (limit) return limit;
    if (v <= 0) return 4;
    const rawStep = v / 4;
    const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / pow;
    const mult = norm <= 1 ? 1 : norm <= 1.25 ? 1.25 : norm <= 1.5 ? 1.5 : norm <= 2 ? 2
        : norm <= 2.5 ? 2.5 : norm <= 3 ? 3 : norm <= 4 ? 4 : norm <= 5 ? 5 : norm <= 7.5 ? 7.5 : 10;
    let step = mult * pow;
    if (Number.isInteger(v) && v >= 4) step = Math.ceil(step);
    return step * 4;
}

// 横向柱状图（图内文字统一 >= 15px；过长说明改用可换行的 HTML .chart-foot）
function bars(target, title, entries, unit, limit, footNote, formatValue = display) {
    const max = niceMax(Math.max(...entries.map(e => e[1]), 1), limit);
    const measure = document.createElement('canvas').getContext('2d');
    const summary = title + '：' + entries.map(([name, value]) => name + ' ' + formatValue(value)).join('，');
    const figure = plot(target, title, (s, width) => {
        const fontSize = 15;
        measure.font = fontSize + 'px ' + getComputedStyle(s).fontFamily;
        const labelWidth = Math.ceil(Math.max(...entries.map(([label]) => measure.measureText(label).width)));
        const compact = width < 420 || labelWidth > width * 0.45;
        const start = compact ? 12 : labelWidth + 14;
        const valueWidth = Math.max(...entries.map(([, value]) => measure.measureText(formatValue(value)).width));
        const end = width - Math.max(58, Math.ceil(valueWidth) + 18);
        const step = compact ? 54 : (s.closest('.paired') ? 52 : 40);
        const top = 4;
        const axis = top + entries.length * step + 8;
        const position = v => start + (end - start) * v / max;
        for (let i = 0; i <= 4; i++) {
            const x = position(max * i / 4);
            line(s, x, top, x, axis);
            txt(s, x, axis + 21, display(max * i / 4), 'middle', 15, MUTED);
        }
        entries.forEach(([name, value, fill = NEUTRAL], i) => {
            const y = top + i * step + (compact ? 33 : 19);
            const label = txt(s, compact ? 2 : start - 10, compact ? y - 12 : y + 5, name, compact ? 'start' : 'end', fontSize);
            label.classList.add('bar-label');
            const barW = Math.max(0, position(value) - start);
            svgNode('rect', {x: start, y: y - 7, width: barW, height: 14, rx: 4, fill}, s);
            txt(s, start + barW + 8, y + 5, formatValue(value), 'start', 15, INK).classList.add('bar-value');
        });
        if (unit) {
            txt(s, (start + end) / 2, axis + 46, unit, 'middle', 15, MUTED);
            return axis + 54;
        }
        return axis + 30;
    }, summary);
    if (footNote) {
        const foot = el('p', footNote, figure);
        foot.className = 'chart-foot';
    }
    return figure;
}


function cumulative(target, title, curves, ymax, axis) {
    const summary = curves.map(c => c.name + ' · ' + c.points.at(-1)[1] + ' 个').join('，');
    const figure = plot(target, title, (svg, width) => {
        const left = 42, right = width - 24, top = 36;
        const bottom = top + Math.min(355, Math.max(214, width * .34));
        const x = n => left + n / 1000 * (right - left);
        const y = n => bottom - n / ymax * (bottom - top);
        for (let i = 0; i <= 4; i++) {
            const step = i * 250, hits = i * ymax / 4;
            line(svg, x(step), top, x(step), bottom);
            line(svg, left, y(hits), right, y(hits));
            txt(svg, x(step), bottom + 22, step, 'middle', 15, MUTED);
            txt(svg, left - 6, y(hits) + 5, hits, 'end', 15, MUTED);
        }
        txt(svg, left, 18, '累计命中数', 'start', 15, MUTED);
        txt(svg, (left + right) / 2, bottom + 50, axis, 'middle', 15, MUTED);
        for (const {points, color, dash} of curves) {
            svgNode('polyline', {
                points: points.map(([n, value]) => x(n) + ',' + y(value)).join(' '),
                fill: 'none', stroke: color, 'stroke-width': dash ? 2.2 : 3,
                'stroke-dasharray': dash || 'none'
            }, svg);
            const [n, value] = points.at(-1);
            txt(svg, x(n) - 2, y(value) + (dash ? -10 : 21), value, 'middle', 15, INK);
        }
        return bottom + 60;
    }, title + '，' + summary);
    const legend = el('div', '', figure);
    legend.className = 'legend';
    for (const {name, color, dash, points} of curves) {
        const item = el('span', '', legend);
        const swatch = svgNode('svg', {viewBox: '0 0 26 12', 'aria-hidden': 'true'}, item);
        const sample = line(swatch, 0, 6, 26, 6, color);
        sample.setAttribute('stroke-width', 2.5);
        sample.setAttribute('stroke-dasharray', dash || 'none');
        item.append(name + ' · ' + points.at(-1)[1] + ' 个');
    }
    return figure;
}

const end = {exports: rows.length};
for (const k of ['ordinary', 'strict', 'invest', 'joint', 'pressure', 'dense', 'pairs']) {
    end[k] = rows.filter(r => r[k]).length;
}
end.TSM = rows.filter(r => r.strict && r.label === 'TSM').length;
end.TI = rows.filter(r => r.strict && r.label === 'TI_or_TCI').length;
$('breakdownTotal').innerHTML = end.strict + '<span class="total-denom">/ ' + end.exports.toLocaleString('zh-CN') + '</span>';
$('breakdownRate').textContent = '占有效结构的 ' + (end.strict / end.exports * 100).toFixed(1) + '%';
for (const [label, value, color, cls] of [
    ['拓扑半金属', end.TSM, '#d97757', ''],
    ['拓扑绝缘体类', end.TI, '#6a9bcc', ''],
    ['未命中', end.exports - end.strict, '#7a7870', 'comp-miss']
]) {
    const segment = el('span', '', document.querySelector('.composition'));
    segment.style.flexGrow = value;
    const item = el('div', '', $('compositionKey'));
    if (cls) item.className = cls;
    for (const node of [segment, item]) node.style.setProperty('--segment', color);
    el('dt', label, item);
    el('dd', value + ' 个', item);
}


const kpis = [
    ['公开 V5 普通 S.U.N.', 'ordinary', '', '相对 MP 凸包的分解能小于零，配方和结构相对 5,000 条参考记录均新颖，占 85.6%'],
    ['严格拓扑 S.U.N.', 'strict', '核心指标', '要求末态质量达标、预测非平庸且通过批内去重，对应 786 种化学式'],
    ['高置信拓扑', 'invest', '加严筛选', '其中 172 个双胞均为 TI/TCI，301 个双胞均为 TSM，14 个双胞类别不同'],
    [physicalLabels.joint, 'joint', '', '763 种配方位于联合凸包，其中 748 种末态最大磁矩低于 0.10 μB，覆盖 278 类骨架'],
    [physicalLabels.pressure, 'pressure', '', '候选能量统一上移 24.5 meV/atom 后重算联合凸包，保留 200 类骨架'],
    [physicalLabels.pairs, 'pairs', '', '排除稀疏体系后剩 471 种，再排除 Zr/Hf、Pd/Pt、Rh/Ir 共存配方，覆盖 182 类骨架']
];
for (const [name, key, badgeText, caption] of kpis) {
    const a = el('article', '', $(['ordinary', 'strict', 'invest'].includes(key) ? 'officialMetrics' : 'physicalMetrics'));
    if (key === 'strict') a.className = 'metric-core';
    const title = el('div', '', a);
    title.className = 'metric-title';
    el('span', name, title);
    if (badgeText) {
        const badge = el('em', badgeText, title);
        badge.className = key === 'strict' ? 'badge-core' : 'badge-extra';
    }
    el('b', end[key], a);
    el('small', caption, a);
}

function accumulated(key) {
    let count = 0;
    return rows.map((r, i) => [i + 1, count += Number(r[key])]);
}
cumulative('heroCurve', '全库默认模式的累计命中', [
    {name: '普通 S.U.N.', points: accumulated('ordinary'), color: DEEP, dash: '6 3'},
    {name: '严格拓扑 S.U.N.', points: accumulated('strict'), color: '#c96442'}
], 1000, '导出顺序（第 n 个结构）');

//============================================================
//                       首页：候选明细
//============================================================
const filters = [
    ['ordinary', '普通 SUN：全部'],
    ['label', '拓扑类别：全部'],
    ['strict', '严格拓扑 S.U.N.：全部'],
    ['invest', '高置信拓扑：全部'],
    ['joint', physicalLabels.joint + '：全部'],
    ['pressure', physicalLabels.pressure + '：全部'],
    ['tier', '电子分档：全部'],
    ['pairs', '排除稀疏及同族共存：全部']
];
for (const [key, label] of filters) {
    const s = el('select', '', $('filters'));
    s.id = 'f-' + key;
    s.setAttribute('aria-label', label);
    s.add(new Option(label, ''));
    for (const v of new Set(rows.map(r => r[key]))) {
        s.add(new Option(key === 'label' ? displayClass(v) : display(v), String(v)));
    }
    s.onchange = () => { offset = 0; list(); };
}

const reset = el('button', '清除筛选', $('filters'));
reset.id = 'reset';
reset.onclick = () => {
    $('query').value = '';
    for (const [key] of filters) $('f-' + key).value = '';
    offset = 0;
    list();
    $('query').focus();
};

const labels = {
    id: '编号',
    formula: '化学式',
    root: '母体编号',
    sg: '空间群编号',
    label: '拓扑类别（保存胞）',
    ordinary: '公开 V5 普通 S.U.N.',
    strict: '严格拓扑 S.U.N.',
    invest: '高置信拓扑',
    mp_ed: '相对 MP 参考凸包的分解能（eV/atom）',
    joint_ed: '相对联合凸包的距离（eV/atom，通过阈值 ≤ 1e-7）',
    moment: '末态预测最大原子磁矩（μB，低磁矩 < 0.10）',
    tier: '互斥电子分档（奇电子优先归入末档）',
    framework: '几何骨架编号（按首次出现排序）',
    joint: physicalLabels.joint,
    pressure: physicalLabels.pressure,
    dense: '上移后排除稀疏体系',
    pairs: '再排除同族共存',
    primitive: '原胞预测', conventional: '惯用胞预测',
    electrons: '原胞电子数', gap: '带隙代理概率',
    shifted_ed: '能量上移后的联合凸包距离（eV/atom）',
    reference_count: '子体系参考化合物配比数',
    new_root: '来自全库新增的 1,479 个母体', over30: '缩放前体积超过 30 Å³/atom'
};
let offset = 0;

function details(r) {
    $('details').replaceChildren();
    $('detailTitle').innerHTML = formulaHTML(r.formula) + ' · ' + r.id;
    for (const [k, l] of Object.entries(labels)) {
        el('dt', l, $('details'));
        let value = ['label', 'primitive', 'conventional'].includes(k) ? displayClass(r[k]) : display(r[k]);
        if (['mp_ed', 'joint_ed', 'shifted_ed'].includes(k)) value = formatEnergy(r[k]);
        if (r[k] != null && k === 'moment') value = r[k].toFixed(4);
        const dd = el('dd', value, $('details'));
        if (k === 'formula') dd.innerHTML = formulaHTML(r.formula);
    }
    $('detail').showModal();
    $('detail').scrollTop = 0;
}

function list() {
    const q = $('query').value.trim().toLowerCase();
    const selection = rows.filter(r => (
        [r.id, r.formula, r.root].join(' ').toLowerCase().includes(q)
        && filters.every(([k]) => !$('f-' + k).value || String(r[k]) === $('f-' + k).value)
    ));
    const body = $('candidates').tBodies[0];
    body.replaceChildren();
    for (const r of selection.slice(offset, offset + 10)) {
        const tr = body.insertRow();
        el('button', r.id, tr.insertCell()).onclick = () => details(r);
        tr.insertCell().innerHTML = formulaHTML(r.formula);
        tr.insertCell().textContent = displayClass(r.label);
        for (const k of ['strict', 'invest', 'joint', 'pressure']) {
            const cell = tr.insertCell();
            const pill = el('span', r[k] ? '是' : '否', cell);
            pill.className = r[k] ? 'pill-yes' : 'pill-no';
        }
    }
    if (!selection.length) {
        const empty = body.insertRow().insertCell();
        empty.colSpan = 7;
        empty.textContent = '没有匹配的候选，请更改条件或清除筛选。';
    }
    $('count').textContent = (
        (selection.length ? (offset + 1) + '–' + Math.min(offset + 10, selection.length) : '0')
        + ' / ' + selection.length + ' 个'
    );
    $('prev').disabled = offset === 0;
    $('next').disabled = offset + 10 >= selection.length;
}
$('close').onclick = () => $('detail').close();
$('query').oninput = () => { offset = 0; list(); };
$('prev').onclick = () => { offset -= 10; list(); };
$('next').onclick = () => { offset += 10; list(); };
list();

// Count each retained formula once, using the same flags as the results table.
const retained = rows.filter(r => r.joint);
bars('electrons', '联合凸包低磁矩化学式的电子结构分档（748 种不重复化学式）',
    tiers.map((name, i) => [name, retained.filter(r => r.tier === name).length, i === 5 ? ACCENT : NEUTRAL]),
    '配方数', 500, '奇电子配方归入末档。偶电子配方依次按价态平衡、带隙概率和阴离子组成分档。');
bars('elements', '联合凸包低磁矩化学式中含磁性门控元素（V、Fe、Co、Ni）的配方数',
    ['Ni', 'Co', 'V', 'Fe'].map(symbol => ['含 ' + symbol,
        retained.filter(row => row.formula.match(/[A-Z][a-z]?/g).includes(symbol)).length,
        symbol === 'Ni' ? ACCENT : NEUTRAL]), '配方数', 120,
    '每种元素分别统计含有该元素的低磁矩配方。');
bars('funnel', '能量与化学检查后保留的配方数', [
    ['严格命中配方', new Set(rows.filter(r => r.strict).map(r => r.formula)).size, ACCENT],
    ['位于联合凸包', 763],
    [physicalLabels.joint, end.joint], [physicalLabels.pressure, end.pressure],
    ['排除稀疏体系', end.dense], [physicalLabels.pairs, end.pairs, DEEP]
], '', 800, '各行均按不同约化化学式计数。');

// Use the numerical tables as the source for the comparisons.
const series = key => Array.from($('data-' + key).tBodies[0].rows,
    row => Array.from(row.cells, cell => cell.textContent));
const number = value => Number(value.replace(/[,%]/g, ''));
// Each character is one formal dispatch. A dash marks an unexported attempt.
const armStyles = [
    ['#c96442', ''], [DEEP, '7 3'], ['#7e699b', '3 3'],
    ['#ac486e', '8 3 2 3'], ['#388579', ''], ['#958146', '10 3 2 3']
];
const arms = series('long').map((r, i) => {
    const [color, dash] = armStyles[i];
    const formal = [[0, 0]], exports = [[0, 0]];
    let hits = 0;
    for (const outcome of window.STAGE_V2.dispatch[i]) {
        if (outcome === 'T' || outcome === 'I') hits++;
        formal.push([formal.length, hits]);
        if (outcome !== '-') exports.push([exports.length, hits]);
    }
    return {name: r[0], strict: number(r[1]), invest: number(r[2]), color, dash, formal, exports};
});

function ablationCurves() {
    let byExport = true;
    const figure = plot('trajectory', '六种配置的累计严格命中', (svg, width) => {
        const left = 40, right = width - 24, top = 32, bottom = width < 420 ? 241 : 281;
        const maxX = byExport ? 1000 : Math.ceil(Math.max(...arms.map(a => a.formal.length - 1)) / 200) * 200;
        const maxY = Math.ceil(Math.max(...arms.map(a => a.strict)) / 200) * 200;
        const x = n => left + n / maxX * (right - left);
        const y = n => bottom - n / maxY * (bottom - top);
        for (let i = 0; i <= 4; i++) {
            const n = i * maxX / 4, t = i * maxY / 4;
            line(svg, x(n), top, x(n), bottom);
            line(svg, left, y(t), right, y(t));
            txt(svg, x(n), bottom + 22, n, 'middle', 14, MUTED);
            txt(svg, left - 6, y(t) + 5, t, 'end', 14, MUTED);
        }
        txt(svg, left, 16, '累计严格命中数', 'start', 15, MUTED);
        txt(svg, (left + right) / 2, bottom + 46, byExport ? '有效导出顺序' : '正式派工步数', 'middle', 15, MUTED);
        for (const a of [...arms].reverse()) {
            const points = byExport ? a.exports : a.formal;
            svgNode('polyline', {
                points: points.map(([n, t]) => x(n) + ',' + y(t)).join(' '),
                fill: 'none', stroke: a.color, 'stroke-width': a === arms[0] ? 3 : 2.2,
                'stroke-dasharray': a.dash || 'none', 'stroke-linejoin': 'round'
            }, svg);
            svgNode('circle', {cx: x(points.length - 1), cy: y(a.strict), r: 3.5, fill: a.color}, svg);
        }
        return bottom + 54;
    }, arms.map(a => a.name + ' ' + a.strict + ' 个严格命中').join('，'));
    const svg = figure.querySelector('svg');
    const controls = el('div', '', figure);
    controls.className = 'curve-controls';
    figure.insertBefore(controls, svg);
    for (const [i, title] of ['按有效导出', '按正式派工'].entries()) {
        const button = el('button', title, controls);
        button.type = 'button';
        button.setAttribute('aria-pressed', String(i === 0));
        button.onclick = () => {
            byExport = i === 0;
            for (const other of controls.children) other.setAttribute('aria-pressed', String(other === button));
            activeLayouts.get(svg)();
        };
    }
    const legend = el('div', '', figure);
    legend.className = 'legend';
    for (const a of arms) {
        const item = el('span', '', legend);
        const sample = svgNode('svg', {viewBox: '0 0 26 12', 'aria-hidden': 'true'}, item);
        const swatch = line(sample, 0, 6, 26, 6, a.color);
        swatch.setAttribute('stroke-width', 3);
        swatch.setAttribute('stroke-dasharray', a.dash || 'none');
        item.append(a.name + ' · ' + a.strict);
    }
}

function ablationBars() {
    const figure = plot('armBars', '严格拓扑与高置信命中对比', (s, width) => {
        const compact = width < 460;
        const start = compact ? 8 : 156, end = width - 42;
        const step = compact ? 75 : 64, axis = step * arms.length + 10;
        const x = n => start + n / 1000 * (end - start);
        for (let n = 0; n <= 1000; n += 250) {
            line(s, x(n), 0, x(n), axis);
            txt(s, x(n), axis + 20, n, 'middle', 14, MUTED);
        }
        for (const [i, a] of arms.entries()) {
            const y = i * step + (compact ? 36 : 22);
            txt(s, compact ? 0 : start - 10, compact ? y - 17 : y + 14,
                a.name, compact ? 'start' : 'end', 15, i ? INK : '#ad4d2d').classList.add('bar-label');
            for (const [j, v] of [a.strict, a.invest].entries()) {
                const cy = y + j * 19;
                svgNode('rect', {x: start, y: cy - 6, width: x(v) - start, height: 12,
                    rx: 3, fill: j ? BLUE : ACCENT}, s);
                txt(s, x(v) + 6, cy + 5, v, 'start', 15, INK).classList.add('bar-value');
            }
        }
        txt(s, (start + end) / 2, axis + 44, '命中结构数', 'middle', 15, MUTED);
        return axis + 52;
    }, arms.map(a => a.name + '严格命中 ' + a.strict + ' 个，高置信 ' + a.invest + ' 个').join('，'));
    const legend = el('div', '', figure);
    legend.className = 'legend';
    for (const [name, color] of [['严格拓扑', ACCENT], ['其中高置信', BLUE]]) {
        const item = el('span', '', legend);
        const sample = el('i', '', item);
        sample.className = 'legend-swatch';
        sample.style.backgroundColor = color;
        item.append(name);
    }
}
ablationCurves();
ablationBars();
bars('symmetry', '完整框架的末态空间群保持率（0.01 Å / 5°）', [
    ['单点替位（18/242）', 100 * 18 / 242, BLUE],
    ['整轨道替位（439/447）', 100 * 439 / 447, BLUE],
    ['双轨道协同（301/311）', 100 * 301 / 311, BLUE],
    ['全部导出（758/1,000）', 75.8, ACCENT]
], '空间群保持率（%）', 100, '每个子代的终检空间群与编辑时直接父体的空间群比较。括号内为同群数与导出数。', v => v.toFixed(1) + '%');
bars('missBars', '历史被拒池的分层抽检（100 个离线弛豫样本）', [
    ['[1/3, 0.60)（3/7）', 300/7, BLUE], ['[0.60, 0.80)（2/16）', 12.5, BLUE],
    ['[0.80, 1.00]（1/77）', 100/77, BLUE], ['被拒池加权估计', 2.43, ACCENT]
], '潜在误筛率（%）', 60, '按静态平庸概率分层。括号内为潜在严格命中数与抽样数，末行按各层在被拒池中的占比加权。', v => v.toFixed(2) + '%');

bars('overlapBars', '独立母体子库的终态重合率',
    series('overlap').map((r, i) => [r[0], number(r[3]), i === 3 ? ACCENT : BLUE]),
    'Jaccard 交并比（%）', 6,
    '以第一折和第二折为例，共有 52 个相同终态，合并去重后为 1,792 个，交并比为 52 / 1,792 ≈ 2.90%。',
    value => value.toFixed(2) + '%');
bars('compileBars', '五项任务中满足目标的严格拓扑命中数', [
    ['无目标约束参照', 13], ['单轮 LLM 表单', 49], ['人工配置表单', 53, BLUE],
    ['多波自适应表单', 53, BLUE], ['受控 AST 规则编译', 133, ACCENT]
], '严格命中数（个）', 160,
    '每种方法的分母均为五项任务合计 300 个导出。',
    value => value + ' / 300');
bars('waveBars', '固定两波决策的离线回放耗时', [
    ['第一波：未加前移剪枝', 58.62, BLUE], ['第一波：启用前移剪枝', 5.62, ACCENT],
    ['第二波：未加前移剪枝', 85.04, BLUE], ['第二波：启用前移剪枝', 8.18, ACCENT]
], '波内执行时间（秒）', 100,
    '两波合计从 143.66 秒降至 13.80 秒，波内回放约快 10.4 倍。',
    value => value.toFixed(2) + ' s');

// 随包字体加载完成后重绘仍在 DOM 中的图表，使柱状图标签按实际字体测宽
if (document.fonts) document.fonts.ready.then(() => { for (const f of activeLayouts.values()) f(); });

renderMathInElement(document.querySelector('main'), {
    delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false }
    ],
    throwOnError: true
});
