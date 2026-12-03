// Dataset viewer front end: one shared top bar, six pages (#review #batch #quality #models #eval #stage). Data from server.py.
'use strict';
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const el = html => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const fx = (x, d = 2) => x == null ? '–' : (+x).toFixed(d);
const FPS = 30, sec = f => (f / FPS).toFixed(2), f2 = x => x == null ? '–' : x.toFixed(2);
const NAMES = ['左肩转', '左肩抬', '左肘', '左腕屈', '左腕转', '左夹爪', '右肩转', '右肩抬', '右肘', '右腕屈', '右腕转', '右夹爪'];
const TAGS = ['微调', '突变', '重抓', '放错位置', '停顿', '掉落', '卡住'];
const REF_NAME = 'v4-handover2-trimmed';
const RATES = [1, 2, 4, 8];
const LS = {get(k, d) { try { return JSON.parse(localStorage.getItem('dv_' + k)) ?? d } catch (e) { return d } },
            set(k, v) { try { localStorage.setItem('dv_' + k, JSON.stringify(v)) } catch (e) {} }};

async function api(path, body) {
  const r = await fetch(path, body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {});
  const j = await r.json().catch(() => ({error: r.statusText}));
  if (!r.ok) throw Object.assign(new Error(j.error || r.status), {detail: j.detail});
  return j;
}
const status = (t, err) => { const s = $('#status'); s.textContent = t; s.className = err ? 'err' : ''; };

// ---------- page format (README "页面格式") ----------
// Every page uses the same slots and nothing else: the toolbar holds controls and legends only; explanations live in HELP
// (the 说明 button); a panel is a title + facts + its content; a column's meaning is its header tooltip; three fixed states;
// warnings go to status(). No free sentences on the page.
const facts = list => `<span class="facts">${list.filter(Boolean).map(([k, v, cls]) => `<span class="fact ${cls || ''}">${esc(k)}${v == null ? '' : ` <b>${v}</b>`}</span>`).join('')}</span>`;
const STATE = {loading: '加载中…', none: '未选择数据集', empty: '没有数据'};
const state = kind => `<p class="mute">${STATE[kind]}</p>`;
const errLine = e => `<p class="err" title="${esc(e.detail || '')}">${esc(e.message)}</p>`;
const short = id => id.replace(/^eval-/, '');
const SCORE_HELP = [
  ['阶段', '全工具只有一套：9 个 fine9 阶段（A前往、A对位、A抓住、A抓着、AB对位、B抓住、B抓着、B放下、复位），颜色处处相同。'],
  ['质量分', `0.4 平滑 + 0.3 速度 + 0.3 不停顿，对比人类基准 ${REF_NAME} 的中位数。任务结束 = 复位开始；速度只算成功且走到复位的；保留范围里没有复位的不计速度。`],
];
const HELP = {
  review: [
    ['审阅 / 裁剪', '默认只看和打标签。只有原始录制能裁剪（T）；一份 spec = 要生成的一个数据集；已构建的 spec 只读，要改先"另存为"。'],
    ['时间轴', '按住拖动预览，松手接着播。裁剪模式：[ ] 设起点 / 终点；点剪切段或橙色把手后按 Delete 删除；细框 = 规则算出的保留范围。'],
    ['关节曲线', '实线 = 从臂 observation.state，虚线 = 主臂指令 action。红线 = 突变，黄色 = 停顿超过 1 秒。'],
    ['结尾容差', '尾部从每个关节都保持在最终姿态这么多以内的第一帧结束（v6 = 10）。'],
    ...SCORE_HELP,
  ],
  batch: [
    ['格子', '点格子标题看大图、关节曲线、打标签。空格 = 全部播放 / 暂停。'],
    ...SCORE_HELP,
  ],
  quality: [
    ['历史表', '每列是该数据集各条的中位数。点行加入 / 移出对比（最多 4 个数据集）。'],
    ['筛选条件', '悬停条件看它量的是什么。条件和数字与命令行 curate.py 相同。jerk、峰值速度看从臂 observation.state，停顿看主臂指令 action。结果按条件顺序累计，一条可能同时不满足好几条。'],
    ['逐条', '点图上的点或表格的行看视频。行尾按钮强制保留 / 去掉，存在 dataset_labels.json。'],
    ['起止画面', '每条左边是保留范围第一帧，右边是最后一帧（头部相机）。1 = 开头立着，2 = 放进框里，3 = 没问题；标了前两个就去掉这条，"没问题"只记作看过；再按一次取消。'],
    ...SCORE_HELP,
  ],
  models: [
    ['每批模型', '你的笔记，存在 git 里的 docs/model_batches.csv。点格子直接改，离开格子就保存；"新增一批"加一行，一行全部清空就删掉。改了中文，这一格的英文会清空，等人补（"英文待补"）。'],
    ['批次', '工具栏选一批，模型总表只显示它"模型"格里的那些。'],
    ['来源', 'docs/models.csv，一行一个 HF 上的模型。用 python docs/workflows/sync/models.py 从 HF 重新生成；说明列手写。网页不改它。'],
    ['评测', '成功数 / 试次数。总分和阶段漏斗来自这台机器上的 eval-<模型>。'],
    ['灰色', '这台机器上没有这份数据。'],
    ...SCORE_HELP,
  ],
  eval: [
    ['总分', '0.5 × 完成度 + 0.5 × 质量。规则文档：docs/workflows/eval-scoring/README.zh.md。'],
    ['阶段漏斗', '在上面对比表里，每个评测一格：9 根柱子从左到右是 9 个阶段。柱高 = 通过的试次占全部的比例，柱顶 = 通过次数，柱下红字 = 在这一步失败的占走到这一步的 %（没人失败就不标），颜色越浓通过率越高。进入 = 走到这个阶段；通过 = 进入了下一个阶段；复位通过 = 人工标成功。'],
    ['完成度', '每个阶段的通过率 (通过 + 1) / (进入 + 2)，≤ 0.5 记 0，9 个取平均。'],
    ['人工判断优先', '标成功 = 9 个阶段全过。标失败且备注写"<阶段>失败"（如 AB对位失败）= 停在该阶段。标失败没写备注 = 规则看到的最远阶段；规则会把夹爪空抓读成后面的阶段，可能多算。'],
    ['区间', '完成度、质量、总分：按试次自助抽样 2000 次的 95% 区间。阶段和成功率：Wilson 95%。'],
    ['对比', '只列顶上“数据集”里选中的评测，新版本在上，同版本按总分排。点一行跳到它下面的详情。'],
    ['筛选（工具栏）', '只对下面的逐试次表：试次 = 全部 / 成功 / 失败；备注 = 全部 / 有 / 没有备注。大图里 A / D 只在筛出的试次里切换。'],
    ['失败阶段（大图）', '失败试次的大图里有 9 个阶段按钮：点一下或按数字键 1–9 把“<阶段>失败”写进备注开头（替换原来写的），0 = 去掉、按规则。不用打字。'],
    ['已审阅', '详情标题右边的按钮：这个评测的标签都看过了就点，对比表的评测名后面显示“已审阅”（存在 dataset_labels.json 的 _reviewed）。再点取消。'],
    ['阶段时间线', '每一帧的阶段标签：规则算的；失败且备注写了"<阶段>失败"的，之后的阶段都压回那个阶段。下面黑条 = 夹爪真的夹住（指令比读数低 2 以上、读数 4–20、≥ 0.5 秒）；红框 = 标签说 A抓着 / AB对位 / B抓住 时 A 没夹住，或 B抓着 时 B 没夹住。写对备注后红框会消失。点时间线从那一刻播放。'],
    ...SCORE_HELP,
  ],
  stage: [
    ['每行', '一个试次。上面的色带 = 规则阶段（评测时的实时输入 stages.csv，没有就离线重算 fine9），下面的色带 = 模型自己判断的阶段。'],
    ['曲线', '黑线 = 规则进度，蓝线 = 模型进度。'],
    ['标记', '▼ 倒退，▲ 跳阶段或进度跳变。实心 = 模型，空心 = 规则。'],
    ['结束', '任务结束点来自 episode_end.csv（eval-scoring/mark_end.py），之后变灰，不截断数据。'],
    ['模型阶段来源', '评测时模型的输出，或同一个阶段模型离线重放所有评测（stages_offline.csv）。'],
    ['夹住', '两条色带中间的细条：夹爪夹住东西（指令比读数低 2 以上、读数在 4–20 之间、持续 ≥ 0.5 秒），不看阶段规则。深 = 先夹住的 A，浅 = B。'],
    ['与夹爪矛盾', '色带上的红框：这段阶段和夹爪对不上（≥ 0.5 秒），允许 ±0.5 秒误差。A抓着 / AB对位 / B抓住 要 A 夹住，B抓着 要 B 夹住。上面一条是规则，下面一条是模型。'],
    ['筛选（工具栏）', '标签≠规则 = 标成功却没到复位，或标失败却到了复位；规则≠夹爪 / 模型≠夹爪 = 有红框；模型≠规则 = 结束前逐帧一致率 < 80%；中途回到开头 = 3 秒后退回 A前往 / A对位。'],
    ...SCORE_HELP,
  ],
};
const KEYS = ['快捷键', 'A / D 上一条 / 下一条 · 空格 播放 / 暂停 · < > 调播放速度 · Esc 关闭大图'];
function toggleHelp() {
  const old = $('.helppop');
  if (old) return old.remove();
  const rows = [...(HELP[route().page] || HELP.review), KEYS];
  const pop = el(`<div class="pop helppop"><dl>${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl></div>`);
  pop.onclick = ev => ev.stopPropagation();
  $('.top').append(pop);
}
const qs = o => Object.entries(o).map(([k, v]) => k + '=' + encodeURIComponent(v)).join('&');
const frameUrl = (id, cam, ep, f) => `/api/frame?${qs({id, cam, ep, f: Math.max(0, Math.round(f))})}`;

// ---------- route ----------
const G = {ds: [], by: {}, git: null, cleanup: [], rate: 1};
// one playback speed for every video on every page, remembered; keys < > (or , .) step it
function setRate(r) {
  G.rate = r; LS.set('rate', r);
  $('#rate').value = r;
  for (const p of players) p.setRate(r);
  document.dispatchEvent(new Event('globalrate'));
  status(`播放速度 ${r}×`);
}
function route() {
  const [page, q] = (location.hash.slice(1) || 'review').split('?');
  return {page, q: Object.fromEntries(new URLSearchParams(q || ''))};
}
function setQuery(q) {
  const {page} = route();
  history.replaceState(null, '', '#' + page + (Object.keys(q).length ? '?' + new URLSearchParams(q) : ''));
}

// ---------- dataset picker ----------
function dsLabel(d) {
  if (!d) return '';
  const rev = d.revision ? 'HF ' + d.revision.slice(0, 8) : d.built ? `本地构建 ${d.built.started} · git ${d.built.git.commit.slice(0, 8)}` : '本地（无 HF 记录）';
  return `${d.id} · ${d.episodes} 条 · ${d.dims} 维 · ${rev}${d.building ? ' · 构建中' : ''}`;
}
function showInfo(ids, extra = '') {
  const g = G.git ? `代码 git ${G.git.commit.slice(0, 8)}${G.git.dirty ? '（有未提交修改）' : ''}` : '';
  $('#info').textContent = [extra || (ids.length === 1 ? dsLabel(G.by[ids[0]]) : ''), g].filter(Boolean).join(' · ');
}
// mode 'single' | 'multi' | null; filter(d) limits the list; onchange(ids)
// onchange(ids, true): the change came from the picker itself, so the caller must not rebuild it (that would close the list)
function picker(mode, ids, filter, onchange, max = Infinity) {
  const box = $('#picker');
  box.innerHTML = '';
  if (!mode) return;
  const btn = el('<button></button>');
  // the button has a fixed width (index.html .picker): long selections are cut with …, the full list is its tooltip
  const label = () => { btn.textContent = ids.length ? (mode === 'single' ? '数据集：' : `数据集（${ids.length}）：`) + ids.join('、') : '选择数据集…'; btn.title = ids.join('\n'); showInfo(ids); };
  label();
  box.append(btn);
  btn.onclick = ev => {
    ev.stopPropagation();
    if ($('.pop', box)) return $('.pop', box).remove();
    const pop = el('<div class="pop"><input placeholder="搜索数据集名"><div class="list"></div></div>');
    box.append(pop);
    const over = pop.getBoundingClientRect().right - (innerWidth - 8);  // keep it inside a narrow window
    if (over > 0) pop.style.left = -over + 'px';
    const draw = () => {
      const s = $('input', pop).value.toLowerCase(), list = G.ds.filter(filter).filter(d => d.id.toLowerCase().includes(s));
      const row = d => `<label class="row"><input type="${mode === 'single' ? 'radio' : 'checkbox'}" name="pk" value="${esc(d.id)}" ${ids.includes(d.id) ? 'checked' : ''}>
        <span>${esc(d.id)}</span><span class="mute">${d.episodes} 条 · ${d.dims} 维 · ${d.revision ? d.revision.slice(0, 8) : '本地'}${d.building ? ' · <b class="err">构建中</b>' : ''}</span></label>`;
      const demo = list.filter(d => !d.eval), evl = list.filter(d => d.eval);
      $('.list', pop).innerHTML = (demo.length ? '<h4>训练 / 示范数据集</h4>' + demo.map(row).join('') : '') +
        (evl.length ? '<h4>评测数据集</h4>' + evl.map(row).join('') : '');
    };
    draw();
    $('input', pop).oninput = draw;
    $('input', pop).focus();
    pop.onclick = ev => ev.stopPropagation();
    pop.onchange = ev => {
      if (ev.target.name !== 'pk') return;
      const v = ev.target.value;
      if (mode === 'single') { ids = [v]; pop.remove(); }
      else if (ev.target.checked && ids.length >= max) { ev.target.checked = false; return status(`最多 ${max} 个数据集，先取消一个`, 1); }
      else ids = ev.target.checked ? [...ids, v] : ids.filter(x => x !== v);
      label(); onchange(ids, true);
    };
  };
}
document.addEventListener('click', () => $$('.pop').forEach(p => p.remove()));

// ---------- player: the dataset's own mp4s, seeked to the episode; no transcoding ----------
// A server-decoded still sits under each video and the video only shows once it has seeked, so mounting,
// switching episodes or looping never flashes black.
const players = new Set();
class Player {
  constructor(box, o) {
    Object.assign(this, {loop: true, range: null, onframe: null}, o, {rate: G.rate});
    this.f = Math.max(0, Math.min(o.n - 1, Math.round(o.start || 0)));
    this.cams = (o.cams || Object.keys(o.video)).filter(c => o.video[c]);
    this.box = box; this.mounted = false; this.playing = false;
    box.classList.add('player');
    box.innerHTML = this.cams.map((c, i) => `<div class="cam ${i ? 'small' : 'main'}"><img alt="" src="${frameUrl(o.id, c, o.ep, this.f)}"><video muted playsinline preload="none"></video></div>`).join('');
    this.vs = $$('video', box); this.imgs = $$('img', box);
    if (this.cams.length === 1) box.style.gridTemplateColumns = '1fr';
    box.onclick = () => this.toggle();
    players.add(this);
  }
  t0(i) { return this.video[this.cams[i]].t0; }
  at(i, f) { return this.t0(i) + (f + 0.3) / FPS; }
  mount() {
    if (this.mounted) return;
    this.mounted = true;
    this.vs.forEach((v, i) => {
      v.preload = 'auto';
      v.onloadedmetadata = () => { v.defaultPlaybackRate = v.playbackRate = this.rate; v.currentTime = this.at(i, this.f); };
      v.onseeked = () => v.classList.add('ready');
      v.src = this.video[this.cams[i]].url;
    });
  }
  unmount() {
    if (!this.mounted) return;
    this.mounted = false; this.playing = false;
    this.vs.forEach((v, i) => {
      v.pause(); v.onloadedmetadata = v.onseeked = null;
      this.imgs[i].src = frameUrl(this.id, this.cams[i], this.ep, this.f);  // the still under it shows the same frame
      v.classList.remove('ready'); v.removeAttribute('src'); v.load();
    });
  }
  destroy() { this.unmount(); players.delete(this); }
  seek(f) {
    this.f = Math.max(0, Math.min(this.n - 1, Math.round(f)));
    if (this.mounted) this.vs.forEach((v, i) => { if (v.readyState >= 1) v.currentTime = this.at(i, this.f); });
    this.onframe && this.onframe(this.f);
  }
  play() {
    this.mount(); this.playing = true; this.ended = false;
    const [lo, hi] = this.range || [0, this.n];
    if (this.f >= hi - 1 || this.f < lo) this.seek(lo);
    this.vs.forEach(v => { v.defaultPlaybackRate = v.playbackRate = this.rate; v.play().catch(() => {}); });
  }
  pause() { this.playing = false; this.vs.forEach(v => v.pause()); }
  toggle() { this.playing ? this.pause() : this.play(); }
  setRate(r) { this.rate = r; this.vs.forEach(v => { v.defaultPlaybackRate = v.playbackRate = r; }); }
  step() {
    const v = this.vs[0];
    if (!this.mounted || v.readyState < 1 || v.seeking) return;
    let f = Math.floor((v.currentTime - this.t0(0)) * FPS + 1e-3);
    if (this.playing) {
      const [lo, hi] = this.range || [0, this.n];
      if (f >= hi - 1 || f < lo - 3) {
        if (this.loop) { this.seek(lo); return; }
        this.pause(); this.ended = true;
      }
      for (let i = 1; i < this.vs.length; i++) {  // the wrist cameras follow the head camera
        const w = this.vs[i];
        if (w.readyState < 1 || w.seeking) continue;
        if (Math.abs((w.currentTime - this.t0(i)) * FPS - f) > 4) w.currentTime = this.at(i, f);
        if (w.paused && this.playing) w.play().catch(() => {});
      }
    }
    f = Math.max(0, Math.min(this.n - 1, f));
    if (f !== this.f) { this.f = f; this.onframe && this.onframe(f); }
  }
}
(function tick() { for (const p of players) p.step(); requestAnimationFrame(tick); })();

// ---------- joint curves: follower state (solid) vs leader command (dashed) of one arm, one lane per joint ----------
const curveCache = new Map();
const getCurves = (id, ep) => {
  const k = id + '|' + ep;
  if (!curveCache.has(k)) curveCache.set(k, api(`/api/curves?${qs({id, ep})}`));
  return curveCache.get(k);
};
const stageCache = new Map();
const getStages = (id, ep, rule) => {
  const k = [id, ep, rule].join('|');
  if (!stageCache.has(k)) stageCache.set(k, api(`/api/stages?${qs({id, ep, rule})}`));
  return stageCache.get(k);
};
const LANE_COLORS = ['#2a78d6', '#1baf7a', '#eb6834', '#9b59b6', '#c0392b', '#7a6a00'];
// curves fold one by one (button on each) or all at once (toolbar button); the all-at-once state is remembered
const allCurves = new Set();
function foldAll(v) { LS.set('fold', v); allCurves.forEach(c => c.fold(v)); }
function foldAllButton() {
  const b = el('<button title="折叠 / 展开所有关节曲线"></button>');
  const label = () => { b.textContent = LS.get('fold', false) ? '展开全部曲线' : '折叠全部曲线'; };
  b.onclick = () => { foldAll(!LS.get('fold', false)); label(); };
  label();
  return b;
}
class Curves {
  constructor(box, o) {
    Object.assign(this, {marks: {}, onseek: null}, o);
    this.arm = o.arm === 'R' ? 'R' : 'L';
    this.box = box;
    box.classList.add('curves');
    box.innerHTML = '<canvas></canvas><div class="ph"></div><span class="chd"><button class="armsw" title="切换显示的手臂"></button><button class="foldsw" title="折叠 / 展开这条的关节曲线"></button></span>';
    this.cv = $('canvas', box); this.ph = $('.ph', box);
    $('.armsw', box).onclick = ev => { ev.stopPropagation(); this.arm = this.arm === 'L' ? 'R' : 'L'; this.draw(); };
    $('.foldsw', box).onclick = ev => { ev.stopPropagation(); this.fold(!this.folded); };
    this.fold(o.folded ?? LS.get('fold', false));
    allCurves.add(this);
    let drag = false;
    const at = ev => { const r = this.cv.getBoundingClientRect(); return Math.round((ev.clientX - r.left) / r.width * this.n); };
    this.cv.onpointerdown = ev => {
      const k = this.handleAt(ev);
      drag = k ? {k} : true; this.cv.setPointerCapture(ev.pointerId); this.onseek && this.onseek(k ? this.stages.segs[k][0] : at(ev));
    };
    this.cv.onpointermove = ev => {
      if (drag && drag.k) {   // move the boundary between stage run k-1 and k, inside both runs
        const sg = this.stages.segs, k = drag.k, f = Math.max(sg[k - 1][0] + 1, Math.min(sg[k][1] - 1, at(ev)));
        sg[k - 1][1] = sg[k][0] = drag.f = f; this.draw(); this.onseek && this.onseek(f);
      } else if (drag && this.onseek) this.onseek(at(ev));
      const f = at(ev), s = this.stages && this.stages.segs.find(([a, b]) => f >= a && f < b), k = this.handleAt(ev);
      this.cv.style.cursor = k ? 'ew-resize' : '';
      this.cv.title = k ? `拖动改 ${this.stages.names[this.stages.segs[k][2]]} 的起点，双击恢复自动` : s ? `${this.stages.names[s[2]]} ${sec(s[0])}–${sec(s[1])} 秒` : '';
    };
    this.cv.onpointerup = () => {
      if (drag && drag.k && drag.f != null) this.saveStage(this.stages.segs[drag.k][2], drag.f);
      drag = false;
    };
    this.cv.ondblclick = ev => { const k = this.handleAt(ev); if (k) this.saveStage(this.stages.segs[k][2], null); };
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(box);
    getCurves(o.id, o.ep).then(d => { this.data = d; this.draw(); }).catch(e => { box.title = e.message; });
    this.loadStages();
  }
  handleAt(ev) {  // index of the stage run whose start boundary is under the pointer (stage band, edit mode), else 0
    if (!G.stageEdit || !this.stages || !this.stages.editable) return 0;
    const r = this.cv.getBoundingClientRect();
    if (ev.clientY - r.top > 16) return 0;
    const x = ev.clientX - r.left, sg = this.stages.segs;
    let best = 0;
    for (let k = 1; k < sg.length; k++) if (Math.abs(sg[k][0] / this.n * r.width - x) < 7 && (!best || Math.abs(sg[k][0] / this.n * r.width - x) < Math.abs(sg[best][0] / this.n * r.width - x))) best = k;
    return best;
  }
  saveStage(g, start) {  // hand-set start of stage g (null = back to the rule), saved in examples/xlerobot/stage_edits.json
    const name = this.stages.names[g], k = [this.id, this.ep, 'fine9'].join('|');
    api('/api/stage_edit', {id: this.id, ep: this.ep, stage: name, start}).then(d => {
      stageCache.set(k, Promise.resolve(d));
      allCurves.forEach(c => { if (c.id === this.id && c.ep === this.ep && G.stage === 'fine9') { c.stages = d; c.draw(); } });
      status(start == null ? `${this.id} ep${this.ep} ${name} 起点恢复自动` : `${this.id} ep${this.ep} ${name} 起点 = 第 ${start} 帧（${sec(start)} 秒），已保存`);
    }).catch(e => { status('保存阶段失败：' + e.message, 1); this.loadStages(); });
  }
  loadStages() {  // band of auto stage labels above the lanes, rule from the top-bar select (G.stage, '' = off)
    const rule = G.stage;
    this.stages = null;
    if (!rule) return this.draw();
    getStages(this.id, this.ep, rule).then(d => { if (G.stage === rule) { this.stages = d; this.draw(); } })
      .catch(e => status('阶段标签：' + e.message, 1));
  }
  fold(v) {
    this.folded = v;
    this.box.classList.toggle('folded', v);
    $('.foldsw', this.box).textContent = (v ? '▸' : '▾') + ' 关节曲线';
    if (!v) this.draw();
  }
  draw() {
    if (this.folded) return;
    const W = this.box.clientWidth, LH = 26, SB = this.stages ? 16 : 0, H = SB + 6 * LH + 2, dpr = devicePixelRatio || 1;
    if (!W) return;
    $('.armsw', this.box).textContent = this.arm === 'L' ? '左臂 ⇄' : '右臂 ⇄';
    this.cv.width = W * dpr; this.cv.height = H * dpr; this.cv.style.height = H + 'px';
    const c = this.cv.getContext('2d'), n = this.n, x = f => f / n * W, m = this.marks;
    c.scale(dpr, dpr);
    const css = getComputedStyle(document.body);
    c.fillStyle = css.getPropertyValue('--soft'); c.fillRect(0, 0, W, H);
    const shade = (a, b, col) => { c.fillStyle = col; c.fillRect(x(a), 0, x(b) - x(a), H); };
    if (m.keep) { shade(0, m.keep[0], '#8884'); shade(m.keep[1], n, '#8884'); }
    (m.cuts || []).forEach(([a, b]) => shade(a, b, '#8886'));
    (m.pauses || []).forEach(([a, b]) => shade(a, b, '#eda10040'));
    c.lineWidth = 1.5;
    (m.snaps || []).forEach(([t]) => { c.strokeStyle = '#e34948'; c.beginPath(); c.moveTo(x(t), 0); c.lineTo(x(t), H); c.stroke(); });
    if (m.fail != null) { c.strokeStyle = '#e34948'; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(x(m.fail), 0); c.lineTo(x(m.fail), H); c.stroke(); c.setLineDash([]); }
    const ink0 = css.getPropertyValue('--ink');
    if (this.stages) {
      c.font = '10px system-ui'; c.textBaseline = 'middle';
      for (const [a, b, g] of this.stages.segs) {
        c.fillStyle = css.getPropertyValue(`--s${g % 10 + 1}`); c.fillRect(x(a), 0, x(b) - x(a), SB - 2);
        const name = this.stages.names[g];
        if (c.measureText(name).width + 4 < x(b) - x(a)) { c.fillStyle = '#fff'; c.fillText(name, x(a) + 4, (SB - 2) / 2); }
      }
      if (G.stageEdit && this.stages.editable) {  // boundary handles; hand-set starts orange, with the rule's start as a dashed line
        const ed = this.stages.edits || {}, auto = Object.fromEntries((this.stages.auto || []).map(([a, , g]) => [g, a]).reverse());
        this.stages.segs.slice(1).forEach(([a, , g]) => {
          const set = this.stages.names[g] in ed;
          if (set && auto[g] != null && auto[g] !== a) { c.strokeStyle = '#f80'; c.setLineDash([2, 2]); c.beginPath(); c.moveTo(x(auto[g]), 0); c.lineTo(x(auto[g]), H); c.stroke(); c.setLineDash([]); }
          c.fillStyle = set ? '#f80' : ink0; c.fillRect(x(a) - 2, 0, 4, SB - 2);
        });
      }
      c.textBaseline = 'alphabetic';
    }
    if (!this.data) return;
    const base = this.arm === 'L' ? 0 : 6, ink = css.getPropertyValue('--ink'), mute = css.getPropertyValue('--mute');
    for (let k = 0; k < 6; k++) {
      const j = base + k, top = SB + k * LH + 1, s = this.data.state.map(r => r[j]), a = this.data.action.map(r => r[j]);
      let lo = Math.min(...s, ...a), hi = Math.max(...s, ...a);
      if (hi - lo < 2) { lo -= 1; hi += 1; }
      const y = v => top + LH - 3 - (v - lo) / (hi - lo) * (LH - 6);
      c.strokeStyle = '#8883'; c.lineWidth = 1; c.beginPath(); c.moveTo(0, top + LH - .5); c.lineTo(W, top + LH - .5); c.stroke();
      const line = (arr, dash, col, w) => {
        c.strokeStyle = col; c.lineWidth = w; c.setLineDash(dash); c.beginPath();
        arr.forEach((v, f) => f ? c.lineTo(x(f), y(v)) : c.moveTo(x(f), y(v))); c.stroke(); c.setLineDash([]);
      };
      line(a, [3, 2], mute, 1);
      line(s, [], LANE_COLORS[k], 1.4);
      c.fillStyle = ink; c.font = '10px system-ui'; c.fillText(`${NAMES[j]} ${Math.round(lo)}–${Math.round(hi)}`, 3, top + 10);
    }
  }
  setFrame(f) { this.ph.style.left = (100 * f / this.n) + '%'; }
  destroy() { this.ro.disconnect(); allCurves.delete(this); }
}

// ---------- labels (review / note / tags, saved in examples/xlerobot/dataset_labels.json) ----------
function labeler(box, id, ep, label, onchange) {
  label = {...(label || {})};
  const tags = new Set(label.tags || []);
  const all = [...new Set([...TAGS, ...tags])];
  const tagBtn = t => `<button class="tag${tags.has(t) ? ' on' : ''}" data-t="${esc(t)}">${esc(t)}</button>`;
  // tags typed in by hand get a hover x that deletes them (the built-in ones stay)
  box.innerHTML = `${all.map(t => TAGS.includes(t) ? tagBtn(t) : `<span class="tagw">${tagBtn(t)}<i class="tagx" data-x="${esc(t)}" title="删掉这个标签">×</i></span>`).join('')}
    <input class="newtag" placeholder="+标签" size="6"><input data-note placeholder="备注" value="${esc(label.note)}">`;
  const save = patch => api('/api/label', {id, ep, patch}).then(l => { label = l; status(`已保存标注 ${id} ep${ep}`); onchange && onchange(l); })
    .catch(e => status('保存失败：' + e.message, 1));
  box.onclick = ev => {
    const x = ev.target.dataset.x;
    if (x) { tags.delete(x); ev.target.parentElement.remove(); save({tags: [...tags]}); return; }
    const b = ev.target.closest('button');
    if (!b) return;
    const t = b.dataset.t;
    if (!t) return;
    tags.has(t) ? tags.delete(t) : tags.add(t);
    b.classList.toggle('on', tags.has(t));
    save({tags: [...tags]});
  };
  $('.newtag', box).onkeydown = ev => {
    const t = ev.target.value.trim();
    if (ev.key !== 'Enter' || !t) return;
    tags.add(t); save({tags: [...tags]});
    labeler(box, id, ep, {...label, tags: [...tags]}, onchange);
  };
  let tm;
  $('[data-note]', box).oninput = ev => { clearTimeout(tm); tm = setTimeout(() => save({note: ev.target.value}), 500); };
}
const MANUAL_ZH = {standing: '人工：开头立着', basket: '人工：放进框里', ok: '起止画面已看'};
const tagChips = l => (l && l.force ? `<span class="chip ${l.force === 'drop' ? 'bad' : 'ok'}">强制${l.force === 'drop' ? '去掉' : '保留'}</span>` : '') +
  (l && l.manual ? `<span class="chip ${l.manual === 'ok' ? '' : 'bad'}">${MANUAL_ZH[l.manual] || esc(l.manual)}</span>` : '') +
  ((l && l.tags) || []).map(t => `<span class="chip">${esc(t)}</span>`).join('');

// Failure stage of a failed eval trial without typing: buttons 1-9 (or keys 1-9; 0 = back to the rule) write "<stage>失败" at the
// start of the note, replacing an earlier "<stage>失败" in it; the rest of the note stays. Scoring reads the note (eval-scoring).
function failPick(dlg, e, onsaved) {
  const names = e.failNames, note = () => (e.label && e.label.note) || '';
  const strip = n => names.reduce((s, nm) => s.replace(new RegExp(nm + '失败[，,、；; ]*', 'gi'), ''), n).trim();
  const cur = () => { const n = note().toUpperCase(); return names.reduce((b, nm, g) => n.includes(nm.toUpperCase() + '失败') && (b < 0 || nm.length > names[b].length) ? g : b, -1); };
  const box = el('<div class="failpick" style="display:flex;gap:4px;flex-wrap:wrap;align-items:center;margin-top:6px"></div>');
  $('.labeler', dlg).before(box);
  const draw = () => {
    const c = cur();
    box.innerHTML = `<span class="mute" title="按钮或数字键 1–9 设失败阶段，写进备注开头；0 = 清掉，按规则">失败阶段</span>` +
      names.map((nm, g) => `<button class="tag${g === c ? ' on' : ''}" data-g="${g}" title="键 ${g + 1}">${stageSw(g, nm)}</button>`).join('') +
      `<button class="tag" data-g="-1" title="键 0：去掉备注里的失败阶段，按规则">按规则</button>`;
  };
  box.onclick = ev => {
    const b = ev.target.closest('button');
    if (!b) return;
    const g = +b.dataset.g, rest = strip(note()), n = g < 0 ? rest : names[g] + '失败' + (rest ? '，' + rest : '');
    api('/api/label', {id: e.id, ep: e.ep, patch: {note: n}}).then(l => { e.label = l; draw(); status(`已保存失败阶段 ${e.id} ep${e.ep}：${g < 0 ? '按规则' : names[g]}`); onsaved(l); })
      .catch(err => status('保存失败：' + err.message, 1));
  };
  draw();
}
// ---------- episode modal (batch / quality / eval) ----------
// list = [{id, ep, n, video, arm, label, fail?, title}]; A/D moves inside the list
function openModal(list, k, start) {
  const dlg = $('#modal');
  let p, cv;
  const show = (k, start) => {
    p && p.destroy(); cv && cv.destroy();
    const e = list[k];
    dlg.innerHTML = `<header style="display:flex;gap:10px;align-items:center;margin-bottom:6px;flex-wrap:wrap"><b>${esc(e.id)} ep${e.ep}</b><span>${e.title || ''}</span>
      <span class="mute">${k + 1}/${list.length}</span><button style="margin-left:auto" class="x">关闭</button></header>
      <div class="pl"></div><div class="cv"></div><div class="labeler"></div>`;
    p = new Player($('.pl', dlg), {...e, start: start ?? e.start ?? 0});
    cv = new Curves($('.cv', dlg), {id: e.id, ep: e.ep, n: e.n, arm: e.arm, marks: e.marks || (e.fail != null ? {fail: e.fail} : {}),
                                    onseek: f => { p.pause(); p.seek(f); }});
    p.onframe = f => cv.setFrame(f);
    cv.setFrame(p.f);
    const relabel = l => { e.label = l; e.onlabel && e.onlabel(l); };
    labeler($('.labeler', dlg), e.id, e.ep, e.label, relabel);
    if (e.failNames && !e.success) failPick(dlg, e, l => { relabel(l); labeler($('.labeler', dlg), e.id, e.ep, l, relabel); });
    $('.x', dlg).onclick = () => dlg.close();
    p.play();
    dlg.k = k;
    dlg.cur = e;  // the item shown (the eval page updates its title in place after a rescore)
  };
  dlg.onkeydown = ev => {
    if (ev.target.tagName === 'INPUT') return;
    if ('dD'.includes(ev.key)) { ev.preventDefault(); if (dlg.k < list.length - 1) show(dlg.k + 1); }
    else if ('aA'.includes(ev.key)) { ev.preventDefault(); if (dlg.k > 0) show(dlg.k - 1); }
    else if (ev.key === ' ') { ev.preventDefault(); p.toggle(); }
    else if (/^[0-9]$/.test(ev.key) && $('.failpick', dlg)) { ev.preventDefault(); $(`.failpick [data-g="${ev.key === '0' ? -1 : +ev.key - 1}"]`, dlg)?.click(); }
  };
  dlg.onclose = () => { p && p.destroy(); cv && cv.destroy(); dlg.innerHTML = ''; dlg.dispatchEvent(new Event('closed')); };
  show(k, start);
  if (!dlg.open) dlg.showModal();
}

// =====================================================================================================
// page 1: review any dataset (labels only); raw recordings also have a trim mode (T): a spec named after the dataset
// it builds, timeline editor, rule parameters, rebuild. A spec whose dataset is built is read-only (save as a new name).
// =====================================================================================================
async function pageReview(q, view, tools) {
  const navId = G.nav;  // the page visit this run belongs to: a slower load must not write into a later page
  picker(null);
  const specs = await api('/api/specs');
  const ROLE = {raw: '原始录制', built: '生成的数据集', eval: '评测'};
  const dsId = G.by[q.ds] ? q.ds : G.by[LS.get('review_ds')] ? LS.get('review_ds') : 'v2-handover2';
  const raw = G.by[dsId] && G.by[dsId].role === 'raw';
  const mine = specs.filter(s => s.sources.includes(dsId));
  const trim = raw && q.mode === 'trim';
  const spec = trim ? (mine.find(s => s.name === q.spec) || mine[0] || {}).name : null;
  const specInfo = specs.find(s => s.name === spec);
  const ro = !trim || !spec || !!(specInfo && specInfo.built);
  const rule = {reset_tol: +(q.tol ?? 10), to_target: false, snap_rule: false};
  const nav = o => { location.hash = '#review?' + new URLSearchParams({ds: dsId, ...(trim ? {mode: 'trim'} : {}), ...(spec ? {spec} : {}), ...o}); };
  LS.set('review_ds', dsId);
  tools.innerHTML = `
    <label>数据集 <select id="ds">${Object.entries(ROLE).map(([r, t]) => `<optgroup label="${t}">${G.ds.filter(d => d.role === r && !d.building)
      .map(d => `<option ${d.id === dsId ? 'selected' : ''}>${esc(d.id)}</option>`).join('')}</optgroup>`).join('')}</select></label>
    <button id="trim" class="${trim ? 'on' : ''}" ${raw ? '' : 'disabled'} title="${raw ? '裁剪这个原始录制（T）' : '只有原始录制能裁剪'}">${trim ? '退出裁剪' : '裁剪'}（T）</button>
    ${trim ? `<label>生成 <select id="spec">${mine.map(s => `<option value="${esc(s.name)}" ${s.name === spec ? 'selected' : ''}>${esc(s.name.replace(/\.json$/, ''))}（${s.built ? '已构建 · 只读' : '草稿'}）</option>`).join('')}</select></label>
    <button id="newspec" title="新建一份草稿 spec，名字 = 要生成的数据集">新建…</button>${spec ? '<button id="saveas" title="复制成一份新的草稿">另存为…</button>' : ''}
    ${ro ? '' : `<label title="尾部：从每个关节都保持在最终姿态这么多以内的第一帧结束（v6 = 10）">结尾容差 <input id="tol" type="number" step="1" min="1" style="width:56px" value="${rule.reset_tol}"></label>`}` : ''}
    <span style="border-left:1px solid var(--line);height:18px"></span>
    <label>来源 <select id="fsrc"><option value="">全部</option></select></label>
    <label>标签 <select id="ftag"><option value="">全部</option></select></label>
    <label><input type="checkbox" id="fsnap">只看有突变</label><label><input type="checkbox" id="fpause">只看有停顿</label>
    ${trim ? `<label><input type="checkbox" id="fedit">只看已修改</label><label><input type="checkbox" id="fdrop">隐藏整条不要</label>
    <label title="只循环播放保留的部分"><input type="checkbox" id="kloop">只播保留段</label>` : ''}
    <label title="质量分：0.4 平顺 + 0.3 用时 + 0.3 停顿，对比人工示教">排序 <select id="sort"><option value="q">质量分 高→低</option><option value="">原始顺序</option></select></label>
    <span id="count" class="mute"></span><span id="foldall"></span>
    ${trim && spec ? `<button id="exp">导出</button>${ro ? '' : '<button id="rebuild" class="on">构建数据集…</button>'}` : ''}
    <span class="legend"><span><i style="background:var(--cut)"></i>剪掉</span><span><i style="background:var(--kept)"></i>保留</span><span><i style="background:var(--snap)"></i>突变</span>
      <span><i style="background:var(--pause)"></i>停顿&gt;1秒</span><span><i style="border:1px solid var(--ink)"></i>规则范围</span>
      </span>`;
  if (trim && !spec) status('这个录制还没有 spec：点"新建…"', 1);
  else if (trim && spec && ro) status(`${spec} 已构建，只读`);
  $('#foldall').replaceWith(foldAllButton());
  $('#ds').onchange = () => { location.hash = '#review?' + new URLSearchParams({ds: $('#ds').value}); };
  $('#trim').onclick = () => { location.hash = '#review?' + new URLSearchParams({ds: dsId, ...(trim ? {} : {mode: 'trim'})}); };
  if (trim) $('#spec').onchange = () => nav({spec: $('#spec').value});
  if (!ro) $('#tol').onchange = () => { setQuery({ds: dsId, mode: 'trim', spec, tol: $('#tol').value}); refresh(); };
  // in-page dialog: prompt() does not exist in every browser (e.g. the Claude app pane)
  const nameDialog = (title, hint, def, url, body) => {
    const dlg = $('#modal');
    dlg.onkeydown = null; dlg.onclose = () => { dlg.innerHTML = ''; };
    dlg.innerHTML = `<h3 style="margin-top:0">${title}</h3><p class="mute">${hint}</p>
      <p><label>要生成的数据集名 wwqcleverghost/<input id="nsname" size="34" value="${esc(def)}"></label></p>
      <p><button class="on" id="go">确定</button> <button id="cancel">取消</button> <span id="nsmsg" class="err"></span></p>`;
    $('#cancel', dlg).onclick = () => dlg.close();
    $('#go', dlg).onclick = () => api(url, {...body, dst: $('#nsname', dlg).value.trim()})
      .then(r => { dlg.close(); nav({spec: r.name}); }).catch(e => { $('#nsmsg', dlg).textContent = e.message; });
    dlg.showModal();
  };
  if (trim) $('#newspec').onclick = () => nameDialog(`裁剪 ${esc(dsId)}：新建草稿 spec`,
    'spec 写成 examples/xlerobot/&lt;数据集名&gt;.json，名字就是构建出来的数据集名；构建之前都是草稿，可以随便改。', dsId.split('/')[0] + '-trimmed', '/api/spec/new', {id: dsId});
  if (trim && spec) $('#saveas').onclick = () => nameDialog(`把 ${esc(spec)} 另存为新的草稿`,
    '复制全部来源和剪切点，去掉"已构建"标记；原来那份不变。', spec.replace(/\.json$/, '') + '-2', '/api/spec/saveas', {spec});

  let D = [], cur = null, sel = null;
  const curRule = () => ({...rule, reset_tol: $('#tol') ? +$('#tol').value : rule.reset_tol});
  const ruleQ = () => spec ? qs({spec, reset_tol: curRule().reset_tol, to_target: 0, snap_rule: 0}) : qs({ds: dsId});
  const eff = d => d.edit.range ? {a: d.edit.range[0], b: d.edit.range[1], cuts: d.edit.cut.map(x => [...x]), drop: d.edit.drop}
    : {a: d.pfirst, b: d.pend, cuts: d.edit.cut.map(x => [...x]), drop: d.edit.drop || d.pdrop};
  const marks = d => ({keep: [d.w.a, d.w.b], cuts: d.w.cuts, pauses: d.pauses, snaps: d.snaps});
  // a range in the spec counts as an edit only where it differs from what the current rule gives
  // (a rebuild writes every episode's range into the spec)
  const edited = d => d.edit.range && (d.edit.range[0] !== d.pfirst || d.edit.range[1] !== d.pend);
  const loopRange = d => $('#kloop') && $('#kloop').checked && !d.w.drop ? [d.w.a, d.w.b] : null;

  // players / curves only while a card is near the screen (few decoders at a time); autoplay while visible
  const io = new IntersectionObserver(es => es.forEach(en => {
    const d = D[+en.target.dataset.i];
    if (!d) return;
    if (en.isIntersecting) {
      if (!d.p) {
        d.p = new Player($('.pl', d.c), {id: d.ds, ep: d.ep, n: d.n, video: d.video, start: d.w.a, range: loopRange(d)});
        d.p.onframe = f => { $('.bar .ph', d.c).style.left = (100 * f / d.n) + '%'; d.cv && d.cv.setFrame(f); };
      }
      if (!d.cv) d.cv = new Curves($('.cvbox', d.c), {id: d.ds, ep: d.ep, n: d.n, arm: d.arm, marks: marks(d), onseek: f => { d.p.pause(); d.p.seek(f); }});
      d.p.mount();
      if (d.visible && !d.held) d.p.play();
    } else if (d.p) d.p.unmount();
  }), {rootMargin: '700px 0px'});
  const vis = new IntersectionObserver(es => es.forEach(en => {
    const d = D[+en.target.dataset.i];
    if (!d) return;
    d.visible = en.isIntersecting;
    if (!d.p) return;
    if (d.visible && !d.held) d.p.play(); else d.p.pause();
  }), {threshold: 0.35});
  G.cleanup.push(() => { io.disconnect(); vis.disconnect(); D.forEach(d => { d.p && d.p.destroy(); d.cv && d.cv.destroy(); }); });

  async function render() {
    io.disconnect(); vis.disconnect(); D.forEach(d => { d.p && d.p.destroy(); d.cv && d.cv.destroy(); });
    view.innerHTML = state('loading');
    let R;
    try { R = await api('/api/review?' + ruleQ()); } catch (e) { if (navId === G.nav) view.innerHTML = errLine(e); return; }
    if (navId !== G.nav) return;  // the user went to another page while this loaded
    D = R.episodes;
    if ($('#sort').value === 'q') D.sort((x, y) => (y.q[0] ?? -1) - (x.q[0] ?? -1));
    D.forEach((d, i) => { d.i = i; d.w = eff(d); });
    showInfo([], R.sources.map(s => dsLabel(G.by[s.ds]) || s.ds).join('　'));
    if (trim && !spec) { view.innerHTML = ''; return; }
    $('#fsrc').innerHTML = '<option value="">全部</option>' + R.sources.map(s => `<option>${esc(s.ds)}</option>`).join('');
    view.innerHTML = '<div class="cards"></div>';
    const box = $('.cards', view);
    D.forEach(d => box.append(card(d)));
    counts(); filter();
    status(`${D.length} 条`);
  }
  async function refresh() {  // rule parameters changed: new proposals, same cards
    status('按新规则计算…');
    const R = await api('/api/review?' + ruleQ()).catch(e => status(e.message, 1));
    if (navId !== G.nav) return;
    if (!R) return;
    const key = r => `${r.ds}|${r.ep}|${r.seg}`, byKey = Object.fromEntries(R.episodes.map(r => [key(r), r]));
    D.forEach(d => { Object.assign(d, byKey[key(d)], {i: d.i}); d.w = eff(d); draw(d); });
    counts(); filter(); status('已按新规则更新（手动改过的条目不变）');
  }

  function card(d) {
    const sn = d.snaps.map(([t, j, v]) => `${sec(t)}秒 ${NAMES[j]} 跳 ${v}`).join('；') || '无';
    const pa = d.pauses.map(([a, b]) => `${sec(a)}–${sec(b)}秒`).join('；') || '无';
    const c = el(`<section class="card" data-i="${d.i}">
      <header><b>#${d.i}</b> ${esc(d.ds)} ep${d.ep}${d.seg != null ? ` 第 ${d.seg + 1} 段` : ''}<span title="平顺 ${f2(d.q[1])} · 用时 ${f2(d.q[2])} · 停顿 ${f2(d.q[3])}">质量 ${f2(d.q[0])}</span><span>原始 ${sec(d.n)} 秒</span><span class="sel"></span><span class="edited"></span><span class="chips"></span></header>
      <div class="bar"><div class="ph"></div></div><div class="cvbox"></div>
      <p class="meta">${facts([['突变', sn], ['停顿 > 1 秒', pa]])}</p>
      <div class="row"><div class="pl"></div><div class="strip"></div></div>
      <footer>${ro ? '' : `<button class="drop">${d.seg != null ? '这段不要' : '整条不要'}</button>${d.seg != null ? '' : '<button class="addcut">加剪切段</button>'}<button class="reset" title="回到 spec 的原始版本 + 当前规则">恢复初始</button>`}<span class="lab labeler"></span></footer></section>`);
    d.c = c;
    const stills = trim ? [[Math.max(d.first - 15, 0), '剪掉部分（起点前 0.5 秒）'], [d.first, '保留起点'], [d.end - 1, '保留终点'], [Math.min(d.end + 14, d.n - 1), '剪掉部分（终点后 0.5 秒）']]
      : [[0, '第一帧'], [d.n - 1, '最后一帧']];
    d.snaps.forEach(([t], k) => stills.push([t - 2, `突变${k + 1}之前`], [t + 1, `突变${k + 1}之后`]));
    $('.strip', c).innerHTML = stills.map(([f, t]) => `<figure data-f="${f}"><img loading="lazy" src="${frameUrl(d.ds, Object.keys(d.video)[0], d.ep, f)}"><figcaption>${t} · ${sec(f)}s</figcaption></figure>`).join('');
    $('.strip', c).onclick = ev => { const f = ev.target.closest('figure'); if (f && d.p) { d.p.pause(); d.p.seek(+f.dataset.f); } };
    labeler($('.lab', c), d.ds, d.seg != null ? `${d.ep}.${d.seg}` : d.ep, d.label, l => { d.label = l; head(d); counts(); });
    head(d); draw(d);
    c.addEventListener('pointerdown', () => setCur(d), true);
    bindBar(d);
    if (!ro) $('.drop', c).onclick = () => { d.w.drop = !d.w.drop; draw(d); save(d); };
    if (!ro && d.seg == null) $('.addcut', c).onclick = () => {
      const m = d.p ? d.p.f : Math.round((d.w.a + d.w.b) / 2);
      d.w.cuts.push([Math.max(m - 30, d.w.a), Math.min(m + 30, d.w.b)]); sel = {d, k: d.w.cuts.length - 1}; draw(d); save(d);
    };
    if (!ro) $('.reset', c).onclick = () => api('/api/review/edit', {spec, ds: d.ds, ep: d.ep, seg: d.seg, edit: null})
      .then(e => { d.edit = e; d.w = eff(d); draw(d); counts(); status(`已恢复 ${d.ds} ep${d.ep}`); }).catch(e => status(e.message, 1));
    io.observe(c); vis.observe(c);
    return c;
  }
  function head(d) { $('.chips', d.c).innerHTML = tagChips(d.label); }
  function draw(d) {
    const e = d.w, bar = $('.bar', d.c), ph = $('.ph', bar), pct = f => (100 * f / d.n) + '%';
    bar.querySelectorAll(':scope > :not(.ph)').forEach(x => x.remove());
    const add = (cls, l, w, ds = {}) => { const x = document.createElement('div'); x.className = cls; x.style.left = pct(l); if (w != null) x.style.width = pct(w); Object.assign(x.dataset, ds); bar.insertBefore(x, ph); return x; };
    add('seg', e.a, e.b - e.a);
    e.cuts.forEach(([s, t], k) => add('cutseg', s, t - s, {k}));
    if (trim) add('orig', d.first, d.end - d.first);
    d.pauses.forEach(([s, t]) => add('pause', s, t - s));
    d.snaps.forEach(([t]) => add('snap', t));
    if (!ro) {
      add('hd', e.a, null, {h: 'a'}); add('hd', e.b, null, {h: 'b'});
      e.cuts.forEach(([s, t], k) => { add('hd c', s, null, {h: 's', k}); add('hd c', t, null, {h: 't', k}); });
    }
    if (sel && sel.d === d) bar.querySelectorAll(`.cutseg[data-k="${sel.k}"]`).forEach(x => x.classList.add('selected'));
    const kept = e.b - e.a - e.cuts.reduce((s, [a, b]) => s + b - a, 0);
    $('.sel', d.c).textContent = !trim ? '' : e.drop ? '整条不要' : `保留 ${sec(e.a)}–${sec(e.b)} 秒（共 ${sec(kept)} 秒）` +
      (e.cuts.length ? '，中间剪掉 ' + e.cuts.map(([s, t]) => `${sec(s)}–${sec(t)}`).join('、') : '');
    $('.edited', d.c).textContent = edited(d) ? '已手动修改（和规则结果不同）' : d.edit.range ? '范围已固定在 spec 里' : '';
    d.c.classList.toggle('dropped', e.drop);
    if (d.p) d.p.range = loopRange(d);
    if (d.cv) { d.cv.marks = marks(d); d.cv.draw(); }
  }
  const saveT = {};
  function save(d) {
    clearTimeout(saveT[d.i]);
    saveT[d.i] = setTimeout(() => api('/api/review/edit', {spec, ds: d.ds, ep: d.ep, seg: d.seg, edit: d.w})
      .then(e => { d.edit = e; draw(d); counts(); status(`已保存到 ${spec}：${d.ds} ep${d.ep}`); })
      .catch(e => status('保存失败：' + e.message, 1)), 150);
  }
  function bindBar(d) {
    const bar = $('.bar', d.c);
    const frameAt = x => { const r = bar.getBoundingClientRect(); return Math.max(0, Math.min(d.n, Math.round((x - r.left) / r.width * d.n))); };
    const seek = f => { if (!d.p) return; d.p.pause(); d.p.seek(Math.min(f, d.n - 1)); };
    let drag = null;
    const select = k => { sel = {d, k}; $$('.cutseg.selected').forEach(x => x.classList.remove('selected')); bar.querySelectorAll(`.cutseg[data-k="${k}"]`).forEach(x => x.classList.add('selected')); };
    bar.onpointerdown = ev => {
      const h = ev.target.dataset.h;
      if (h) {
        drag = {h, k: +ev.target.dataset.k}; bar.setPointerCapture(ev.pointerId); ev.preventDefault();
        if (h === 's' || h === 't') select(drag.k);
        seek(h === 'a' ? d.w.a : h === 'b' ? d.w.b : d.w.cuts[drag.k][h === 's' ? 0 : 1]);
        return;
      }
      if (!ro && ev.target.classList.contains('cutseg')) return select(+ev.target.dataset.k);
      // anywhere else: hold = paused preview that follows the pointer, release = play on from there
      drag = {h: 'scrub'}; bar.setPointerCapture(ev.pointerId); ev.preventDefault();
      seek(frameAt(ev.clientX));
    };
    bar.onpointermove = ev => {
      if (!drag) return;
      if (drag.h === 'scrub') return seek(frameAt(ev.clientX));
      const e = d.w, f = frameAt(ev.clientX);
      if (drag.h === 'a') e.a = Math.min(f, e.b - 15); else if (drag.h === 'b') e.b = Math.max(f, e.a + 15);
      else { const cu = e.cuts[drag.k]; if (drag.h === 's') cu[0] = Math.min(f, cu[1] - 1); else cu[1] = Math.max(f, cu[0] + 1); }
      seek(drag.h === 'a' ? e.a : drag.h === 'b' ? e.b : f); draw(d);
    };
    bar.onpointerup = () => {
      if (!drag) return;
      const h = drag.h; drag = null;
      if (h === 'scrub') { if (d.p) { d.held = false; d.p.play(); } } else save(d);
    };
  }

  function counts() {
    const n = k => D.filter(k).length;
    $('#count').textContent = trim ? `${n(d => d.w.drop)} 整条不要 · ${n(edited)} 已修改 · 共 ${D.length} 条` : `共 ${D.length} 条`;
    const tc = {};
    D.forEach(d => (d.label.tags || []).forEach(t => tc[t] = (tc[t] || 0) + 1));
    const v = $('#ftag').value;
    $('#ftag').innerHTML = '<option value="">全部</option>' + Object.entries(tc).map(([t, k]) => `<option value="${esc(t)}" ${t === v ? 'selected' : ''}>${esc(t)}（${k}）</option>`).join('');
  }
  const shown = d => (!$('#fsrc').value || d.ds === $('#fsrc').value) && (!$('#ftag').value || (d.label.tags || []).includes($('#ftag').value)) &&
    (!$('#fsnap').checked || d.snaps.length) && (!$('#fpause').checked || d.pauses.length) && (!trim || ((!$('#fedit').checked || edited(d)) && (!$('#fdrop').checked || !d.w.drop)));
  function filter() { D.forEach(d => { d.c.style.display = shown(d) ? '' : 'none'; }); }
  ['#fsrc', '#ftag', '#fsnap', '#fpause', '#fedit', '#fdrop'].forEach(s => $(s) && ($(s).onchange = filter));
  if (trim) $('#kloop').onchange = () => D.forEach(d => d.p && (d.p.range = loopRange(d)));
  $('#sort').onchange = render;

  function setCur(d) { if (cur && cur !== d) cur.c.classList.remove('cur'); cur = d; d.c.classList.add('cur'); }
  const onKey = ev => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(ev.target.tagName) || $('#modal').open) return;
    const shownD = D.filter(d => d.c.style.display !== 'none');
    if (!cur || cur.c.style.display === 'none') { const c0 = shownD.find(d => d.c.getBoundingClientRect().bottom > 120); if (c0) setCur(c0); }
    if (!cur) return;
    if ((ev.key === 't' || ev.key === 'T') && raw) { ev.preventDefault(); $('#trim').click(); return; }
    if ('aAdD'.includes(ev.key) && ev.key.length === 1) {
      ev.preventDefault();
      const k = shownD.indexOf(cur), nx = shownD[Math.max(0, Math.min(shownD.length - 1, k + ('dD'.includes(ev.key) ? 1 : -1)))];
      if (nx) { setCur(nx); nx.c.scrollIntoView({block: 'start'}); }
    } else if (ev.key === ' ') {
      ev.preventDefault();
      if (cur.p) { cur.held = cur.p.playing; cur.p.toggle(); }
    } else if ((ev.key === '[' || ev.key === ']') && cur.p && !ro) {
      const f = cur.p.f, e = cur.w;
      if (ev.key === '[') e.a = Math.min(f, e.b - 15); else e.b = Math.max(f + 1, e.a + 15);
      draw(cur); save(cur); status(`${cur.ds} ep${cur.ep} ${ev.key === '[' ? '起点' : '终点'} = ${sec(ev.key === '[' ? e.a : e.b)} 秒`);
    } else if ((ev.key === 'Delete' || ev.key === 'Backspace') && sel && !ro) {
      ev.preventDefault();
      const d = sel.d; d.w.cuts.splice(sel.k, 1); sel = null; draw(d); save(d);
    }
  };
  document.addEventListener('keydown', onKey);
  G.cleanup.push(() => document.removeEventListener('keydown', onKey));

  if (trim && spec) $('#exp').onclick = () => {
    const out = D.map(d => ({i: d.i, src: d.ds, ep: d.ep, seg: d.seg, ...d.w, edited: !!edited(d), note: d.label.note || '', tags: d.label.tags || []}));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
    a.download = spec.replace('.json', '') + '_review.json'; a.click();
  };
  if (!ro) $('#rebuild').onclick = () => rebuildDialog(spec, curRule());
  await render();
  buildPanel();
}

async function rebuildDialog(spec, rule) {
  const R = await api('/api/review?' + qs({spec, reset_tol: rule.reset_tol, to_target: +rule.to_target, snap_rule: +rule.snap_rule}));
  const dlg = $('#modal');
  dlg.onkeydown = null; dlg.onclose = () => { dlg.innerHTML = ''; };
  dlg.innerHTML = `<h3 style="margin-top:0">按修改重建数据集</h3>
    <p>先把每条的精确保留范围写进 <code>examples/xlerobot/${esc(spec)}</code> 的 <code>range</code>（手动改过的不变，其余按当前规则：结尾容差 ${rule.reset_tol}、
    ${rule.to_target ? '用' : '不用'} --to_target、${rule.snap_rule ? '用' : '不用'}突变规则），再在后台（setsid）运行 <code>trim_stagnant_frames.py --spec</code>。
    目标名字相同的来源合并成一个数据集。</p>
    ${R.sources.map(s => `<p><label>${esc(s.repo)} → wwqcleverghost/<input data-repo="${esc(s.repo)}" value="${esc(s.dst || spec.replace(/\.json$/, ''))}" size="34"></label> <span class="ex"></span></p>`).join('')}
    <p><label><input type="checkbox" id="ow">目标已存在时覆盖（旧的改名为 &lt;名字&gt;.old_&lt;时间&gt;，不删除）</label>
    <label><input type="checkbox" id="arm">只保留 12 个手臂关节（--arm_only）</label></p>
    <p><button class="on" id="go">开始重建</button> <button id="cancel">取消</button> <span id="rbmsg"></span></p>`;
  const mark = () => $$('[data-repo]', dlg).forEach(i => { const d = G.by[i.value.trim()]; i.closest('p').querySelector('.ex').innerHTML = d ? `<span class="err">已存在${d.building ? '，正在构建' : ''}</span>` : ''; });
  $$('[data-repo]', dlg).forEach(i => i.oninput = mark); mark();
  $('#cancel', dlg).onclick = () => dlg.close();
  $('#go', dlg).onclick = () => {
    const dsts = Object.fromEntries($$('[data-repo]', dlg).map(i => [i.dataset.repo, i.value.trim()]));
    $('#rbmsg', dlg).textContent = '启动中…';
    api('/api/rebuild', {spec, rule, dsts, overwrite: $('#ow', dlg).checked, arm_only: $('#arm', dlg).checked})
      .then(jobs => { dlg.close(); status(`已开始重建 ${jobs.map(j => j.dst).join('、')}`); buildPanel(true); })
      .catch(e => { $('#rbmsg', dlg).innerHTML = `<span class="err">${esc(e.message)}</span>`; });
  };
  dlg.showModal();
}

function buildPanel(open) {
  let box = $('#builds');
  if (!box) {
    box = el('<div id="builds"><header><b>构建日志</b><span class="sum mute"></span><button style="margin-left:auto" class="tg">展开</button></header><div class="body" hidden><div class="jobs"></div><pre></pre></div></div>');
    document.body.append(box);
    $('header', box).onclick = () => { const b = $('.body', box); b.hidden = !b.hidden; $('.tg', box).textContent = b.hidden ? '展开' : '收起'; poll(); };
  }
  if (open) { $('.body', box).hidden = false; $('.tg', box).textContent = '收起'; }
  let pick = 0;
  async function poll() {
    clearTimeout(G.buildT);
    if (!document.body.contains(box)) return;
    const jobs = await api('/api/builds').catch(() => []);
    const st = j => j.running ? '运行中' : j.ok ? '完成' : '失败/中断';
    $('.sum', box).textContent = jobs.length ? `${jobs[0].dst}：${st(jobs[0])}` : '还没有用本页重建过';
    $('.jobs', box).innerHTML = jobs.map((j, k) => `<button data-k="${k}" class="${pick === k ? 'on' : ''}">${esc(j.dst)} · ${j.started} · ${st(j)}</button>`).join('');
    $$('.jobs button', box).forEach(b => b.onclick = ev => { ev.stopPropagation(); pick = +b.dataset.k; poll(); });
    const j = jobs[pick];
    $('pre', box).textContent = j ? `$ ${j.cmd}\n（git ${j.git.commit.slice(0, 8)}${j.git.dirty ? ' + 未提交修改' : ''}，日志 ${j.log}）\n\n` + j.tail.join('\n') : '';
    const pre = $('pre', box); pre.scrollTop = pre.scrollHeight;
    if (jobs.some(j => j.running)) G.buildT = setTimeout(poll, 2000);
  }
  poll();
}

// =====================================================================================================
// page 3: batch playback — many episodes from one or more datasets, as many columns as fit, one shared clock
// =====================================================================================================
async function pageBatch(q, view, tools) {
  let ids = (q.ds ? q.ds.split(',') : LS.get('batch_ds', ['v6-handover-curated'])).filter(i => G.by[i] && !G.by[i].building);
  // #batch?pick=1: an episode list handed over by the curate page (kept or dropped episodes of its current result)
  let pick = q.pick === '1' ? LS.get('batch_pick', null) : null;
  if (pick) ids = pick.ds.filter(i => G.by[i] && !G.by[i].building);
  picker('multi', ids, d => !d.building, v => { ids = v; pick = null; $('.pickbar') && $('.pickbar').remove(); LS.set('batch_ds', ids); setQuery({ds: ids.join(',')}); load(); });
  const cw = LS.get('batch_cw', 260);
  tools.innerHTML = `<button id="play" class="on">▶ 全部播放</button><button id="rst">⏮ 从头</button>
    <label>画面 <select id="cams"><option value="head">只看头部相机</option><option value="all">三路相机</option></select></label>
    <label>格子宽 <input id="cw" type="range" min="160" max="640" step="20" value="${cw}"></label>
    <label>每页 <select id="ps"><option selected>25</option><option>50</option><option>100</option></select></label>
    <span style="border-left:1px solid var(--line);height:18px"></span>
    <label>来源 <select id="fsrc"></select></label><label>标签 <select id="ftag"></select></label>
    <label>结果 <select id="fres"><option value="">全部</option><option value="1">成功</option><option value="0">失败</option></select></label>
    <label title="每条的质量分（report.py quality，基准 ${REF_NAME} 中位数）">质量分 <input id="qmin" type="number" step="0.05" min="0" max="1" style="width:58px" placeholder="≥"> – <input id="qmax" type="number" step="0.05" min="0" max="1" style="width:58px" placeholder="≤"></label>
    <span id="count" class="mute"></span>`;
  if (pick) {
    tools.prepend(el(`<span class="pickbar">${facts([['来自筛选'], ['预设', esc(pick.preset)], [pick.what, pick.eps.length + ' 条']])} <button id="back">返回训练集质量</button></span>`));
    $('#back').onclick = () => { location.hash = '#quality'; };
  }
  view.style.setProperty('--cw', cw + 'px');
  $('#cw').oninput = ev => { view.style.setProperty('--cw', ev.target.value + 'px'); LS.set('batch_cw', +ev.target.value); };
  let E = [], cells = [], page = 0;
  const clock = {playing: false, t: 0, t0: 0, rate: G.rate}, scores = {};
  async function load() {
    view.innerHTML = state(ids.length ? 'loading' : 'none');
    const res = await Promise.all(ids.map(id => api('/api/episodes?id=' + encodeURIComponent(id)).catch(e => ({id, error: e.message, episodes: []}))));
    E = res.flatMap(r => r.episodes.map(e => ({...e, id: r.id})));
    if (pick) {
      const info = Object.fromEntries(pick.eps.map(x => [x.ds + '|' + x.ep, x]));
      E = E.filter(e => info[e.id + '|' + e.ep]).map(e => ({...e, pick: info[e.id + '|' + e.ep]}));
    }
    $('#fsrc').innerHTML = '<option value="">全部</option>' + ids.map(i => `<option>${esc(i)}</option>`).join('');
    tagOptions();
    page = 0; clock.t = 0; draw();
    const errs = res.filter(r => r.error);
    status(errs.length ? errs.map(r => `${r.id}: ${r.error}`).join('；') : `${E.length} 条`, errs.length);
    ids.filter(i => !scores[i]).forEach(i => api('/api/quality?id=' + encodeURIComponent(i)).then(r => {
      scores[i] = Object.fromEntries(r.rows.map(x => [x.ep, x.q]));
      cells.forEach(c => c.e.id === i && caption(c));
      if ($('#qmin').value || $('#qmax').value) { page = 0; draw(); }
    }).catch(() => {}));
  }
  function tagOptions() {
    const tc = {}; E.forEach(e => (e.label.tags || []).forEach(t => tc[t] = (tc[t] || 0) + 1));
    const v = $('#ftag').value;
    $('#ftag').innerHTML = '<option value="">全部</option>' + Object.entries(tc).map(([t, k]) => `<option value="${esc(t)}" ${t === v ? 'selected' : ''}>${esc(t)}（${k}）</option>`).join('');
  }
  const qOf = e => scores[e.id] && scores[e.id][e.ep];
  const shown = () => E.filter(e => (!$('#fsrc').value || e.id === $('#fsrc').value) && (!$('#ftag').value || (e.label.tags || []).includes($('#ftag').value)) &&
    ($('#fres').value === '' || e.success === +$('#fres').value) &&
    (!$('#qmin').value || (qOf(e) ?? -1) >= +$('#qmin').value) && (!$('#qmax').value || (qOf(e) ?? 2) <= +$('#qmax').value));
  function caption(c) {
    const e = c.e, q = qOf(e);
    $('.cap', c.box).innerHTML = `<b>${esc(e.id)}</b> ep${e.ep}` + (e.success != null ? ` <span class="chip ${e.success ? 'ok' : 'bad'}">${e.success ? '成功' : '失败'}</span>` : '') +
      `<span class="mute">${sec(e.n)}s${q != null ? ' · 质量 ' + fx(q) : ''}</span>` + tagChips(e.label) + pickChip(e);
  }
  const pickChip = e => !e.pick ? '' : ` <span class="chip ${e.pick.kept ? 'ok' : 'bad'}" title="${esc(e.pick.why.join('；'))}">${e.pick.kept ? '保留' : '去掉'}</span>` +
    (e.pick.why.length ? `<span class="mute">${esc(e.pick.why.join('；'))}</span>` : '');
  function draw() {
    cells.forEach(c => c.p.destroy());
    const list = shown(), ps = +$('#ps').value, pages = Math.max(1, Math.ceil(list.length / ps));
    page = Math.min(page, pages - 1);
    const sl = list.slice(page * ps, page * ps + ps);
    $('#count').textContent = `显示 ${list.length} / ${E.length} 条`;
    view.innerHTML = `<div class="grps"></div><div class="pager"><button id="prev">上一页</button><span>${page + 1} / ${pages}</span><button id="next">下一页</button></div>`;
    $('#prev').onclick = () => { if (page > 0) { page--; draw(); } };
    $('#next').onclick = () => { if (page < pages - 1) { page++; draw(); } };
    // one block per dataset, so episodes of different datasets don't run together
    const grps = $('.grps', view), head = $('#cams').value === 'head';
    let grid, gid;
    cells = sl.map((e, k) => {
      if (e.id !== gid) {
        gid = e.id;
        const g = el(`<div class="dsgrp"><h4>${esc(e.id)} <span class="mute">${list.filter(x => x.id === e.id).length} 条</span></h4><div class="grid"></div></div>`);
        grps.append(g); grid = $('.grid', g);
      }
      const box = el('<div class="cell"><div class="cap"></div><div class="pl"></div></div>');
      grid.append(box);
      const c = {e, box, p: new Player($('.pl', box), {id: e.id, ep: e.ep, n: e.n, video: e.video, loop: false,
        start: Math.min(clock.t * FPS, e.n - 1), cams: head ? [Object.keys(e.video)[0]] : undefined})};
      c.p.box.onclick = togglePlay;
      $('.cap', box).onclick = () => {
        pause();
        openModal(list.map(x => ({...x, title: (x.success != null ? (x.success ? '<span class="chip ok">成功</span>' : '<span class="chip bad">失败</span>') : '') + pickChip(x),
                                  onlabel: l => { x.label = l; cells.forEach(caption); tagOptions(); }})), page * ps + k, c.p.f);
      };
      caption(c);
      c.p.mount();
      return c;
    });
    seekAll(clock.playing ? now() : clock.t);
    if (clock.playing) cells.forEach(c => c.p.play());
  }
  const now = () => clock.playing ? clock.t + (performance.now() - clock.t0) / 1000 * clock.rate : clock.t;
  function seekAll(t) { cells.forEach(c => { c.p.seek(Math.min(t * FPS, c.e.n - 1)); c.box.classList.toggle('endd', t * FPS >= c.e.n - 1); }); }
  function play() { clock.playing = true; clock.t0 = performance.now(); $('#play').textContent = '⏸ 全部暂停'; cells.forEach(c => { if (clock.t * FPS < c.e.n - 1) c.p.play(); }); }
  function pause() { clock.t = now(); clock.playing = false; $('#play').textContent = '▶ 全部播放'; cells.forEach(c => c.p.pause()); }
  function togglePlay() { clock.playing ? pause() : play(); }
  // one shared clock: every cell shows frame t * fps of its episode; finished episodes freeze on their last frame;
  // when the longest one is done all start again
  const syncT = setInterval(() => {
    if (!clock.playing || !cells.length) return;
    const f = now() * FPS;
    if (f > Math.max(...cells.map(c => c.e.n)) + 15) { clock.t = 0; clock.t0 = performance.now(); seekAll(0); cells.forEach(c => c.p.play()); return; }
    cells.forEach(c => {
      const end = f >= c.e.n - 1;
      c.box.classList.toggle('endd', end);
      if (end) { if (c.p.playing) { c.p.pause(); c.p.seek(c.e.n - 1); } return; }
      if (!c.p.playing) c.p.play();
      if (Math.abs(c.p.f - f) > 8 * clock.rate) c.p.seek(f);
    });
  }, 250);
  G.cleanup.push(() => { clearInterval(syncT); cells.forEach(c => c.p.destroy()); });
  $('#play').onclick = togglePlay;
  $('#rst').onclick = () => { clock.t = 0; clock.t0 = performance.now(); seekAll(0); if (clock.playing) cells.forEach(c => c.p.play()); };
  const onRate = () => { clock.t = now(); clock.t0 = performance.now(); clock.rate = G.rate; };
  document.addEventListener('globalrate', onRate);
  G.cleanup.push(() => document.removeEventListener('globalrate', onRate));
  ['#cams', '#ps', '#fsrc', '#ftag', '#fres', '#qmin', '#qmax'].forEach(s => $(s).onchange = () => { page = 0; draw(); });
  const onKey = ev => { if (ev.key === ' ' && !['INPUT', 'SELECT'].includes(ev.target.tagName) && !$('#modal').open) { ev.preventDefault(); togglePlay(); } };
  document.addEventListener('keydown', onKey);
  G.cleanup.push(() => document.removeEventListener('keydown', onKey));
  await load();
}


// =====================================================================================================
// shared bits of the two score pages
// =====================================================================================================
// categorical series colours in a fixed order; a dataset keeps its slot while it stays selected (colour follows the entity)
const SLOTS = 8;
function colorSlots(ids) {
  const old = LS.get('slots', {}), used = new Set(), out = {};
  ids.forEach(i => { if (old[i] != null && !used.has(old[i])) { out[i] = old[i]; used.add(old[i]); } });
  ids.forEach(i => { if (out[i] == null) { for (let k = 0; k < SLOTS; k++) if (!used.has(k)) { out[i] = k; used.add(k); break; } } });
  LS.set('slots', {...old, ...out});
  return out;
}
const sv = k => `var(--s${k + 1})`;
const ciBar = (v, w = 140) => !v || v[0] == null ? '–' :
  `<svg width="${w}" height="14" class="ci"><line x1="0" x2="${w}" y1="7" y2="7" class="ax"/><line x1="${w / 2}" x2="${w / 2}" y1="3" y2="11" class="ax"/>` +
  `<line x1="${v[1] * w}" x2="${v[2] * w}" y1="7" y2="7" class="w"/><circle cx="${v[0] * w}" cy="7" r="4" class="d"/></svg> ` +
  `<b>${fx(v[0])}</b> <span class="mute">[${fx(v[1])}–${fx(v[2])}]</span>`;
// hover texts: a title attribute or an SVG <title> moves to data-tip on first hover and shows in #tip (light, short, wraps)
// instead of the browser's own tooltip
document.addEventListener('mouseover', ev => {
  for (let n = ev.target; n && n.nodeType === 1; n = n.parentNode) {  // the nearest element with a title attribute or an SVG <title>
    if (n.dataset && n.dataset.tip) break;
    const st = [...n.children].find(c => c.tagName === 'title'), t = n.getAttribute('title') || (st && st.textContent);
    if (t) { n.dataset.tip = t; n.removeAttribute('title'); if (st) st.remove(); break; }
  }
  const el = ev.target.closest && ev.target.closest('[data-tip]');
  if (el) tip(ev, el.dataset.tip);
});
document.addEventListener('mousemove', ev => { const el = ev.target.closest && ev.target.closest('[data-tip]'); if (el) tip(ev, el.dataset.tip); });
document.addEventListener('mouseout', ev => { const el = ev.target.closest && ev.target.closest('[data-tip]'); if (el && !el.contains(ev.relatedTarget)) tip(ev, ''); });
const tip = (ev, text) => { const t = $('#tip'); t.hidden = !text; if (text) { t.textContent = text; t.style.left = (ev.clientX + 12) + 'px'; t.style.top = (ev.clientY + 12) + 'px'; } };
// sortable table: cols = [[key, title, fmt(row) -> html, sortValue(row)]], onrow(row, rowsInShownOrder, index)
// cols: [key, header, cell(row), sort value(row)?, header tooltip?]; onrow(row, shown rows, index, event) or null
function table(box, rows, cols, onrow, sortKey) {
  let key = sortKey || null, dir = 1;
  const draw = () => {
    const col = cols.find(c => c[0] === key), r = col ? [...rows].sort((a, b) => {
      const x = (col[3] || (z => z[key]))(a), y = (col[3] || (z => z[key]))(b);
      return x == null ? 1 : y == null ? -1 : (x > y ? 1 : x < y ? -1 : 0) * dir;
    }) : rows;
    box.innerHTML = `<table><thead><tr>${cols.map(c => `<th data-k="${c[0]}" title="${esc(c[4] || '')}">${c[1]}${c[0] === key ? (dir > 0 ? ' ▲' : ' ▼') : ''}</th>`).join('')}</tr></thead>
      <tbody>${r.map((x, i) => `<tr class="${onrow ? 'click' : ''}${x._sel ? ' selrow' : ''}${x._cls ? ' ' + x._cls : ''}" data-i="${i}">${cols.map(c => `<td>${c[2](x)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    $$('th', box).forEach(th => th.onclick = () => { dir = key === th.dataset.k ? -dir : 1; key = th.dataset.k; draw(); });
    if (onrow) $$('tbody tr', box).forEach(tr => tr.onclick = ev => onrow(r[+tr.dataset.i], r, +tr.dataset.i, ev));
  };
  draw();
}
async function episodeInfo(id) {  // video / length / arm / labels per episode, for the modal player
  G.epi = G.epi || {};
  if (!G.epi[id]) G.epi[id] = api('/api/episodes?id=' + encodeURIComponent(id)).then(r => Object.fromEntries(r.episodes.map(e => [e.ep, {...e, id}])));
  return G.epi[id];
}
// history tables poll while the server is still scoring datasets in the background
async function historyRows(kind, onrows) {
  const h = await api('/api/history?kind=' + kind);
  onrows(h);
  if (h.pending.length && document.body.contains($('#hist'))) G.histT = setTimeout(() => historyRows(kind, onrows), 3000);
}

// =====================================================================================================
// page 2: training-set quality and picking high-quality episodes — history of all datasets, curate.py rules with thresholds
// (presets, forced keep / drop, start / end frame review with manual marks), rank distribution, one per-episode table,
// batch playback of the result, trim spec + rebuild of the kept episodes
// =====================================================================================================
const QM = [  // key, label, format, note
  ['duration_s', '时长', x => fx(x, 1) + ' s', '整条时长'],
  ['median_jerk', '中位 jerk', x => fx(x, 0), '从臂 observation.state 三阶差分 × fps³ 的中位数'],
  ['p95_jerk', 'p95 jerk', x => fx(x, 0), '从臂 jerk 的 95 百分位'],
  ['max_velocity', '峰值速度', x => fx(x, 0), '从臂 12 关节速度范数最大值（单位/秒）'],
  ['static_fraction', '停顿占比', x => fx(100 * x, 1) + '%', '主臂指令速度 < 3 单位/秒的帧占比'],
  ['max_pause_s', '最长停顿', x => fx(x, 1) + ' s', '主臂指令最长连续停顿'],
  ['rev_rate', '小幅来回', x => fx(x, 2) + '/s', '运动中每秒小幅关节来回次数（smooth.py）'],
  ['q', '质量分', x => fx(x, 2), '0.4 平滑 + 0.3 速度 + 0.3 不停顿，对比人类中位数'],
];
async function pageQuality(q, view, tools) {
  // training-set quality + picking high-quality episodes (curate.py rules, the same code as the command line), one page
  const def = ['raw-handover-20260929-trimmed', 'raw-handover-20261001-trimmed'];
  let ids = (q.ds ? q.ds.split(',') : LS.get('quality_ds', def)).filter(i => G.by[i] && !G.by[i].eval && !G.by[i].building).slice(0, SLOTS);
  let metric = LS.get('quality_metric', 'p95_jerk'), H = null, data = {};
  const P = await api('/api/curate/presets');
  let pname = LS.get('curate_preset', 'default');
  if (!P.presets[pname]) pname = 'default';
  let cur = JSON.parse(JSON.stringify({...P.default, ...(P.presets[pname] || {})})), R = null;
  let show = LS.get('curate_show', 'all'), mode = LS.get('curate_mode', 'list');  // show: all | kept | gone
  const setIds = (v, fromPicker) => {
    if (v.length > SLOTS) return status(`最多 ${SLOTS} 个数据集，先取消一个`, 1);
    ids = v; LS.set('quality_ds', ids); setQuery({ds: ids.join(',')});
    if (!fromPicker) picker('multi', ids, d => !d.eval && !d.building, setIds, SLOTS);
    hist(); detail(); run();
  };
  picker('multi', ids, d => !d.eval && !d.building, setIds, SLOTS);
  tools.innerHTML = `<label>预设 <select id="pre">${Object.keys(P.presets).map(n => `<option ${n === pname ? 'selected' : ''}>${esc(n)}</option>`).join('')}</select></label>
    <input id="pname" placeholder="新预设名" size="12"><button id="psave">另存为预设</button>
    <span id="count" class="mute"></span>
    <span class="segs" id="show">${[['all', '全部'], ['kept', '只看保留的'], ['gone', '只看去掉的']].map(([k, t]) => `<button data-s="${k}" class="${show === k ? 'on' : ''}">${t}</button>`).join('')}</span>
    <span class="segs" id="mode">${[['list', '表格'], ['frames', '起止画面']].map(([k, t]) => `<button data-m="${k}" class="${mode === k ? 'on' : ''}">${t}</button>`).join('')}</span>
    <button id="bkept">批量播放保留的</button><button id="bgone">批量播放去掉的</button>`;
  view.innerHTML = `<div class="panel" id="hist"><h3>所有训练 / 示范数据集</h3><div class="tb"></div></div>
    <div class="panel" id="rules"><h3>筛选条件</h3><div class="tb"></div></div>
    <div class="panel" id="sum"><h3>结果</h3><div class="body"></div>
      <p><input id="sname" placeholder="spec 名，例如 v7-handover-curated" size="30"> <button id="mkspec">按筛选结果生成 spec</button>
      <button id="build" class="on" disabled>构建数据集…</button> <span id="smsg" class="mute"></span></p></div>
    <div class="panel" id="rank"><h3>排名分布</h3><div class="chips"></div><div class="legend lg"></div><div class="chart"></div></div>
    <div class="panel" id="eps"><h3>逐条 <label class="mute" style="font-weight:400"><input type="checkbox" id="fflag"> 只看有 IQR 标记的</label></h3><div class="tb"></div></div>
    <div class="panel" id="frames" hidden><h3>起止画面审阅 <span class="prog mute"></span></h3>
      <p><label><input type="checkbox" id="unseen">只看还没看过的</label> <label><input type="checkbox" id="hinted">只看有疑似提示的</label></p><div class="fgrid"></div><div class="pager"></div></div>`;
  const ruleTable = () => {
    const box = $('#rules .tb'), gone = k => R ? R.rows.filter(r => k in r.reasons).length : '';
    box.innerHTML = `<table class="rt"><tr><th>开</th><th>条件</th><th>阈值</th><th>不满足</th></tr>${P.rules.map(r => {
      const c = cur[r.key];
      const inputs = Object.keys(r.params).map(k => k === 'ref'
        ? `基准 <select data-k="${r.key}" data-p="ref">${G.ds.filter(d => !d.eval).map(d => `<option ${d.id === c.ref ? 'selected' : ''}>${esc(d.id)}</option>`).join('')}</select>`
        : `<span class="pk">${k}</span><input type="number" step="any" style="width:70px" data-k="${r.key}" data-p="${k}" value="${c[k]}">`).join(' ');
      return `<tr><td><input type="checkbox" data-k="${r.key}" data-p="on" ${c.on ? 'checked' : ''}></td>
        <td title="${esc(r.help)}">${esc(r.label)}${r.new ? ' <span class="chip bad">新指标，待确认</span>' : ''}</td>
        <td>${inputs}</td><td>${c.on && R ? gone(r.key) + ' 条' : c.on ? '–' : ''}</td></tr>`;
    }).join('')}</table>`;
    box.onchange = ev => {
      const t = ev.target, k = t.dataset.k, p = t.dataset.p;
      if (!k) return;
      cur[k][p] = p === 'on' ? t.checked : p === 'ref' ? t.value : +t.value;
      run();
    };
  };
  let tm, seq = 0;
  async function run(patch) {  // patch: only refresh marks / counts, keep the cards on screen (no reload, no flicker)
    clearTimeout(tm);
    tm = setTimeout(async () => {
      const my = ++seq;
      if (!ids.length) { $('#sum .body').innerHTML = state('none'); return; }
      status('计算中…（第一次算一个数据集要解码首尾画面，约十几秒）');
      try { R = await api('/api/curate/run', {ids, preset: cur}); } catch (e) { status(e.message, 1); return; }
      if (my !== seq) return;
      status(''); ruleTable(); summary(); render(patch);
    }, patch ? 0 : 120);
  }
  function hist() {
    if (!H) return;
    const rows = H.rows.map(r => ({...r, _sel: ids.includes(r.id)})).sort((a, b) => b.version - a.version || a.id.localeCompare(b.id));
    $('#hist h3').innerHTML = '所有训练 / 示范数据集' + facts([[rows.length + ' 个'], H.pending.length && ['后台计算中', H.pending.length]]);
    table($('#hist .tb'), rows, [
      ['id', '数据集', r => `${r._sel ? `<i class="sw" style="background:${sv(colorSlots(ids)[r.id])}"></i>` : ''}<span class="nm" title="${esc(r.id)}">${esc(r.id)}</span>${r.error ? ` <span class="err" title="${esc(r.error)}">无法计分</span>` : ''}`],
      ['n', '条数', r => r.n ?? '–'],
      ['quality', '质量分 [95% CI]', r => ciBar(r.quality, 60), r => r.quality && r.quality[0]],
      ...QM.slice(0, 7).map(([k, t, f]) => [k, t, r => r[k] == null ? '–' : f(r[k])]),
      ['flagged', 'IQR 标记', r => r.flagged == null ? '–' : `${r.flagged}/${r.n}`],
    ], r => { if (r.error) return; setIds(ids.includes(r.id) ? ids.filter(x => x !== r.id) : [...ids, r.id]); });
  }
  historyRows('quality', h => { H = h; hist(); });
  historyRows('quality', h => { H = h; hist(); });
  async function detail() {
    $('#rank .chart').innerHTML = state(ids.length ? 'loading' : 'none');
    await Promise.all(ids.filter(i => !data[i]).map(async i => {
      try { const [r, info] = await Promise.all([api('/api/quality?id=' + encodeURIComponent(i)), episodeInfo(i)]); data[i] = r.rows.map(x => ({...info[x.ep], ...x, id: i})); }
      catch (e) { status(`${i}: ${e.message}`, 1); data[i] = []; }
    }));
    chart(); render();
  }
  function chart() {
    $('#rank .chips').innerHTML = QM.map(([k, t, , note]) => `<button class="${k === metric ? 'on' : ''}" data-k="${k}" title="${esc(note)}">${t}</button>`).join(' ');
    $$('#rank .chips button').forEach(b => b.onclick = () => { metric = b.dataset.k; LS.set('quality_metric', metric); chart(); });
    const slots = colorSlots(ids), m = QM.find(x => x[0] === metric), box = $('#rank .chart');
    $('#rank .lg').innerHTML = ids.map(i => `<span><i style="background:${sv(slots[i])}"></i>${esc(i)}</span>`).join('');
    const series = ids.map(i => ({id: i, pts: (data[i] || []).filter(r => r[metric] != null).sort((a, b) => a[metric] - b[metric])})).filter(s => s.pts.length);
    if (!series.length) { box.innerHTML = state('empty'); return; }
    const W = Math.max(box.clientWidth, 480), Hh = 300, L = 64, R = 170, T = 12, B = 36;
    const all = series.flatMap(s => s.pts.map(p => p[metric]));
    let lo = metric === 'q' ? Math.max(0, Math.min(...all) - 0.05) : 0, hi = metric === 'q' ? 1 : Math.max(...all) * 1.05;
    if (hi <= lo) hi = lo + 1;
    const x = r => L + r * (W - L - R), y = v => T + (Hh - T - B) * (1 - (v - lo) / (hi - lo));
    let g = '';
    for (let k = 0; k <= 4; k++) { const v = lo + (hi - lo) * k / 4; g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" class="grid"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" class="axt">${m[2](v)}</text>`; }
    for (let k = 0; k <= 4; k++) g += `<text x="${x(k / 4)}" y="${Hh - B + 16}" text-anchor="middle" class="axt">${k * 25}%</text>`;
    g += `<text x="${(L + W - R) / 2}" y="${Hh - 4}" text-anchor="middle" class="axt">数据集内排名（从小到大）</text>`;
    const ends = [];
    series.forEach(s => {
      const n = s.pts.length, px = i => x(n > 1 ? i / (n - 1) : 0.5), col = sv(slots[s.id]);
      g += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${s.pts.map((p, i) => `${px(i)},${y(p[metric])}`).join(' ')}"/>`;
      s.pts.forEach((p, i) => { g += `<circle cx="${px(i)}" cy="${y(p[metric])}" r="4" fill="${col}" class="pt"/><circle cx="${px(i)}" cy="${y(p[metric])}" r="9" class="hit" data-s="${esc(s.id)}" data-i="${i}"/>`; });
      ends.push({id: s.id, y: y(s.pts[n - 1][metric]), col});
    });
    ends.sort((a, b) => a.y - b.y).forEach((e, i, a) => { if (i && e.y - a[i - 1].y < 13) e.y = a[i - 1].y + 13; });
    ends.forEach(e => { g += `<line x1="${W - R + 8}" x2="${W - R + 20}" y1="${e.y}" y2="${e.y}" stroke="${e.col}" stroke-width="2"/><text x="${W - R + 24}" y="${e.y + 4}" class="lbl">${esc(e.id)}</text>`; });
    box.innerHTML = `<svg width="${W}" height="${Hh}" class="rk">${g}</svg>`;
    const find = t => { const s = series.find(z => z.id === t.dataset.s); return s && {s, i: +t.dataset.i, p: s.pts[+t.dataset.i]}; };
    $$('.hit', box).forEach(c => {
      c.onmousemove = ev => { const f = find(c); tip(ev, `${f.s.id} ep${f.p.ep}\n${m[1]} ${m[2](f.p[metric])}\n排名 ${f.i + 1}/${f.s.pts.length}${f.p.flags.length ? '\nIQR 标记 ' + f.p.flags.join(' ') : ''}`); };
      c.onmouseleave = () => tip();
      c.onclick = () => { tip(); const f = find(c); openModal(f.s.pts.map(p => ({...p, title: `${m[1]} ${m[2](p[metric])}`})), f.i); };
    });
  }
  const labelOf = k => k === 'all' ? '全部' : k === 'manual' ? '人工标记' : P.rules.find(r => r.key === k).short;
  function summary() {
    const kept = R.rows.filter(r => r.kept).length;
    $('#count').textContent = `保留 ${kept} / ${R.rows.length} 条`;
    $('#sum .body').innerHTML = `<p>${facts([['小幅来回基准 ' + cur.rev.ref, fx(R.refs.rev, 3) + ' 次/秒'], ['jerk 基准 ' + cur.jerk.ref, fx(R.refs.jerk, 0)]])}</p>` +
      Object.entries(R.steps).map(([ds, st]) => {
        const rows = R.rows.filter(r => r.ds === ds), forced = rows.filter(r => r.force).length;
        return `<p><b>${esc(ds)}</b>：${st.map(x => `${labelOf(x.key)} <b>${x.left}</b>`).join(' → ')}　最终保留 <b>${rows.filter(r => r.kept).length}</b> / ${rows.length}${forced ? `（含手动强制 ${forced} 条）` : ''}</p>`;
      }).join('') + `<p>${facts([['合计保留', `${kept}/${R.rows.length}`], ['起止画面已看', `${R.rows.filter(r => r.manual).length}/${R.rows.length}`],
        ['开头立着', R.rows.filter(r => r.manual === 'standing').length], ['放进框里', R.rows.filter(r => r.manual === 'basket').length]])}</p>`;
    $('#bkept').textContent = `批量播放保留的 ${kept} 条`;
    $('#bgone').textContent = `批量播放去掉的 ${R.rows.length - kept} 条`;
  }
  function eps() {
    const qual = Object.fromEntries(ids.flatMap(i => (data[i] || []).map(x => [i + '|' + x.ep, x])));
    const slots = colorSlots(ids), flagged = $('#fflag').checked;
    const rows = R.rows.filter(shown).map(r => ({...(qual[r.ds + '|' + r.ep] || {flags: []}), ...r})).filter(r => !flagged || r.flags.length);
    const ratio = (v, ref) => v == null || !ref ? '–' : fx(v / ref, 2) + '×';
    const qm = k => QM.find(x => x[0] === k);
    table($('#eps .tb'), rows, [
      ['ds', '数据集', r => `<i class="sw" style="background:${sv(slots[r.ds])}"></i>${esc(r.ds)}`], ['ep', 'ep', r => r.ep],
      ['kept', '结果', r => `<span class="chip ${r.kept ? 'ok' : 'bad'}">${r.kept ? '保留' : '去掉'}</span>${r.force ? ' <span class="chip">手动</span>' : ''}`, r => +r.kept],
      ['reasons', '原因', r => Object.values(r.reasons).map(esc).join('；'), r => Object.keys(r.reasons).length],
      ['snaps', '突变', r => r.snaps], ['pauses', '最长停顿', r => r.pauses.length ? fx(Math.max(...r.pauses), 1) + 's' : '', r => Math.max(0, ...r.pauses)],
      ['rev_rate', '抖动', r => ratio(r.rev_rate, R.refs.rev)], ['jerk', 'jerk', r => ratio(r.jerk, R.refs.jerk)],
      ['small_snap', '小卡顿', r => r.small_snap], ['stall', '卡住', r => r.stall],
      ['closes', '闭合 L/R', r => `${r.closesL}/${r.closesR}`, r => Math.max(r.closesL, r.closesR)],
      ['tape_px_end', '末帧胶带', r => r.tape_px_end], ['tape_x_start', '先抓 / x', r => `${r.first_arm || '-'} ${r.tape_x_start ?? '–'}`],
      ...['duration_s', 'p95_jerk', 'max_velocity', 'static_fraction', 'q'].map(k => [k, qm(k)[1], r => r[k] == null ? '–' : qm(k)[2](r[k])]),
      ['flags', 'IQR 标记', r => r.flags.map(esc).join(' '), r => r.flags.length],
      ['label', '标注', r => tagChips(r.label), r => (r.label && r.label.tags || []).join()],
      ['force', '强制', r => `<button data-f="keep" class="${r.force === 'keep' ? 'on' : ''}">保留</button><button data-f="drop" class="${r.force === 'drop' ? 'on' : ''}">去掉</button>${r.force ? '<button data-f="">自动</button>' : ''}`],
    ], async (r, shown, k, ev) => {
      const f = ev.target.dataset.f;
      if (f !== undefined) {
        await api('/api/label', {id: r.ds, ep: r.ep, patch: {force: f}}).catch(e => status(e.message, 1));
        return run();
      }
      const list = await Promise.all(shown.map(async x => ({...(await episodeInfo(x.ds))[x.ep], id: x.ds,
        title: `<span class="chip ${x.kept ? 'ok' : 'bad'}">${x.kept ? '保留' : '去掉'}</span> ${Object.values(x.reasons).map(esc).join('；')}`})));
      openModal(list, k);
    });
  }
  const shown = r => show === 'all' || (show === 'kept') === r.kept;
  $('#show').onclick = ev => {
    const b = ev.target.closest('[data-s]'); if (!b) return;
    show = b.dataset.s; LS.set('curate_show', show); $$('#show button').forEach(x => x.classList.toggle('on', x === b)); fpage = 0; render();
  };
  $('#mode').onclick = ev => {
    const b = ev.target.closest('[data-m]'); if (!b) return;
    mode = b.dataset.m; LS.set('curate_mode', mode); $$('#mode button').forEach(x => x.classList.toggle('on', x === b)); render();
  };
  // batch playback of the current result: the episode list goes through localStorage, #batch?pick=1 reads it
  const toBatch = kept => {
    const rows = R.rows.filter(r => r.kept === kept);
    LS.set('batch_pick', {preset: pname, what: kept ? '保留的' : '去掉的', ds: ids, eps: rows.map(r => ({ds: r.ds, ep: r.ep, kept: r.kept,
      why: [...Object.values(r.reasons), ...(r.force ? [r.force === 'drop' ? '手动强制去掉' : '手动强制保留'] : [])]}))});
    location.hash = '#batch?pick=1';
  };
  $('#bkept').onclick = () => R && toBatch(true);
  $('#bgone').onclick = () => R && toBatch(false);

  // ---- start / end frame review: big first / last head frames, one-key manual marks (manual in dataset_labels.json)
  const FPAGE = 20, MARKS = [['standing', '开头立着'], ['basket', '放进框里'], ['ok', '没问题']];
  let fpage = 0, focus = 0, flist = [], heads = {};
  const hints = r => [r.tape_px_end === 0 ? '疑似放进框里（末帧没有胶带像素）' : ''].filter(Boolean);
  async function frames(patch) {
    const box = $('#frames .fgrid');
    if (!patch) {
      await Promise.all(ids.filter(i => !heads[i]).map(async i => { heads[i] = Object.keys(Object.values(await episodeInfo(i))[0].video)[0]; }));
      flist = R.rows.filter(shown).filter(r => (!$('#unseen').checked || !r.manual) && (!$('#hinted').checked || hints(r).length));
      fpage = Math.min(fpage, Math.max(0, Math.ceil(flist.length / FPAGE) - 1));
      const sl = flist.slice(fpage * FPAGE, fpage * FPAGE + FPAGE);
      focus = Math.min(focus, sl.length - 1);
      box.innerHTML = sl.map((r, k) => {
        const img = f => `<div class="fimg"><img loading="lazy" src="${frameUrl(r.ds, heads[r.ds], r.ep, f)}&w=640"></div>`;
        return `<div class="fcard" data-k="${k}"><header><b>${esc(r.ds)} ep${r.ep}</b><span class="st"></span><span class="hint">${hints(r).map(esc).join(' · ')}</span></header>
          <div class="pair"><figure>${img(0)}<figcaption>开头（第 0 帧）</figcaption></figure><figure>${img(r.n - 1)}<figcaption>结尾（第 ${r.n - 1} 帧）</figcaption></figure></div>
          <footer>${MARKS.map(([v, t], i) => `<button data-v="${v}">${i + 1} ${t}</button>`).join('')}</footer></div>`;
      }).join('') || state('empty');
      const pages = Math.max(1, Math.ceil(flist.length / FPAGE));
      $('#frames .pager').innerHTML = `<button data-p="-1">上一页</button><span>${fpage + 1} / ${pages}（${flist.length} 条）</span><button data-p="1">下一页</button>`;
      $$('#frames .fcard').forEach(c => c.onclick = ev => {
        focus = +c.dataset.k; mark();
        const b = ev.target.closest('[data-v]'); if (b) setMark(flist[fpage * FPAGE + focus], b.dataset.v);  // current marks, not the render-time copy
        else if (ev.target.tagName === 'IMG') openModal(sl.map(x => ({...(G.epi_cache[x.ds] || {})[x.ep], id: x.ds})).filter(x => x.video), focus);
      });
      await Promise.all(ids.map(async i => { G.epi_cache = G.epi_cache || {}; G.epi_cache[i] = await episodeInfo(i); }));
    }
    const byKey = Object.fromEntries(R.rows.map(r => [r.ds + '|' + r.ep, r]));
    flist = flist.map(r => byKey[r.ds + '|' + r.ep] || r);
    $$('#frames .fcard').forEach(c => {
      const r = flist[fpage * FPAGE + +c.dataset.k];
      c.classList.toggle('seen', !!r.manual);
      $$('[data-v]', c).forEach(b => b.classList.toggle('on', r.manual === b.dataset.v));
      $('.st', c).innerHTML = `<span class="chip ${r.kept ? 'ok' : 'bad'}">${r.kept ? '保留' : '去掉'}</span> ${Object.values(r.reasons).map(esc).join('；')}`;
    });
    $('#frames .prog').textContent = `已看 ${R.rows.filter(r => r.manual).length} / ${R.rows.length} · 开头立着 ${R.rows.filter(r => r.manual === 'standing').length} · 放进框里 ${R.rows.filter(r => r.manual === 'basket').length} · 最终保留 ${R.rows.filter(r => r.kept).length}`;
    mark();
  }
  const mark = () => $$('#frames .fcard').forEach(c => c.classList.toggle('focus', +c.dataset.k === focus));
  async function setMark(r, v) {
    const val = r.manual === v ? '' : v;
    try { await api('/api/label', {id: r.ds, ep: r.ep, patch: {manual: val}}); } catch (e) { return status(e.message, 1); }
    status(`${r.ds} ep${r.ep}：${val ? MARKS.find(m => m[0] === val)[1] : '已取消标记'}`);
    run(true);
    if (val) move(1);
  }
  function move(d) {
    const n = $$('#frames .fcard').length;
    if (focus + d >= n && (fpage + 1) * FPAGE < flist.length) { fpage++; focus = 0; frames(); return window.scrollTo(0, $('#frames').offsetTop - 100); }
    if (focus + d < 0 && fpage > 0) { fpage--; focus = FPAGE - 1; frames(); return; }
    focus = Math.max(0, Math.min(n - 1, focus + d)); mark();
    const c = $(`#frames .fcard[data-k="${focus}"]`); c && c.scrollIntoView({block: 'nearest'});
  }
  $('#frames .pager').onclick = ev => { const b = ev.target.closest('[data-p]'); if (!b) return; fpage = Math.max(0, fpage + +b.dataset.p); focus = 0; frames(); };
  $('#unseen').onchange = $('#hinted').onchange = () => { fpage = 0; frames(); };
  const onKey = ev => {
    if (mode !== 'frames' || ['INPUT', 'SELECT', 'TEXTAREA'].includes(ev.target.tagName) || $('#modal').open || !flist.length) return;
    const r = flist[fpage * FPAGE + focus];
    if (['d', 'D', 'ArrowDown', 'ArrowRight'].includes(ev.key)) { ev.preventDefault(); move(1); }
    else if (['a', 'A', 'ArrowUp', 'ArrowLeft'].includes(ev.key)) { ev.preventDefault(); move(-1); }
    else if (['1', '2', '3'].includes(ev.key) && r) { ev.preventDefault(); setMark(r, MARKS[+ev.key - 1][0]); }
  };
  document.addEventListener('keydown', onKey);
  G.cleanup.push(() => document.removeEventListener('keydown', onKey));
  function render(patch) {
    $('#eps').hidden = mode !== 'list'; $('#frames').hidden = mode !== 'frames';
    if (!R) return;
    if (mode === 'list') eps(); else frames(patch);
  }
  $('#pre').onchange = ev => { pname = ev.target.value; LS.set('curate_preset', pname); cur = JSON.parse(JSON.stringify({...P.default, ...P.presets[pname]})); run(); };
  $('#psave').onclick = async () => {
    const n = $('#pname').value.trim();
    if (!n) return status('先填预设名', 1);
    try { P.presets = await api('/api/curate/preset', {name: n, preset: cur}); } catch (e) { return status(e.message, 1); }
    pname = n; LS.set('curate_preset', n);
    $('#pre').innerHTML = Object.keys(P.presets).map(x => `<option ${x === n ? 'selected' : ''}>${esc(x)}</option>`).join('');
    status(`已保存预设 ${n}（presets/${n}.json）`);
  };
  let made = null;
  $('#mkspec').onclick = async () => {
    const n = $('#sname').value.trim();
    try { made = (await api('/api/curate/spec', {ids, preset: cur, name: n, preset_name: pname})).name; }
    catch (e) { $('#smsg').innerHTML = `<span class="err">${esc(e.message)}</span>`; return; }
    $('#smsg').textContent = `已写 examples/xlerobot/${made}（保留的条整条保留，其余进 drop）`;
    $('#build').disabled = false;
  };
  $('#build').onclick = () => made && rebuildDialog(made, {reset_tol: 10, to_target: false, snap_rule: false});
  $('#fflag').onchange = () => render();
  $('#modal').addEventListener('closed', () => document.body.contains($('#eps')) && R && render(true));
  const onResize = () => chart();
  window.addEventListener('resize', onResize);
  G.cleanup.push(() => window.removeEventListener('resize', onResize));
  ruleTable();
  detail();
  await run();
  buildPanel();
}

// =====================================================================================================
// page 4: eval scores (docs/workflows/eval-scoring): completion, quality, total with 95% CI, the 9-stage funnel, per trial
// =====================================================================================================
// One set of stages on every page: the 9 fine9 stages, one colour each (--s1..--s9), the ones report.py scores with. Funnel
// rows come from the server ({stage, k = passed, n = entered, ci}: /api/eval, /api/history), so every page shows the same numbers.
const stageSw = (g, name) => `<i class="sw" style="background:${sv(g)}"></i>${esc(name)}`;
const stageLegend = names => names.map((nm, g) => `<span title="阶段 ${g}"><i style="background:${sv(g)}"></i>${esc(nm)}</span>`).join('');
// the comparison table's funnel: 9 narrow bars side by side, one per stage. Height = trials that passed the stage (out of all; the
// count on top), colour strength = the stage's pass rate (the stronger, the higher); under the bar, in red, the share of the trials
// that got to the stage and failed there (failed / entered %), left empty where none failed
const funnelPair = st => {
  if (!st) return '–';
  const BW = 15, w = 13, T = 9, H = 40, N = st[0].n || 1, base = T + H, bottom = base + 10;
  const tip = s => `<title>${esc(s.stage)}：走到 ${s.n} · 通过 ${s.k} · 失败 ${s.n - s.k}</title>`;
  let out = `<svg width="${st.length * BW}" height="${bottom + 1}" style="display:block" font-size="8" text-anchor="middle">` +
    `<line x1="0" x2="${st.length * BW}" y1="${base + .5}" y2="${base + .5}" stroke="var(--line)"/>`;
  st.forEach((s, g) => {
    const x = g * BW, cx = x + w / 2, h = s.k / N * H, r = s.n ? s.k / s.n : null;
    out += `<g>${tip(s)}<rect x="${x}" y="${base - h}" width="${w}" height="${h}" fill="${sv(g)}" opacity="${r == null ? 0.2 : (0.2 + 0.8 * r).toFixed(2)}"/>` +
      `<text x="${cx}" y="${base - h - 2}">${s.k}</text>${s.n > s.k ? `<text x="${cx}" y="${bottom}" fill="var(--bad)">${Math.round(100 * (s.n - s.k) / s.n)}</text>` : ''}</g>`;
  });
  return out + '</svg>';
};
const funnelMini = st => {  // one bar per stage: height = share of the trials that entered it
  if (!st) return '–';
  const BW = 13, BH = 26, N = st[0].n || 1;
  return `<svg width="${st.length * BW}" height="${BH}" style="vertical-align:middle">${st.map((s, g) => `<g><title>${esc(s.stage)}：通过 ${s.k} / 进入 ${s.n}</title>
    <rect x="${g * BW}" y="0" width="${BW - 2}" height="${BH}" fill="var(--soft)"/><rect x="${g * BW}" y="${BH - s.n / N * BH}" width="${BW - 2}" height="${s.n / N * BH}" fill="${sv(g)}"/></g>`).join('')}</svg>`;
};
// one trial: the stages before `top` passed, `top` entered and not passed (all passed on success), the rest not reached
const stageSquares = (t, names) => names.map((nm, g) => {
  const k = t.success || g < t.top ? 'p' : g === t.top ? 'f' : 'n';
  return `<i class="sq ${k}" ${k === 'p' ? `style="background:${sv(g)}"` : ''} title="${esc(nm)}：${{p: '通过', f: '没通过', n: '没走到'}[k]}"></i>`;
}).join('');
async function pageEval(q, view, tools) {
  let ids = (q.ds ? q.ds.split(',') : LS.get('eval_ds', [])).filter(i => G.by[i] && G.by[i].eval);
  const setIds = (v, fromPicker) => { ids = v; LS.set('eval_ds', ids); setQuery({ds: ids.join(',')}); if (!fromPicker) picker('multi', ids, d => d.eval, setIds); hist(); detail(); };
  picker('multi', ids, d => d.eval, setIds);
  tools.innerHTML = `<label>试次 <select id="tres"><option value="">全部</option><option value="1">成功</option><option value="0">失败</option></select></label>
    <label>备注 <select id="tnote"><option value="">全部</option><option value="1">有</option><option value="0">没有</option></select></label>
    <span class="legend" id="sleg"></span>`;
  // trial filter of the per-trial tables, kept per viewer (the result: success / failure / label against the rule; has a note)
  const F = LS.get('eval_filter', {res: '', note: ''});
  if (!['', '0', '1'].includes(F.res)) F.res = '';  // options dropped on 2026-11-17 (label vs rule, to look at)
  $('#tres').value = F.res; $('#tnote').value = F.note;
  const keep = t => (F.res === '' || t.success === +F.res) &&
    (F.note === '' || !!(t.label && (t.label.note || '').trim()) === (F.note === '1'));
  const refilter = [];
  [['#tres', 'res'], ['#tnote', 'note']].forEach(([s, k]) => $(s).onchange = () => { F[k] = $(s).value; LS.set('eval_filter', F); refilter.forEach(f => f()); });
  view.innerHTML = `<div class="panel" id="hist"><h3>对比</h3><div class="tb"></div></div><div id="det"></div>`;
  let H = null;
  const CI = '区间 = 按试次自助抽样的 95%';
  function hist() {
    if (!H) return;
    // only the evals chosen in the 数据集 picker, side by side (newest version first, then by total)
    const rows = H.rows.filter(r => ids.includes(r.id)).map(r => ({...r, _cls: r.reviewed ? 'reviewed' : ''}))
      .sort((a, b) => b.version - a.version || (b.total ? b.total[0] : -1) - (a.total ? a.total[0] : -1));
    const busy = H.pending.filter(i => ids.includes(i)).length;
    $('#hist h3').innerHTML = '对比' + facts([[rows.length + ' 个'], busy && ['计算中', busy]]);
    if (!ids.length) { $('#hist .tb').innerHTML = state('none'); return; }
    const st = (rows.find(r => r.stages) || {}).stages;
    if (st) $('#sleg').innerHTML = stageLegend(st.map(s => s.stage));
    table($('#hist .tb'), rows, [
      ['id', '评测', r => `<span class="nm" title="${esc(r.id)}">${esc(short(r.id))}</span>` + (r.reviewed ? ` <span class="chip ok" title="在这页审阅完：${esc(r.reviewed)}">已审阅</span>` : '') +
        (r.error ? ` <span class="err" title="${esc(r.error)}">无法计分</span>` : ''), r => (r.reviewed ? '1' : '0') + r.id, '点一行跳到下面的详情'],
      ['funnel', '阶段漏斗', r => funnelPair(r.stages), r => r.stages && r.stages[r.stages.length - 1].k,
        '柱高 = 通过占全部 · 顶 = 通过次数 · 底红字 = 本步失败 % · 越浓通过率越高'],
      ['success_rate', '成功', r => `${r.success || '–'} ${ciBar(r.success_rate, 60)}`, r => r.success_rate && r.success_rate[0], '成功次数 / 全部，及成功率'],
      ['completion', '完成度', r => ciBar(r.completion, 60), r => r.completion && r.completion[0], '9 个阶段通过率的平均'],
      ['quality', '质量', r => ciBar(r.quality, 60), r => r.quality && r.quality[0], '0.4 平滑 + 0.3 速度 + 0.3 不停顿'],
      ['total', '总分', r => ciBar(r.total, 60), r => r.total && r.total[0], '0.5 完成度 + 0.5 质量'],

    ], r => { const b = $(`#det .panel[data-id="${CSS.escape(r.id)}"]`); if (b) b.scrollIntoView({behavior: 'smooth', block: 'start'}); });
  }
  const reload = () => historyRows('eval', h => { H = h; hist(); });
  reload();
  let seq = 0;
  // a note can name the failure stage, so the score changes: that eval's panel is updated in place (no rebuild, no jump)
  const refresh = {}, tms = {};
  const rescore = id => { clearTimeout(tms[id]); tms[id] = setTimeout(() => { (refresh[id] || detail)(); reload(); }, 800); };
  async function detail() {
    // a rebuild (after a note changed the score) keeps the page where it was: hold the height while panels reload, then scroll back
    const my = ++seq, det = $('#det'), y = scrollY;
    det.style.minHeight = det.offsetHeight + 'px';
    det.innerHTML = ids.length ? '' : state('none');
    refilter.length = 0;
    for (const id of ids) {
      const box = el(`<div class="panel"><h3>${esc(short(id))}</h3>${state('loading')}</div>`);
      box.dataset.id = id;
      det.append(box);
      let r, info;
      try { [r, info] = await Promise.all([api('/api/eval?id=' + encodeURIComponent(id)), episodeInfo(id)]); }
      catch (e) { box.innerHTML = `<h3>${esc(short(id))}</h3>${errLine(e)}`; continue; }
      if (my !== seq) return;
      const names = r.stages.map(s => s.stage);
      box.innerHTML = `<h3>${esc(short(id))} <span class="facts"></span><button class="x" style="float:right">移出</button>
        <button class="rv" style="float:right;margin-right:6px" title="标签都看过后点"></button></h3>
        <div class="stats"></div>
        <div class="tr" style="min-width:0"></div>`;
      let reviewed = r.reviewed;
      const paintReviewed = () => { box.classList.toggle('reviewed', !!reviewed); $('.rv', box).textContent = reviewed ? `已审阅 ${reviewed}（取消）` : '标记为已审阅'; };
      const paintScores = r => {
        const lab = (t, tip) => `<span class="hint" title="${tip}">${t}</span>`;
        $('.stats', box).innerHTML = `<span>${lab('成功', '成功次数 / 全部，及成功率')} <b>${r.success}</b> ${ciBar(r.success_rate, 100)}</span>` +
          `<span>${lab('完成度', '9 个阶段通过率的平均')} ${ciBar(r.completion, 100)}</span>` +
          `<span>${lab('质量', '0.4 平滑 + 0.3 速度 + 0.3 不停顿')} ${ciBar(r.quality, 100)}</span>` +
          `<span><b>${lab('总分', '0.5 完成度 + 0.5 质量')}</b> ${ciBar(r.total, 100)}</span>`;
      };
      paintReviewed();
      paintScores(r);
      $('.x', box).onclick = () => setIds(ids.filter(x => x !== id));
      $('.rv', box).onclick = () => api('/api/label', {id, ep: '_reviewed', patch: {at: reviewed ? '' : new Date().toISOString().slice(0, 10)}})
        .then(l => { status(reviewed ? `已取消审阅标记 ${short(id)}` : `已标记审阅 ${short(id)}`); reviewed = l.at || null; paintReviewed(); reload(); })
        .catch(e => status(e.message, 1));
      // failure type = the stage it stopped at, and who said so (the note, else the rule)
      const title = t => (t.success ? '<span class="chip ok">成功</span>' : `<span class="chip bad">失败</span> ${stageSw(t.top, names[t.top])}失败` +
        `<span class="mute">（${t.top_by === 'note' ? '备注' : '规则'}）</span> · 失败时刻约 ${sec(t.fail)} 秒（红色虚线）`) + ` · 质量 ${fx(t.q)}`;
      const list = r.trials.map(t => ({...info[t.ep], ...t, id, start: t.fail != null ? Math.max(t.fail - 45, 0) : 0, failNames: names}));
      // a noted failure stage: the failure moment is before the first later return to an earlier stage (a retry at the very end is not it)
      const adjust = t => {
        if (t.top_by === 'note' && t.segs) {
          const i = t.segs.findIndex(x => x[2] === t.top), j = i < 0 ? -1 : t.segs.findIndex((x, k) => k > i && x[2] >= 0 && x[2] < t.top);
          if (j >= 0 && t.segs[j][0] - 15 < t.fail) { t.fail = Math.max(t.segs[j][0] - 15, 0); t.start = Math.max(t.fail - 45, 0); }
        }
        t.title = title(t);
      };
      list.forEach(adjust);
      // left-aligned so the colour squares line up; a grey * = the stage comes from the note (none = the rule)
      const fail9 = t => t.success ? '' : `<div class="lc"><i class="sw" style="background:${sv(t.top)}"></i>${esc(names[t.top])}${t.top_by === 'note' ? '<span class="mute">*</span>' : ''}</div>`;
      // the stage label of every frame: the rule's stages, never past the noted failure stage (a hover read as 抓着 drops back)
      const labelSegs = t => !t.segs ? null : t.top_by === 'note' ? t.segs.map(([a, b, g]) => [a, b, Math.min(g, t.top)]) : t.segs;
      const NT = () => Math.max(...list.map(t => t.n));
      const timeline = t => {
        const L = labelSegs(t);
        if (!L) return '<div class="lc mute">算阶段中…</div>';
        const W = 320, X = f => (f / NT() * W).toFixed(1), bad = against({e: {n: t.n, grip: t.grip}}, L);
        return `<svg class="tl" width="${W}" height="24" style="vertical-align:middle;cursor:pointer;display:block">` +
          L.filter(q => q[2] >= 0).map(([a, b, g]) => `<rect x="${X(a)}" y="0" width="${X(b - a)}" height="14" fill="${sv(g)}"><title>${esc(names[g])} ${sec(a)}–${sec(b)} 秒</title></rect>`).join('') +
          (t.grip || []).map(([a, b]) => `<rect x="${X(a)}" y="17" width="${X(b - a)}" height="5" fill="var(--ink)"><title>夹住 ${sec(a)}–${sec(b)} 秒</title></rect>`).join('') +
          bad.map(([a, b]) => `<rect x="${X(a)}" y="1" width="${X(b - a)}" height="12" fill="none" stroke="var(--bad)" stroke-width="2"><title>与夹爪矛盾</title></rect>`).join('') +
          `<line x1="${X(t.n)}" y1="0" x2="${X(t.n)}" y2="24" stroke="var(--mute)"/></svg>`;
      };
      const drawTable = () => {
        const shown = list.filter(keep);
        $('h3 .facts', box).innerHTML = shown.length < list.length ? facts([['筛出', `${shown.length}/${list.length}`]]) : '';
        if (!shown.length) { $('.tr', box).innerHTML = state('empty'); return; }
        table($('.tr', box), shown, [
        ['ep', '试次', t => `T${t.ep + 1}`, t => t.ep, '点一行看视频，A / D 换条'],
        ['success', '人工标签', t => `<span class="chip ${t.success ? 'ok' : 'bad'}">${t.success ? '成功' : '失败'}</span>`, null, '评测时按的 y / n'],
        ['tl', '阶段时间线', timeline, t => t.n, '每一刻的阶段 · 黑条 = 夹住 · 红框 = 与夹爪矛盾 · 点哪播哪'],
        ['fail', '失败时刻', t => t.fail == null ? '' : `<button>▶ ${sec(t.fail)} 秒</button>`, null, '大约失败的时刻，点击播放'],
        ['top', '失败阶段', fail9, t => t.success ? 99 : t.top, '* = 来自备注，否则为规则判断'],
        ['stages', '阶段', t => `<div class="lc">${stageSquares(t, names)}</div>`, t => t.success ? 99 : t.top, '实色 通过 · 红框 没过 · 灰 没走到'],
        ['q_smooth', '平滑', t => fx(t.q_smooth), null, '和人类比：小幅来回越少越高'],
        ['q_speed', '速度', t => fx(t.q_speed), null, '和人类比用时（仅成功）'],
        ['q_idle', '不停顿', t => fx(t.q_idle), null, '1 − 停顿占比'],
        ['q', '质量', t => `<b>${fx(t.q)}</b>`, null, '0.4 平滑 + 0.3 速度 + 0.3 不停顿'],
        ['task_s', '用时', t => t.task_s == null ? '–' : fx(t.task_s, 1) + ' s', null, '开始动到复位开始（仅成功）'],
        ['rev_rate', '小幅来回', t => fx(t.rev_rate) + '/s', null, '每秒小幅关节来回次数'],
        ['idle_frac', '停顿占比', t => fx(100 * t.idle_frac, 0) + '%', null, '站着不动的时间占比'],
        ['label', '标注', t => tagChips(t.label), t => (t.label && t.label.tags || []).join(), '大图里打的标签'],
      ], (t, shown, k, ev) => {
        const tl = ev && ev.target.closest && ev.target.closest('svg.tl'), b = tl && tl.getBoundingClientRect();
        const at = tl ? Math.min(Math.max(Math.round((ev.clientX - b.left) / b.width * NT()), 0), t.n - 1) : t.start;
        // the rows themselves go to the large view (a rescore updates what it shows); _note = the note the score was last asked for
        openModal(shown.map(x => Object.assign(x, {_note: (x.label && x.label.note) || '', onlabel: l => {
          const noted = (l.note || '') !== x._note;
          x._note = l.note || '';
          x.label = l;
          if (noted) rescore(id); else drawTable();
        }})), k, at);
      });
      };
      refilter.push(drawTable);
      drawTable();
      refresh[id] = async () => {  // new scores of this eval after a note changed: same panel, same rows, new numbers
        let r2;
        try { r2 = await api('/api/eval?id=' + encodeURIComponent(id)); } catch (e) { return status(e.message, 1); }
        if (my !== seq) return;
        paintScores(r2);
        const by = new Map(r2.trials.map(t => [t.ep, t]));
        list.forEach(t => { const n = by.get(t.ep); if (n) { Object.assign(t, n, {start: n.fail != null ? Math.max(n.fail - 45, 0) : 0}); adjust(t); } });
        const d = $('#modal');
        if (d.open && d.cur && d.cur.id === id) $('header > span', d).innerHTML = d.cur.title;  // the open large view: new failure type
        drawTable();
      };
      // stage runs and gripper holds of every trial (fine9 recomputed one at a time where the eval wrote no stages.csv)
      let tm2, q = Promise.resolve();
      const later = () => { clearTimeout(tm2); tm2 = setTimeout(drawTable, 300); };
      api('/api/stageview?id=' + encodeURIComponent(id) + '&src=live').then(v => v.episodes.forEach(e => {
        const t = list.find(x => x.ep === e.ep);
        if (!t) return;
        t.grip = e.grip;
        const got = s => { t.segs = s.segs; adjust(t); later(); };
        if (e.live) got({segs: e.live}); else q = q.then(() => getStages(id, e.ep, 'fine9').then(got).catch(() => {}));
      })).catch(() => {});
    }
    det.style.minHeight = '';
    scrollTo(0, y);
  }
  detail();
}
// =====================================================================================================
// page 5: stages / progress of eval trials. One row per trial on a shared time axis: the rule stage (the live input from
// stages.csv, else fine9 recomputed), the model's own stage guess, progress 0..1, going back ▼, skipped stages ▲,
// and the task end (eval-scoring/mark_end.py) with the rest greyed out (not cut).
// =====================================================================================================
// Checks of one trial (row): stages against the grippers (grip runs from the server, independent of the rule), model against
// rule, label against rule. A = the arm that holds first. A抓着 / AB对位 / B抓住 need A holding, B抓着 needs B holding, each
// within +-0.5 s; runs of >= 0.5 s that do not are "against the gripper".
const TOL = 15;
const arr = (segs, n) => { const a = new Int8Array(n).fill(-1); for (const [x, y, g] of segs || []) a.fill(g, x, Math.min(y, n)); return a; };
const gripMasks = e => {
  const first = {L: 1e9, R: 1e9};
  (e.grip || []).forEach(([s, , k]) => { first[k] = Math.min(first[k], s); });
  const A = first.L <= first.R ? 'L' : 'R';
  const m = k => { const a = new Uint8Array(e.n); (e.grip || []).forEach(([s, t, kk]) => { if (kk === k) a.fill(1, Math.max(s - TOL, 0), Math.min(t + TOL, e.n)); }); return a; };
  return first[A] >= 1e9 ? {A: new Uint8Array(e.n), B: new Uint8Array(e.n), armA: null} : {A: m(A), B: m(A === 'L' ? 'R' : 'L'), armA: A};
};
const against = (row, segs) => {  // [[start, end]] runs of frames whose stage the grippers contradict
  if (!segs) return [];
  const e = row.e, g = row.g || (row.g = gripMasks(e)), s = arr(segs, e.n), out = [];
  let a = -1;
  for (let f = 0; f <= e.n; f++) {
    const v = f < e.n ? s[f] : -1, bad = (v >= 3 && v <= 5 && !g.A[f]) || (v === 6 && !g.B[f]);
    if (bad && a < 0) a = f;
    if (!bad && a >= 0) { if (f - a >= TOL) out.push([a, f]); a = -1; }
  }
  return out;
};
const FLICK = 10;  // frames: a run shorter than this is flicker at a stage edge, not a stage change
const stableSegs = segs => {  // runs without -1, flicker merged into the run before it, equal neighbours joined
  const out = [];
  for (const [a, b, g] of segs || []) {
    if (g < 0) continue;
    const last = out[out.length - 1];
    if (last && (b - a < FLICK || last[2] === g)) last[1] = b; else out.push([a, b, g]);
  }
  return out;
};
const segMarks = segs => {  // [frame, 'back' | 'skip'] where the stage goes down / skips a stage, edge flicker ignored
  const out = [], st = stableSegs(segs);
  for (let i = 1; i < st.length; i++) {
    const [a, , g] = st[i], p = st[i - 1][2];
    if (g < p) out.push([a, 'back']); else if (g > p + 1) out.push([a, 'skip']);
  }
  return out;
};
const segProgress = (segs, n, shares) => {  // stage runs -> per-frame progress (stage_progress.py, fixed v6 shares)
  const start = shares.map((_, i) => shares.slice(0, i).reduce((x, y) => x + y, 0)), p = new Array(n).fill(null);
  for (const [a, b, g] of segs || []) if (g >= 0) for (let f = a; f < b && f < n; f++) p[f] = start[g] + shares[g] * (f - a) / (b - a);
  return p;
};
const JUMP = 0.1;  // ponytail: a progress step > 0.1 in one frame counts as a jump; tune once real progpred evals exist
const valueJumps = v => { const out = []; if (v) for (let f = 1; f < v.length; f++) if (v[f] != null && v[f - 1] != null && Math.abs(v[f] - v[f - 1]) > JUMP) out.push(f); return out; };

async function pageStage(q, view, tools) {
  let ids = (q.ds ? q.ds.split(',') : LS.get('eval_ds', [])).filter(i => G.by[i] && G.by[i].eval);  // the eval page's selection
  const setIds = (v, fromPicker) => { ids = v; LS.set('eval_ds', ids); setQuery({ds: ids.join(',')}); if (!fromPicker) picker('multi', ids, d => d.eval, setIds); draw(); };
  picker('multi', ids, d => d.eval, setIds);
  let src = LS.get('stage_src', 'live');
  tools.innerHTML = `<select id="ssrc" title="模型阶段来源"><option value="live">评测时的模型输出（stages.csv）</option>
    <option value="offline">同一模型离线重放（stages_offline.csv）</option></select><span class="legend" id="sleg"></span><span class="legend"><span><i style="background:var(--ink);height:2px"></i>规则进度</span>
    <span><i style="background:var(--h);height:2px"></i>模型进度</span><span><b style="color:var(--bad)">▼</b>倒退</span><span><b style="color:var(--orange)">▲</b>跳阶段 / 进度跳变</span><span>实心 = 模型，空心 = 规则</span>
    <span><i style="background:var(--ink);height:4px"></i>夹住（A 深 / B 浅）</span><span><i style="border:2px solid var(--bad);background:none"></i>与夹爪矛盾</span><span><i style="background:#8886"></i>结束后</span></span>`;
  $('#ssrc').value = src;
  $('#ssrc').onchange = ev => { src = ev.target.value; LS.set('stage_src', src); draw(); };
  tools.insertAdjacentHTML('afterbegin', `<label>试次 <select id="sfil"><option value="">全部</option><option value="label">标签≠规则</option>
    <option value="rgrip">规则≠夹爪</option><option value="pgrip">模型≠夹爪</option><option value="pr">模型≠规则</option><option value="back">中途回到开头</option></select></label>`);
  let fil = LS.get('stage_fil', '');
  $('#sfil').value = fil;
  $('#sfil').onchange = ev => { fil = ev.target.value; LS.set('stage_fil', fil); rows.forEach(show); counts(); };
  const rows = [];
  G.cleanup.push(() => rows.forEach(r => r.ro.disconnect()));
  const top = segs => Math.max(-1, ...(segs || []).filter(q => q[2] >= 0).map(q => q[2]));
  // back to A前往 / A对位 from a held stage (A抓着 .. B放下): a failure and a new try. Not the start-up "复位" guess of some models
  const backToStart = segs => { const st = stableSegs(segs); return segMarks(segs).some(([f, k]) => {
    const i = st.findIndex(q => q[0] === f), prev = i > 0 ? st[i - 1][2] : -1;
    return k === 'back' && i > 0 && st[i][2] <= 1 && prev >= 3 && prev <= 7;
  }); };
  const flags = row => {
    const e = row.e, end = e.end ?? e.n, r = arr(row.rule, end), p = arr(e.pred, end);
    let same = 0, both = 0;
    for (let f = 0; f < end; f++) if (r[f] >= 0 && p[f] >= 0) { both++; same += r[f] === p[f]; }
    row.bad_rule = against(row, row.rule);
    row.bad_pred = against(row, e.pred);
    return {label: !!row.rule && (e.success ? top(row.rule) < 8 : top(row.rule) === 8), rgrip: row.bad_rule.length > 0,
            pgrip: row.bad_pred.length > 0, pr: both > 0 && same / both < 0.8, back: [row.rule, e.pred].some(sg => sg && backToStart(sg))};
  };
  const show = row => { row.f = flags(row); row.div.style.display = !fil || row.f[fil] ? '' : 'none'; };
  const counts = () => $$('.panel[data-id]', view).forEach(box => {
    const rs = rows.filter(r => r.id === box.dataset.id), k = rs.filter(r => r.div.style.display !== 'none').length;
    $('.shown', box).innerHTML = fil ? facts([['筛出', `${k}/${rs.length}`]]) : '';
  });
  async function draw() {
    rows.splice(0).forEach(r => r.ro.disconnect());
    view.innerHTML = ids.length ? '' : state('none');
    const data = [];
    for (const id of ids) {
      const box = el(`<div class="panel"><h3>${esc(short(id))}</h3>${state('loading')}</div>`);
      view.append(box);
      try { data.push([box, ...await Promise.all([api('/api/stageview?id=' + encodeURIComponent(id) + '&src=' + src), episodeInfo(id),
                                                  api('/api/eval?id=' + encodeURIComponent(id)).catch(() => null)])]); }
      catch (e) { box.innerHTML = `<h3>${esc(short(id))}</h3>${errLine(e)}`; }
    }
    if (!data.length) return;
    const names = data[0][1].names, sumBox = el('<div class="panel"><h3>模型对比</h3><div class="tb"></div></div>');
    view.prepend(sumBox);
    $('#sleg').innerHTML = stageLegend(names);
    const N = Math.max(...data.flatMap(([, d]) => d.episodes.map(e => e.n)));  // one time axis for every row
    let queue = Promise.resolve();  // fine9 recompute decodes wrist videos: one episode at a time
    for (const [box, d, info] of data) {
      const back = (k) => d.episodes.reduce((s, e) => s + segMarks(e[k]).filter(m => m[1] === 'back').length, 0);
      box.dataset.id = d.id;
      box.innerHTML = `<h3>${esc(short(d.id))}<span class="shown"></span>${facts([[d.episodes.length + ' 条'],
        ['规则阶段', d.has_log ? (src === 'offline' ? 'stages_offline.csv' : 'stages.csv') : '离线重算'],
        src === 'offline' && !d.has_log && ['没有 stages_offline.csv', null, 'bad'],
        ['结束', d.has_end ? 'episode_end.csv' : d.has_log ? '现算' : '未标注', !d.has_end && !d.has_log && 'bad'],
        d.has_log && ['模型倒退', back('pred'), 'bad']])}</h3><div class="srows"></div>`;
      const list = d.episodes.map(e => ({...info[e.ep], ...e, id: d.id, marks: e.end == null ? {} : {keep: [0, e.end]},
        title: `<span class="chip ${e.success ? 'ok' : 'bad'}">${e.success ? '成功' : '失败'}</span> 结束 ${e.end == null ? '未标注' : sec(e.end) + ' 秒（' + e.how + '）'} · 录制 ${sec(e.n)} 秒`}));
      d.episodes.forEach((e, k) => {
        const r = el(`<div class="srow"><div class="slab"><b>T${e.ep + 1}</b> <span class="chip ${e.success ? 'ok' : 'bad'}">${e.success ? '✓' : '✗'}</span>
          <span title="结束（${e.how}${e.marked ? '' : '，未写入 episode_end.csv'}）/ 录制">${e.end == null ? '–' : (e.end / FPS).toFixed(1)} / ${(e.n / FPS).toFixed(1)} s</span><span class="cnt"></span></div><canvas></canvas></div>`);
        $('.srows', box).append(r);
        const row = {id: d.id, e, div: r, cv: $('canvas', r), rule: e.live, ro: new ResizeObserver(() => paint(row))};
        rows.push(row); row.ro.observe(r); show(row);
        if (!row.rule) queue = queue.then(() => getStages(d.id, e.ep, 'fine9').then(s => { row.rule = s.segs; show(row); counts(); paint(row); summary(); }).catch(err => { row.err = err.message; paint(row); }));
        const at = ev => { const b = row.cv.getBoundingClientRect(); return Math.round((ev.clientX - b.left) / b.width * N); };
        row.cv.onmousemove = ev => {
          const f = at(ev); if (f >= e.n) return tip(ev, '');
          const run = segs => { const s = (segs || []).find(([a, b]) => f >= a && f < b); return s && s[2] >= 0 ? names[s[2]] : '–'; };
          const pr = e.prob && e.prob[f], pg = e.progress && e.progress[f];
          tip(ev, `${sec(f)} 秒${e.end != null && f >= e.end ? '（结束后）' : ''}\n规则 ${run(row.rule)}` + (e.pred ? `\n模型 ${run(e.pred)}` : '') +
            (pr != null ? ` p=${pr.toFixed(2)}` : '') + (pg != null ? `\n模型进度 ${pg.toFixed(2)}` : '') + '\n点击播放');
        };
        row.cv.onmouseleave = ev => tip(ev, '');
        row.cv.onclick = ev => openModal(list, k, Math.min(at(ev), e.n - 1));
      });
    }
    counts();
    summary();
    function summary() {  // one line per model: success, how far trials get, time, going back, model vs rule agreement
      const per = (rs, k) => rs.length ? rs.reduce((t, r) => t + segMarks(k(r)).filter(m => m[1] === 'back').length, 0) / rs.length : null;
      const at = (segs, n) => { const a = new Int8Array(n).fill(-1); for (const [x, y, g] of segs || []) a.fill(g, x, Math.min(y, n)); return a; };
      const out = data.map(([box, d, , ev]) => {
        const rs = rows.filter(r => r.id === d.id), n = rs.length, ok = rs.filter(r => r.e.success).length, ready = rs.filter(r => r.rule);
        const t = rs.filter(r => r.e.success && r.e.end != null).map(r => r.e.end / FPS).sort((a, b) => a - b);
        const withPred = rs.filter(r => r.e.pred && r.rule);
        let same = 0, both = 0;
        withPred.forEach(r => { const end = r.e.end ?? r.e.n, a = at(r.rule, end), b = at(r.e.pred, end); for (let f = 0; f < end; f++) if (a[f] >= 0 && b[f] >= 0) { both++; same += a[f] === b[f]; } });
        const bar = (v, col) => `<svg width="60" height="8" style="vertical-align:middle"><rect width="60" height="8" rx="2" fill="var(--soft)"/><rect width="${60 * v}" height="8" rx="2" fill="${col}"/></svg>`;
        return {box, id: d.id, n, ok, funnel: funnelMini(ev && ev.stages),
          time: t.length ? t[t.length >> 1] : null, mean: t.length ? t.reduce((a, b) => a + b, 0) / t.length : null, tmin: t[0], tmax: t[t.length - 1],
          rback: per(ready, r => r.rule), pback: withPred.length ? per(withPred, r => r.e.pred) : null,
          agree: both ? same / both : null, bar};
      });
      table($('.tb', sumBox), out, [
        ['id', '模型', r => `<span class="nm" title="${esc(r.id)}">${esc(short(r.id))}</span>`],
        ['ok', '成功', r => `${r.bar(r.n ? r.ok / r.n : 0, 'var(--ok)')} <b>${r.ok}</b>/${r.n}`, r => r.n ? r.ok / r.n : 0],
        ['funnel', '阶段漏斗', r => r.funnel, r => r.ok, '柱高 = 走到该阶段的占比'],
        ['mean', '成功试次平均用时', r => r.mean == null ? '–' : `<b>${r.mean.toFixed(1)}</b> s <span class="mute">中位 ${r.time.toFixed(1)} · ${r.tmin.toFixed(1)}–${r.tmax.toFixed(1)}</span>`, r => r.mean],
        ['rback', '规则倒退 / 条', r => r.rback == null ? '–' : `<b style="color:${r.rback ? 'var(--bad)' : 'inherit'}">${r.rback.toFixed(1)}</b>`, r => r.rback],
        ['pback', '模型倒退 / 条', r => r.pback == null ? '<span class="mute">无输出</span>' : `<b style="color:${r.pback ? 'var(--bad)' : 'inherit'}">${r.pback.toFixed(1)}</b>`, r => r.pback],
        ['agree', '模型 = 规则', r => r.agree == null ? '<span class="mute">无输出</span>' : `${r.bar(r.agree, 'var(--h)')} ${(100 * r.agree).toFixed(0)}%`, r => r.agree],
      ], r => r.box.scrollIntoView({behavior: 'smooth'}));
    }
    function paint(row) {
      const {e, cv} = row, W = cv.clientWidth, H = 84, dpr = devicePixelRatio || 1;
      if (!W) return;
      cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + 'px';
      const c = cv.getContext('2d'), x = f => f / N * W, css = getComputedStyle(document.body), col = k => css.getPropertyValue(k);
      const shares = data[0][1].shares, B1 = [0, 12], G1 = [14, 18], B2 = [20, 32], P = [36, H - 2], py = v => P[1] - v * (P[1] - P[0]);
      c.scale(dpr, dpr);
      c.fillStyle = col('--soft'); c.fillRect(0, 0, x(e.n), H);
      c.strokeStyle = '#8882'; c.lineWidth = 1;
      c.fillStyle = col('--mute'); c.font = '9px system-ui'; c.textBaseline = 'top';
      for (let s = 5 * FPS; s < e.n; s += 5 * FPS) { c.beginPath(); c.moveTo(x(s), 0); c.lineTo(x(s), H); c.stroke(); c.fillText(s / FPS + 's', x(s) + 2, P[0]); }  // every 5 s
      [0.25, 0.5, 0.75].forEach(v => { c.beginPath(); c.moveTo(0, py(v)); c.lineTo(x(e.n), py(v)); c.stroke(); });
      const band = (segs, [y0, y1]) => { for (const [a, b, g] of segs || []) if (g >= 0) { c.fillStyle = col(`--s${g % 10 + 1}`); c.fillRect(x(a), y0, x(b) - x(a), y1 - y0); } };
      band(row.rule, B1); band(e.pred, B2);
      const gm = row.g || (row.g = gripMasks(e));  // grippers holding: A dark, B light; red = a stage the grippers contradict
      for (const [a, b, k] of e.grip || []) { c.fillStyle = col('--ink'); c.globalAlpha = k === gm.armA ? 0.9 : 0.35; c.fillRect(x(a), G1[0], x(b) - x(a), G1[1] - G1[0]); }
      c.globalAlpha = 1; c.strokeStyle = col('--bad'); c.lineWidth = 2;
      (row.bad_rule || []).forEach(([a, b]) => c.strokeRect(x(a) + 1, B1[0] + 1, x(b) - x(a) - 2, B1[1] - B1[0] - 2));
      (row.bad_pred || []).forEach(([a, b]) => c.strokeRect(x(a) + 1, B2[0] + 1, x(b) - x(a) - 2, B2[1] - B2[0] - 2));
      if (e.prob) { c.fillStyle = col('--soft'); e.prob.forEach((p, f) => { if (p != null && p < 1) { c.globalAlpha = 1 - p; c.fillRect(x(f), B2[0], x(f + 1) - x(f) + .5, B2[1] - B2[0]); } }); c.globalAlpha = 1; }  // faint = unsure
      c.fillStyle = col('--mute'); c.font = '10px system-ui'; c.textBaseline = 'middle';
      if (!row.rule) c.fillText(row.err ? '阶段计算失败：' + row.err : '计算阶段中…', 4, 6);
      if (!e.pred) c.fillText('（没有模型阶段输出）', 4, 26);
      const line = (p, color, w) => {
        c.strokeStyle = color; c.lineWidth = w; c.beginPath(); let on = false;
        p.forEach((v, f) => { if (v == null) { on = false; return; } on ? c.lineTo(x(f + .5), py(v)) : c.moveTo(x(f + .5), py(v)); on = true; });
        c.stroke();
      };
      line(segProgress(row.rule, e.n, shares), col('--ink'), 1.3);
      const mp = e.progress || (e.pred ? segProgress(e.pred, e.n, shares) : null);  // *-progpred: its own output; else from its stages
      if (mp) line(mp, col('--h'), 1.6);
      // marks sit on the bottom edge of the progress plot: filled = model, hollow = rule
      const tri = (f, up, color, fill) => {
        const X = x(f), y = H - 9; c.beginPath();
        if (up) { c.moveTo(X, y); c.lineTo(X - 5, y + 8); c.lineTo(X + 5, y + 8); } else { c.moveTo(X, y + 8); c.lineTo(X - 5, y); c.lineTo(X + 5, y); }
        c.closePath(); if (fill) { c.fillStyle = color; c.fill(); } else { c.strokeStyle = color; c.lineWidth = 1.5; c.stroke(); }
      };
      const cnt = {back: 0, skip: 0};
      [[row.rule, false], [e.pred, true]].forEach(([segs, fill]) => segMarks(segs).forEach(([f, k]) => { cnt[k]++; tri(f, k === 'skip', col(k === 'back' ? '--bad' : '--orange'), fill); }));
      if (e.progress) valueJumps(e.progress).forEach(f => { cnt.skip++; tri(f, true, col('--orange'), true); });
      if (e.end != null) {  // after the task end: greyed, not cut
        c.fillStyle = '#8886'; c.fillRect(x(e.end), 0, x(e.n) - x(e.end), H);
        c.strokeStyle = col('--ink'); c.setLineDash([3, 2]); c.beginPath(); c.moveTo(x(e.end), 0); c.lineTo(x(e.end), H); c.stroke(); c.setLineDash([]);
      }
      $('.cnt', cv.parentNode).innerHTML = (cnt.back ? ` <b style="color:var(--bad)">▼${cnt.back}</b>` : '') + (cnt.skip ? ` <b style="color:var(--orange)">▲${cnt.skip}</b>` : '');
    }
  }
  draw();
}
// =====================================================================================================
// boot
// =====================================================================================================

// ---------- models: docs/models.csv (docs/workflows/sync/models.py), one row per model on HF ----------
// What it is, what trained it, its evals. A training set / eval that is on this machine links to its page; the rest is grey.
async function pageModels(q, view, tools) {
  const [{rows}, B] = await Promise.all([api('/api/models'), api('/api/model_batches')]);
  let E = {};  // eval id -> its history row (total, stages), for the evals that are on this machine
  tools.innerHTML = '<select id="mb"></select> <input id="mq" placeholder="筛选：名字、说明、训练集" style="width:220px"> <button id="badd">新增一批</button>';
  view.innerHTML = `<div class="panel models batches"><h3>每批模型</h3><div class="tb"></div></div>
    <div class="panel models" id="hist"><h3>模型总表${facts([[rows.length + ' 个']])}</h3><div class="tb"></div></div>`;
  // the user's notes (docs/model_batches.csv): every cell editable, saved when it loses focus
  const bp = $('.batches', view), nb = 6;  // editable columns per row
  const drawBatches = () => {
    const sel = $('#mb').value;
    $('#mb').innerHTML = '<option value="">全部批次</option>' + B.rows.map((r, i) => `<option value="${i}">${esc(r.batch_zh || '（未命名）')}</option>`).join('');
    $('#mb').value = sel < B.rows.length ? sel : '';
    const stale = B.rows.reduce((n, r) => n + ['batch', 'what', 'why', 'result'].filter(k => r[k + '_zh'] && !r[k + '_en']).length, 0);
    $('h3', bp).innerHTML = '每批模型' + facts([[B.rows.length + ' 批'], stale && ['英文待补', stale + ' 格']]);
    B.rows.forEach((r, i) => r._i = i);
    const ed = k => r => `<div class="ed" contenteditable="plaintext-only" data-i="${r._i}" data-c="${k}">${esc(r[k])}</div>`;
    table($('.tb', bp), B.rows, [
      ['batch_zh', '批次', ed('batch_zh')], ['dates', '时间', ed('dates')],
      ['models', '模型', ed('models'), null, '空格分隔的模型名；工具栏选这一批，下面的总表只显示它们'],
      ['what_zh', '做了什么', ed('what_zh')], ['why_zh', '为什么', ed('why_zh')], ['result_zh', '结果', ed('result_zh')],
    ], null);
  };
  bp.addEventListener('focusout', async ev => {
    const c = ev.target.closest('.ed'); if (!c) return;
    const i = +c.dataset.i, k = c.dataset.c, text = c.innerText.trim(), next = ev.relatedTarget && ev.relatedTarget.closest('.ed');
    if (text === B.rows[i][k]) return;
    try {
      B.rows = (await api('/api/model_batches', {i, col: k, text})).rows; drawBatches(); draw(); status('已保存');
      if (next) { const n = $(`.ed[data-i="${next.dataset.i}"][data-c="${next.dataset.c}"]`, bp); n && n.focus(); }  // redraw replaced the cell Tab went to
    }
    catch (e) { status('保存失败：' + e.message, 1); }
  });
  $('#badd').onclick = async () => {
    try { B.rows = (await api('/api/model_batches', {i: null})).rows; drawBatches(); $$('.ed', bp).at(-nb).focus(); }
    catch (e) { status('新增失败：' + e.message, 1); }
  };
  const link = (id, page, text) => G.by[id] ? `<a href="#${page}?ds=${encodeURIComponent(id)}">${esc(text)}</a>` : `<span class="mute">${esc(text)}</span>`;
  const evals = r => (r.eval ? r.eval.split('; ') : []).map(e => { const [nr, kn] = e.split(' '), id = nr.split('@')[0];
    return link(id, 'eval', id.slice(5 + r.model.length).replace(/^_/, '') || '评测') + ` <b>${esc(kn)}</b>`; }).join('<br>');
  const rate = r => { const m = /(\d+)\/(\d+)/.exec(r.eval || ''); return m && +m[2] ? m[1] / m[2] : null; };  // of its first eval
  const own = r => E['eval-' + r.model] || {};
  const draw = () => { const s = $('#mq').value.trim().toLowerCase(), b = B.rows[$('#mb').value];
    const only = b && new Set(b.models.split(/\s+/));
    table($('.tb', $('#hist')), rows.filter(r => (!s || (r.model + r.note_zh + r.dataset).toLowerCase().includes(s)) && (!only || only.has(r.model))), [
      ['model', '模型', r => `<b>${esc(r.model)}</b>`],
      ['note_zh', '说明', r => esc(r.note_zh)],
      ['dataset', '训练集', r => link(r.dataset, 'review', r.dataset) + (r.data_rev ? ` <span class="mute">@${esc(r.data_rev)}</span>` : ''), null, '@ 后面是训练时的 HF revision'],
      ['steps', '步数', r => r.steps ? r.steps / 1000 + 'K' : '', r => +r.steps],
      ['git', '代码', r => `<span class="mute">${esc(r.git)}</span>`, null, '训练用的 git 提交'],
      ['wandb', 'W&B', r => r.wandb ? `<a target="_blank" href="https://wandb.ai/wwqcleverghost/${esc(r.wandb.replace('/', '/runs/'))}">曲线</a>` : ''],
      ['eval', '评测', evals, rate, '成功数 / 试次数；按第一个评测的成功率排序'],
      ['total', '总分', r => own(r).total ? ciBar(own(r).total, 80) : '', r => own(r).total && own(r).total[0], '0.5 完成度 + 0.5 质量'],
      ['funnel', '阶段漏斗', r => own(r).stages ? funnelMini(own(r).stages) : '', r => own(r).stages && own(r).stages[8].k, '每根柱 = 进入该阶段的试次占比，悬停看 通过 / 进入'],
    ], null); };
  $('#mq').oninput = draw; $('#mb').onchange = draw;
  drawBatches(); draw();
  historyRows('eval', h => { E = Object.fromEntries(h.rows.map(x => [x.id, x])); draw(); });
}

const PAGES = {review: pageReview, batch: pageBatch, quality: pageQuality, models: pageModels, eval: pageEval, stage: pageStage, curate: pageQuality};  // #curate: old links
async function show() {
  G.cleanup.splice(0).forEach(f => f());
  clearTimeout(G.buildT); clearTimeout(G.histT);
  $('#builds') && $('#builds').remove();
  $('#modal').open && $('#modal').close();
  const {page, q} = route(), my = G.nav = (G.nav || 0) + 1;
  $$('.tabs a').forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + page));
  const view = $('#view'), tools = $('#tools');
  view.innerHTML = ''; view.style.cssText = ''; tools.innerHTML = '';
  $('#picker').innerHTML = ''; status(''); showInfo([]); $('.helppop') && $('.helppop').remove();  // shared slots start empty on every page
  try { await (PAGES[page] || pageReview)(q, view, tools); } catch (e) { if (my === G.nav) { console.error(e); view.innerHTML = errLine(e); } }  // a page the user already left stays silent
}
window.addEventListener('hashchange', show);
document.addEventListener('keydown', ev => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(ev.target.tagName) || ev.target.isContentEditable) return;
  const k = RATES.indexOf(G.rate);
  if (ev.key === '>' || ev.key === '.') setRate(RATES[Math.min(RATES.length - 1, k + 1)]);
  else if (ev.key === '<' || ev.key === ',') setRate(RATES[Math.max(0, k - 1)]);
});
(async () => {
  G.rate = RATES.includes(LS.get('rate', 1)) ? LS.get('rate', 1) : 1;
  $('#rate').innerHTML = RATES.map(r => `<option value="${r}" ${r === G.rate ? 'selected' : ''}>${r}×</option>`).join('');
  $('#rate').onchange = ev => setRate(+ev.target.value);
  G.stage = LS.get('stage', '');
  G.stageEdit = LS.get('stage_edit', false);
  $('#stageEdit').checked = G.stageEdit;
  $('#stageEdit').onchange = ev => { G.stageEdit = ev.target.checked; LS.set('stage_edit', G.stageEdit); allCurves.forEach(c => c.draw()); };
  $('#help').onclick = ev => { ev.stopPropagation(); toggleHelp(); };
  api('/api/stage_rules').then(rules => {
    if (!rules[G.stage]) G.stage = '';
    $('#stage').innerHTML = '<option value="">关</option>' + Object.entries(rules).map(([k, r]) =>
      `<option value="${k}" title="${esc(r.desc)}" ${k === G.stage ? 'selected' : ''}>${k} · ${r.names.length} 阶段</option>`).join('');
    $('#stage').onchange = ev => { G.stage = ev.target.value; LS.set('stage', G.stage); allCurves.forEach(c => c.loadStages()); };
    allCurves.forEach(c => c.loadStages());
  }).catch(e => status('阶段规则：' + e.message, 1));
  try {
    const r = await api('/api/datasets');
    G.ds = r.datasets; G.git = r.git; G.by = Object.fromEntries(G.ds.map(d => [d.id, d]));
  } catch (e) { status('读不到数据集列表：' + e.message, 1); }
  show();
})();
