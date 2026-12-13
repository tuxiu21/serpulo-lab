"use strict";
const $ = id => document.getElementById(id);
const esc = x => String(x ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
const paths = {
  network: "M9 3h6v6H9zM3 16h6v5H3zM15 16h6v5h-6zM12 9v4M6 16v-3h12v3",
  lead: "M12 3 3 8v9l9 5 9-5V8zM3 8l9 5 9-5M12 13v9M7.5 5.5l9 5",
  worker: "M12 2 2 7l10 5 10-5zM2 12l10 5 10-5M2 17l10 5 10-5",
  chart: "M4 20V11M10 20V4M16 20v-6M22 20V7",
  pause: "M8 5v14M16 5v14", play: "M6 4v16l14-8z", down: "m6 9 6 6 6-6",
  target: "M21 12a9 9 0 1 1-9-9M17 12a5 5 0 1 1-5-5M12 12 22 2m-5 1v4h4",
  game: "M6 6h12q3 0 4 11 0 4-4 1l-3-3H9l-3 3q-4 3-4-1Q3 6 6 6zm0 5h4m-2-2v4m7-2h.1m2.9-1h.1",
  room: "M8 3h8m-6 0v7l-6 9q-1 2 2 2h12q3 0 2-2l-6-9V3M7 15h10",
  code: "m8 7-5 5 5 5m8-10 5 5-5 5M14 4l-4 16",
  shell: "M4 5l7 7-7 7m9-1h7", eye: "M2 12Q12-3 22 12 12 27 2 12zM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  note: "M6 3h9l4 4v14H6zM14 3v5h5M9 12h7m-7 4h4",
  alert: "M12 3 2 20h20zM12 9v4m0 3v.2", clock: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2",
  expand: "M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5", shrink: "M4 9h5V4m11 5h-5V4M9 20v-5H4m16 0h-5v5",
  pulse: "M2 12h5l3-8 5 16 3-8h4", check: "m4 12 5 5L20 6",
};
function icon(which) {
  return `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[which] || paths.pulse}"/></svg>`;
}

const tools = new Map(Object.entries({
  shell:"执行沙箱命令", read:"读取工作区文件", write:"写入文件", edit:"修改代码", delete:"删除文件",
  game_spec:"查阅游戏规则", source:"查阅游戏源码", room:"开启实验室", close_room:"关闭实验室",
  game:"操作实验室", run:"试跑玩家策略", practice:"自主试训", remember:"记录研究发现", report:"提交交接报告",
  recall:"检索记忆", inspect:"检查项目文件", adopt:"导入项目文件", delegate:"委派分脑", submit:"提交独立评测",
  invalid:"调用无效", evaluation:"独立评测", checkpoint:"保存工作区", interrupted:"会话中断",
  starting:"启动中", paused:"已暂停", decision:"玩家意图", reason:"请求模型判断", reason_start:"异步请求判断",
  reason_poll:"查询判断结果", build:"建造", mine:"采矿", move:"移动", aim:"瞄准", break:"拆除", command:"指挥单位",
  stop:"停止动作", config:"配置", rotate:"旋转建筑", withdraw:"取出物品", deposit:"存入物品", self:"观察自身",
  buildings:"观察建筑", building:"查询建筑", units:"观察单位", catalog:"查询目录", area:"观察区域",
  world:"读取地图数据", block:"查询建筑规格", sense:"读取传感器", packets:"读取数据包", canBuild:"检查建造条件",
}));
const phases = new Map(Object.entries({model:"等待模型返回", starting:"准备工作区", handoff:"生成交接报告", evaluating:"独立评测中"}));
const outcomes = new Map(Object.entries({win:"获胜", loss:"失败", timeout:"到达时限", promoted:"晋级", rejected:"未晋级",
  interrupted:"中断", invalid:"策略无效", inconclusive:"未决"}));
const reads = "self units buildings area building block catalog sense packets world canBuild".split(" ");
const label = name => tools.get(name) || name || "等待记录";
const verdict = name => outcomes.get(name) || name || "无结果";
const time = value => value ? new Date(value).toLocaleTimeString("zh-CN", {hour12:false}) : "—";
const dated = value => value ? new Date(value).toLocaleString("zh-CN", {month:"2-digit", day:"2-digit", hour:"2-digit", minute:"2-digit", hour12:false}) : "—";
const seconds = n => Number.isFinite(n) ? (n < .1 ? "<0.1" : Number(n.toFixed(1))) + "s" : "—";
const elapsed = n => n >= 60 ? `${Math.floor(n/60)}分${Math.floor(n%60)}秒` : `${Math.max(0,Math.floor(n))}秒`;
const pct = n => Number.isFinite(n) ? Number((n*100).toFixed(2)) + "%" : "—";
const meter = (n,total) => total ? `<div class="meter"><i style="width:${Math.max(0,Math.min(100,100*n/total))}%"></i></div>` : "";
const projectTitle = p => p.name === "lead" ? "主脑 · lead" : "分脑 · " + p.name;
const streamTitle = f => (f.kind === "room" ? "实验室" : "试训 " + f.arena) + " · " + (f.owner || f.id.slice(-5));
const agentIcon = p => p.name === "lead" ? "lead" : "worker";
const feedIcon = f => f.kind === "room" ? "room" : "game";
const currentStep = p => p.activity?.step ?? p.events.filter(e => e.session === p.sessions).at(-1)?.step ?? 0;
const stepText = p => currentStep(p) + (p.budget ? "/" + p.budget : "");
function phase(p) {
  const a = p.activity;
  if (a) return phases.get(a.phase) || "执行中 · " + label(a.tool);
  if (!data.controller) return "控制器离线";
  return p.last === "interrupted" ? "会话中断" : "最近 · " + label(p.last);
}
const badge = (text,cls="") => `<span class="badge ${cls}">${esc(text)}</span>`;
const charsLabel = n => n >= 1000 ? Number((n/1000).toFixed(1)) + "k 字" : n + " 字";
const side = source => ({source, tab:null, session:0, failures:false});
const panes = {left:side("lead"), right:side("auto")};
const thoughtOpen = new Set();
const thoughtCache = new Map();
const thoughtKey = (project, session, step) => `${project}:s${session}-${step}`;
let data, paused = false, offline = false, zoom = "", chartMode = "model", inFlight = false;
$("network-title").insertAdjacentHTML("afterbegin", icon("network"));
$("analysis-title").insertAdjacentHTML("afterbegin", icon("chart"));
const lead = () => data.projects.find(p => p.name === "lead") || data.projects[0];
const feedKey = f => "feed:" + f.id;
function sourceFor(view) {
  if (view.source === "auto") {
    const worker = data.projects.find(p => p.name !== "lead" && p.activity);
    if (worker) return worker;
    if (data.feeds[0]?.live) return data.feeds[0];
    if (lead().notes.length) return lead();
    return data.feeds[0] || lead();
  }
  if (view.source === "player") return data.feeds[0] || lead();
  return data.projects.find(p => p.name === view.source) || data.feeds.find(f => feedKey(f) === view.source);
}
const isNote = n => ["report","remember"].includes(n.kind);
function tabFor(view, item) {
  if (item.kind) return view.tab ?? "actions";
  if (view.tab) return view.tab;
  if (view.source === "auto" && item === lead()) {
    return item.notes.some(isNote) ? "notes" : item.notes.length ? "results" : "steps";
  }
  return "steps";
}
function drawOverview() {
  const u = data.usage;
  const cost = u.session ? `<span title="最近一次已结算主脑会话，含分脑">#${esc(u.session)} 用量 <b>${(u.input_tokens+u.output_tokens).toLocaleString()} tokens</b></span>` : "";
  const status = !data.controller ? "控制器离线" : data.projects.some(p => p.activity) ? "研究中" : "暂无活动记录";
  $("overview").innerHTML = `<div class="goal">${icon("target")}<span>长期目标</span>在陌生的塞普罗中等难度进攻地图上获胜</div>
    <div class="context">${cost}${badge(data.profile)}<span>${status}</span></div>`;
  if (data.debug_port) {
    const link = new URL("/", location.href);
    link.port = data.debug_port;
    $("debug").href = link.href;
    $("debug").hidden = false;
  }
  $("scope").textContent = `${data.project_count > data.projects.length ? "最近 " + data.projects.length + " 个项目 · " : ""}每 2 秒更新 · 浏览器本地时间`;
}
function makeNode(item) {
  const feed = !!item.kind, title = feed ? streamTitle(item) : projectTitle(item);
  const active = feed ? item.live : item.activity;
  const type = feed ? feedIcon(item) : agentIcon(item);
  const caption = feed ? (item.live ? "进行中" : "最近记录") + (item.arena ? " · " + (item.live ? elapsed(item.t||0) : verdict(item.outcome)) : "") : phase(item);
  const selected = Object.keys(panes).filter(s => sourceFor(panes[s]) === item).map(s => s === "left" ? "左" : "右").join(" / ");
  return `<button class="node ${type} ${selected?"chosen":""}" data-pick="${esc(feed?feedKey(item):item.name)}" title="${esc(title)}">
    <span class="glyph">${icon(type)}</span>
    <span class="node-body"><strong>${esc(title)}</strong>
      <span class="sub">${active?'<i class="lamp"></i>':""}${esc(caption)}</span>
      ${feed ? (item.live ? meter(item.t||0,item.seconds):"") : meter(currentStep(item),item.budget)}
    </span><span class="node-side">${selected?badge(selected):""}${feed?"":esc(stepText(item))}</span></button>`;
}
function drawTree() {
  const workers = data.projects.filter(p => p !== lead());
  $("team").textContent = workers.length ? workers.filter(p => p.activity).length + " 个分脑活跃" : "尚未委派分脑";
  const branch = node => `<div class="branch">${node}</div>`;
  const children = owner => data.feeds.filter(f => (f.owner || "lead") === owner).map(f => branch(makeNode(f))).join("");
  const graph = makeNode(lead()) + workers.map(p => branch(makeNode(p) + children(p.name))).join("") + children(lead().name);
  $("tree").innerHTML = graph;
}
function drawChart() {
  const p = sourceFor(panes.left).kind ? lead() : sourceFor(panes.left);
  const training = chartMode === "practice";
  const rows = (training ? p.notes.filter(n => n.kind === "practice" && Number.isFinite(n.progress)) :
    p.events.filter(e => e.session === (panes.left.session || p.sessions))).slice(-24);
  $("analysis-owner").textContent = p.name + (training ? "" : " · #" + (panes.left.session || p.sessions));
  const tabs = `<div class="switch">${[["model","模型耗时"],["practice","试训得分"]].map(([k,name]) =>
    `<button data-chart="${k}" aria-pressed="${chartMode===k}">${name}</button>`).join("")}</div>`;
  if (!rows.length) {
    $("chart").innerHTML = tabs + `<div class="blank">${training?"暂无已计分的试训":"等待本次会话的首个工具结果"}</div>`;
    return;
  }
  const nums = rows.map(r => training ? r.progress : r.model_seconds || 0);
  const max = Math.max(...nums);
  const format = n => training ? String(n) : seconds(n);
  const bars = rows.map((e,i) => {
    const text = (training ? dated(e.time) + " · " + verdict(e.outcome) : "第 " + e.step + " 步 · " + label(e.tool)) + " · " + format(nums[i]);
    return `<button class="bar-hit ${e.ok===false?"failed":""}" data-jump="${esc(training?e.time:e.step)}" title="${esc(text)}" aria-label="${esc(text)}">
      <i style="height:${Math.max(4,100*nums[i]/(max||1))}%"></i></button>`;
  }).join("");
  const stat = (key, value) => `<span>${key}<b>${esc(value)}</b></span>`;
  $("chart").innerHTML = tabs + `<div class="plot">${bars}</div>
    <div class="axis"><span>${training?dated(rows[0].time):"第 "+rows[0].step+" 步"}</span>
      <span>${rows.length===1?"":training?dated(rows.at(-1).time):"第 "+rows.at(-1).step+" 步"}</span></div>
    <div class="stats">${training ? stat("最近",nums.at(-1))+stat("最高",max)+stat("胜场",rows.filter(e=>e.outcome==="win").length+"/"+rows.length)
    : stat("模型合计",elapsed(nums.reduce((a,b)=>a+b,0)))+stat("最长",format(max))+stat("工具失败",rows.filter(e=>!e.ok).length+"/"+rows.length)}</div>`;
}

const opt = (value,text,selected) => `<option value="${esc(value)}" ${value===selected?"selected":""}>${esc(text)}</option>`;
function panelHead(view, item, id) {
  const type = item.kind ? feedIcon(item) : agentIcon(item);
  const title = item.kind ? streamTitle(item) : projectTitle(item);
  const auto = view.source === "auto";
  const select = (key,name) => opt(key, name, view.source);
  const options = select("auto", "自动跟随动态") + data.projects.map(p => select(p.name, projectTitle(p))).join("") +
    (data.feeds.length ? select("player","跟随最近对局") : "") +
    data.feeds.map(f => select(feedKey(f),streamTitle(f)+" · "+(f.live?"进行中":f.id.slice(-5)))).join("");
  const action = zoom ? "恢复双栏" : "展开此栏";
  return `<div class="heading">
    <label class="source"><span class="glyph">${icon(type)}</span><b>${esc(title)}</b>${icon("down")}
      <select aria-label="${id==="left"?"左":"右"}栏数据源" class="source-select">${options}</select></label>
    ${auto||view.source==="player"?badge("自动跟随"):""}
    <button class="square" data-zoom title="${action}" aria-label="${action}">${icon(zoom?"shrink":"expand")}</button>
    </div>`;
}
function thoughtToggle(project, session, step, chars, name = "思考") {
  if (!chars || !session || !step) return "";
  const tk = thoughtKey(project, session, step);
  const open = thoughtOpen.has(tk);
  return `<button type="button" class="thought-toggle" data-thought="${esc(tk)}" data-project="${esc(project)}" data-session="${esc(session)}" data-step="${esc(step)}" aria-expanded="${open}">
    ${icon("down")}<span>${open ? "收起" : "展开"}${esc(name)}</span><small>${esc(charsLabel(chars))}</small></button>`;
}
function thoughtPanel(project, session, step, chars) {
  if (!chars || !session || !step) return "";
  const tk = thoughtKey(project, session, step);
  if (!thoughtOpen.has(tk)) return "";
  const item = thoughtCache.get(tk);
  if (!item || item.status === "loading") return `<div class="thought-box"><div class="thought-state">加载思维链中…</div></div>`;
  if (item.status === "error") return `<div class="thought-box"><div class="thought-state error">${esc(item.error)}</div></div>`;
  return `<div class="thought-box"><pre class="thought-text">${esc(item.text)}</pre></div>`;
}
function brief(p) {
  const a = p.activity;
  const age = a ? elapsed((Date.parse(data.time)-Date.parse(a.since))/1000) : dated(p.updated);
  const latest = p.events.at(-1);
  const effort = p.effort || latest?.effort || "default";
  const caption = a?.update || latest?.update;
  const blurb = caption ? (a?.update ? "本步进展" : "上步进展") : p.name==="lead" ? "最近工具" : "研究任务";
  const message = caption || (p.name==="lead" ? (latest ? label(latest.tool) + " · " + (latest.ok?"调用完成":"调用失败") : "等待第一条记录") : p.goal);
  const activeThought = a?.thought_chars && a?.step ? thoughtToggle(p.name, p.sessions, a.step, a.thought_chars, "本步思考") : "";
  const activeThoughtBox = a?.thought_chars && a?.step ? thoughtPanel(p.name, p.sessions, a.step, a.thought_chars) : "";
  return `<div class="brief">
    <div class="status"><strong>${a?'<i class="lamp"></i>':""}${esc(phase(p))}</strong><small>${esc(age)}</small></div>
    <p><span>${blurb}</span>${esc(message)}</p>
    <div class="facts">${badge("#"+p.sessions+" 会话")}${badge("步骤 "+stepText(p))}${badge(effort.toUpperCase())}${activeThought}</div>
    ${activeThoughtBox}
    </div>`;
}
function feedBrief(f) {
  const t = f.t ?? f.duration ?? f.events.at(-1)?.t;
  const intent = f.decision || f.events.filter(e => e.tool==="decision").at(-1)?.summary;
  return `<div class="brief">
    <div class="status"><strong>${f.live?'<i class="lamp"></i>进行中':"回看 · "+esc(f.kind==="room"?"实验记录":verdict(f.outcome))}</strong>
      <small>${esc(seconds(t))}${f.seconds?" / "+esc(f.seconds)+"s":""}</small></div>
    <p><span>玩家意图</span>${esc(intent||"当前事件窗口内暂无意图记录")}</p>
    <div class="facts">${badge(f.kind==="practice"?"自主试训":"独立实验室")}${f.wave?badge("第 "+f.wave+" 波"):""}
      ${f.requests?badge(f.requests+" 次请求"):""}${f.progress!=null?badge("得分 "+f.progress):""}${badge(f.id.slice(-8))}</div>
    ${f.live?meter(t||0,f.seconds):""}</div>`;
}
function tabBar(view, item, tab) {
  const tabs = item.kind ? [["actions","动作"],["all","全部请求"],["intent","意图与推理调用"]] :
    [["steps","操作轨迹"],["notes","研究记录"],["results","实验结果"]];
  const sessions = item.kind ? [] : [...new Set([item.sessions,...item.events.map(e=>e.session),...item.notes.map(n=>n.session)].filter(Boolean))].sort((a,b)=>b-a);
  const filter = sessions.length>1 ? `<select class="session" aria-label="筛选会话">${opt(0,"全部会话",view.session)}${sessions.map(s=>opt(s,"会话 #"+s,view.session)).join("")}</select>` : "";
  return `<div class="tabs">${tabs.map(([key,name]) => `<button data-tab="${key}" aria-pressed="${key===tab}">${name}</button>`).join("")}
    ${filter}${tab==="steps" ? `<button data-errors aria-pressed="${view.failures}" class="square" title="只看工具失败" aria-label="只看工具失败">${icon("alert")}</button>`:""}</div>`;
}
function eventLine(iconName, color, title, stamp, body, meta, key, extra = "") {
  return `<div class="event ${color}" data-key="${esc(key)}">
    <span class="glyph">${icon(iconName)}</span><div class="detail">
    <div class="event-title"><b>${esc(title)}</b><time>${esc(stamp)}</time></div>
    ${body?`<p>${esc(body)}</p>`:""}<div class="meta">${meta}</div>${extra}</div></div>`;
}
function stepLine(project, e) {
  const op = e.tool;
  const group = !e.ok ? "alert" : ["game","room","practice","run","close_room"].includes(op) ? "room" :
    ["read","inspect","source","game_spec","recall"].includes(op) ? "eye" :
    ["submit","delegate","adopt","report","remember"].includes(op) ? "note" : op==="shell" ? "shell" : "code";
  const title = `${label(op)}${e.ok?"":" · 失败"}`;
  const toggle = thoughtToggle(project, e.session, e.step, e.thought_chars);
  const box = thoughtPanel(project, e.session, e.step, e.thought_chars);
  return eventLine(group, group, title, time(e.time), [e.update,e.failure].filter(Boolean).join(" · "),
    `<span>#${esc(e.session)} · 第 ${esc(e.step)} 步</span>${badge(op)}<span>模型 ${esc(seconds(e.model_seconds))}</span>` +
    (e.tool_seconds>=.1 ? `<span>执行 ${esc(seconds(e.tool_seconds))}</span>` : "") + toggle,
    `s${e.session}-${e.step}`, box);
}
function playerLine(e,i) {
  const thinking = e.tool.startsWith("reason") || e.tool==="decision";
  const type = e.failed?"alert":thinking?"note":reads.includes(e.tool)?"eye":"game";
  return eventLine(type,type,label(e.tool)+(e.failed?" · 失败":"")+(e.count?" ×"+e.count:""),"+"+seconds(e.t),
    e.summary, badge(e.tool),`p${e.t}-${e.tool}-${i}`);
}
function reportText(text) {
  try {
    const report = JSON.parse(text);
    if (report.hypothesis && report.change && report.expected) {
      text = `**假设**\n${report.hypothesis}\n\n**改动**\n${report.change}\n\n**预期**\n${report.expected}`;
    }
  } catch { /* Plain text report. */ }
  return esc(text).replace(/^#{1,4} (.+)$/gm,"<strong>$1</strong>")
    .replace(/\*\*([^*\n]+)\*\*/g,"<strong>$1</strong>").replace(/`([^`\n]+)`/g,"<code>$1</code>");
}
function noteCard(n) {
  const kind = n.kind;
  const title = kind === "report" ? "交接报告" : label(kind);
  const tag = (n.session?"#"+n.session+" · ":"") + dated(n.time);
  let body;
  if (isNote(n)) body = `<div class="report">${reportText(n.text)}</div>`;
  if (kind==="practice") {
    const stats = [["进度分",n.progress],["核心伤害",pct(n.enemy_core_damage)],["建筑伤害",pct(n.enemy_base_damage)]];
    const names = {drills:"钻头",smelters:"冶炼厂",factories:"工厂",power_gen:"发电",units:"单位",heavy:"重型单位",silicon:"硅",graphite:"石墨"};
    const gains = Object.entries(n.gains||{}).map(([key,v])=>badge(names[key]+" "+v)).join("");
    body = `<div class="verdict">${badge(verdict(n.outcome))} ${esc(seconds(n.duration))} · 版本 ${esc(n.version?.slice(0,9))}</div>
      <div class="stats">${stats.map(([k,v])=>`<span>${k}<b>${esc(v??"—")}</b></span>`).join("")}</div>
      ${gains?`<small>相对开局的峰值增量</small><div class="facts">${gains}</div>`:""}`;
  }
  if (kind==="evaluation") {
    body = `<div class="verdict">R${esc(n.round)} · ${esc(verdict(n.status))} · 候选 ${esc(n.candidate?.slice(0,9))}</div><p>${esc(n.reason)}</p>`;
  }
  return `<article data-key="n${esc(n.time)}">
    <div class="event-title">${icon(isNote(n)?"note":"room")}<b>${esc(title)}</b><time>${esc(tag)}</time></div>${body}</article>`;
}
function timeline(view,item,tab) {
  let rows, empty;
  const include = row => !view.session || row.session === view.session;
  if (item.kind) {
    rows = item.events.filter(e => tab==="all" || (tab==="actions" ? !reads.includes(e.tool) :
      e.tool==="decision" || e.tool.startsWith("reason"))).map(playerLine);
    empty = tab==="intent" ? "当前窗口内没有意图或推理调用" : "当前窗口内没有匹配的局内事件";
  } else if (tab==="steps") {
    rows = item.events.filter(e=>include(e) && (!view.failures || !e.ok)).map(e => stepLine(item.name, e));
    empty = view.failures ? "没有失败的工具调用" : "等待工具执行完成";
  } else {
    rows = item.notes.filter(n => include(n) && (isNote(n)===(tab==="notes"))).map(noteCard);
    empty = tab==="notes" ? "暂无研究记录或交接报告" : "尚未记录试训或评测结果";
  }
  let body = rows.reverse().join("") || `<div class="blank">${icon("clock")}${empty}</div>`;
  if (!item.kind && tab==="notes" && item.name!=="lead")
    body = `<article><small>当前研究任务</small><p>${esc(item.goal)}</p></article>` + body;
  return body + (item.partial ? '<div class="cut">仅显示最近一段，较早或不完整的记录已省略</div>' : "");
}

function drawPane(id, reset) {
  const panel = $(id);
  let view = panes[id];
  let item = sourceFor(view);
  if (!item || (view.source==="player" && !item.kind)) {
    view = panes[id] = side(id==="left"?"lead":"auto");
    item = sourceFor(view);
  }
  const tab = tabFor(view, item);
  const key = (item.id || item.name) + "-" + tab;
  const feed = !!item.kind;
  if (panel.dataset.key !== key) reset = true;
  panel.dataset.key = key;
  panel.className = "panel column " + (feed ? feedIcon(item) : agentIcon(item));
  if (!panel.children.length) panel.innerHTML = '<div></div><div></div><div></div><div class="scroll" tabindex="0"></div>';
  const [head,summary,tabs,scroll] = panel.children;
  const parts = [panelHead(view,item,id),feed?feedBrief(item):brief(item),tabBar(view,item,tab),timeline(view,item,tab)];
  const anchor = !reset && scroll.scrollTop>4 && [...scroll.children].find(el => el.offsetTop+el.offsetHeight>scroll.scrollTop);
  const delta = anchor ? anchor.offsetTop-scroll.scrollTop : 0;
  [head,summary,tabs,scroll].forEach((el,i)=>{
    const editingSelect = document.activeElement?.tagName === "SELECT" && el.contains(document.activeElement);
    if (el.lastHTML!==parts[i] && (reset || !editingSelect || el===scroll)) {
      el.innerHTML = parts[i];
      el.lastHTML = parts[i];
    }
  });
  if (reset || !anchor) scroll.scrollTop=0;
  else {
    const found = [...scroll.children].find(el=>el.dataset.key===anchor.dataset.key);
    if (found) scroll.scrollTop=found.offsetTop-delta;
  }
}
function syncStatus() {
  const state = paused ? "已暂停刷新" : offline ? "连接中断" : "实时同步";
  $("sync").className = paused || offline ? "stale" : "connected";
  $("sync").innerHTML = `<i class="lamp"></i>${state} <time>${time(data?.time)}</time>`;
  $("pause").disabled = !data;
  $("pause").innerHTML = icon(paused?"play":"pause") + `<span>${paused?"继续刷新":"暂停刷新"}</span>`;
  $("pause").setAttribute("aria-label",paused?"继续刷新":"暂停刷新");
  $("warning").hidden = !offline;
  $("warning").textContent = "无法连接看板，保留上次快照。正在自动重试…";
}
function draw(reset) {
  syncStatus();
  drawOverview();
  $("workspace").hidden = !data.projects.length;
  $("empty").hidden = !!data.projects.length;
  if (!data.projects.length) {
    $("empty").textContent = "尚无 V2 研究项目。启动该配置的训练后，这里会自动更新。";
    return;
  }
  for (const id of Object.keys(panes)) drawPane(id, reset===id);
  drawTree();
  drawChart();
}
function setZoom(id) {
  zoom = id;
  $("workspace").dataset.zoom = zoom;
  draw();
}
function pick(id, source) {
  panes[id] = side(source);
  draw(id);
}
function jump(target) {
  const p = sourceFor(panes.left).kind ? lead() : sourceFor(panes.left);
  const practice = chartMode==="practice";
  const session = practice ? 0 : panes.left.session || p.sessions;
  panes.left = {...side(p.name),session,tab:practice?"results":"steps"};
  draw("left");
  const key = practice ? "n"+target : `s${session}-${target}`;
  const row = [...$("left").querySelectorAll("[data-key]")].find(el=>el.dataset.key===key);
  row?.scrollIntoView({block:"nearest"});
  row?.classList.add("highlight");
}
$("workspace").addEventListener("change", event => {
  const el = event.target, id = el.closest(".column")?.id;
  if (el.matches(".source-select")) pick(id,el.value);
  if (el.matches(".session")) {
    const view = panes[id];
    const p = sourceFor(view);
    view.tab = tabFor(view,p);
    view.source = p.name;
    view.session = Number(el.value);
    draw(id);
  }
});
async function toggleThought(button) {
  const {thought: tk, project, session, step} = button.dataset;
  if (thoughtOpen.has(tk)) {
    thoughtOpen.delete(tk);
    draw();
    return;
  }
  thoughtOpen.add(tk);
  const cached = thoughtCache.get(tk);
  if (cached && (cached.status === "ready" || cached.status === "loading")) {
    draw();
    return;
  }
  thoughtCache.set(tk, {status: "loading"});
  draw();
  try {
    const query = new URLSearchParams({project, session, step});
    const response = await fetch("/api/research/thought?" + query, {cache: "no-store", signal: AbortSignal.timeout(8000)});
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw Error(payload.error || "HTTP " + response.status);
    thoughtCache.set(tk, {status: "ready", text: payload.thought || ""});
  } catch (err) {
    thoughtCache.set(tk, {status: "error", error: "读取思维链失败：" + (err.message || err)});
  }
  draw();
}
$("workspace").addEventListener("click", event => {
  const button = event.target.closest("button");
  if (!button) return;
  const d = button.dataset;
  if (d.pick) return pick(d.pick==="lead"?"left":"right",d.pick);
  if (d.chart) { chartMode=d.chart; return drawChart(); }
  if (d.jump) return jump(d.jump);
  if (d.thought) return toggleThought(button);
  const id = button.closest(".column")?.id;
  if ("zoom" in d) return setZoom(zoom?"":id);
  const view = panes[id];
  if (view.source==="auto") {
    const item = sourceFor(view);
    view.source = item.kind ? feedKey(item) : item.name;
  }
  if (d.tab) view.tab=d.tab;
  if ("errors" in d) view.failures=!view.failures;
  draw(id);
});
document.addEventListener("keydown", event => { if (event.key==="Escape" && zoom) setZoom(""); });
$("pause").onclick = () => {
  paused = !paused;
  syncStatus();
  if (!paused) refresh();
};
async function refresh() {
  if (paused || inFlight || document.hidden || !window.getSelection().isCollapsed) return;
  inFlight = true;
  try {
    const response = await fetch("/api/research",{cache:"no-store",signal:AbortSignal.timeout(8000)});
    if (!response.ok) throw Error("HTTP "+response.status);
    const next = await response.json();
    if (paused) return;
    data = next;
    offline = false;
    draw();
  } catch (err) {
    console.warn(err);
    offline = true;
    syncStatus();
  } finally { inFlight=false; }
}
document.addEventListener("visibilitychange", refresh);
setInterval(refresh,2000);
refresh();
