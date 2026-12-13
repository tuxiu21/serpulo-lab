"use strict";
const $ = (id) => document.getElementById(id);
const titles = { training: "训练对局", interactive: "互动对局", rounds: "开发轮次" };
const names = {
  "initial-practice": "开局参考",
  practice: "自主试训",
  "manual-practice": "手动练习",
  comparison: "训练对照",
  validation: "独立验证",
  "blind-audit": "保留图盲测",
  interactive: "互动调试",
  starting: "启动中",
  playing: "进行中",
  live: "转播中",
  waiting: "等待对局",
  standby: "AI 待命",
  working: "AI 工作中",
  reconnecting: "AI 重连中",
  closing: "正在结束",
  ended: "已结束",
  closed: "已关闭",
  gameover: "游戏结束",
  timeout: "到达时限",
  win: "胜利",
  loss: "失败",
  invalid: "策略无效",
  interrupted: "已中断",
  promoted: "已晋级",
  rejected: "保留原版",
  developing: "开发中",
  evaluating: "评测中",
  error: "错误",
};
const actor = {
  human: "玩家",
  assistant: "AI",
  debugger: "调试工具",
  player: "策略",
  system: "系统",
  developer: "开发者",
};
const label = (value) => names[value] || value || "—";
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const button = (text, fn, cls = "secondary") => {
  const b = el("button", text, cls);
  b.onclick = () => Promise.resolve().then(fn).catch(showError);
  return b;
};
let scope = "training",
  selected = "",
  pinned = false,
  revision = 0,
  state = {},
  items = [];
let before = 0,
  after = 0,
  loaded = false,
  evidenceBusy = false,
  listStamp = 0,
  accessKey = "",
  controlsKey = "";
let latest = "",
  errorTimer,
  hasMore = false,
  archiveComplete = false;
function showError(err) {
  $("error").textContent = err.message || String(err);
  $("error").hidden = false;
  clearTimeout(errorTimer);
  errorTimer = setTimeout(() => ($("error").hidden = true), 6500);
}
async function api(path, body) {
  const opts = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const response = await fetch(path, opts);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
function current() {
  return (scope === "training" ? state.live : scope === "interactive" ? state.interactive : null) || {};
}
function displayId(id) {
  if (!/^\d{8}T\d{6}-/.test(id)) return id;
  const iso = id.replace(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})-.*/, "$1-$2-$3T$4:$5:$6Z");
  return new Date(iso).toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}
function changeTab(next) {
  if (scope === next) return;
  scope = next;
  selected = "";
  pinned = false;
  revision++;
  items = [];
  listStamp = 0;
  $("list-title").textContent = titles[scope];
  for (const b of document.querySelectorAll("nav button")) {
    if (b.dataset.tab === scope) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  resetEvidence();
  renderList();
  renderAccess();
  renderControls();
  refreshList().catch(showError);
}
function resetEvidence() {
  loaded = false;
  evidenceBusy = false;
  archiveComplete = false;
  before = after = 0;
  latest = "";
  $("events").replaceChildren();
  $("match").replaceChildren();
  $("notice").replaceChildren();
  $("older").hidden = true;
  $("evidence").hidden = !selected;
  $("follow").checked = true;
}
function select(id, manual) {
  if (!id || selected === id) return;
  selected = String(id);
  pinned = manual && String(current().id) !== selected;
  revision++;
  resetEvidence();
  renderList();
  renderControls();
  loadEvidence().catch(showError);
}
function renderList() {
  const list = $("list");
  list.replaceChildren();
  const rows = [...items],
    active = current();
  if (active.id && !rows.some((x) => String(x.id) === String(active.id))) rows.unshift(active);
  for (const row of rows) {
    const id = String(row.id),
      record = String(active.id) === id ? { ...row, ...active } : row;
    const b = button("", () => select(id, true), "item" + (selected === id ? " active" : ""));
    const head = el(
      "strong",
      scope === "rounds"
        ? "第 " + id + " 轮 · " + row.profile
        : label(record.purpose) + (record.arena ? " · " + record.arena : ""),
    );
    if (
      ["starting", "playing", "working", "standby", "developing", "evaluating"].includes(
        record.phase || record.status,
      )
    )
      head.className = "live";
    b.append(
      head,
      el(
        "small",
        (scope === "rounds" ? row.created.slice(0, 10) : displayId(id)) +
          " · " +
          label(record.outcome || record.phase || record.status),
      ),
    );
    list.append(b);
  }
  if (!rows.length) list.append(el("div", "暂无记录", "empty"));
  $("more").hidden = !hasMore;
}
async function refreshList(append = false) {
  const tab = scope,
    cursor = append && items.length ? "&before=" + encodeURIComponent(items.at(-1).id) : "";
  const data = await api("/api/history?scope=" + tab + cursor);
  if (scope !== tab) return;
  if (append) {
    const present = new Set(items.map((i) => String(i.id)));
    items.push(...data.items.filter((i) => !present.has(String(i.id))));
  } else {
    // Keep older pages and the selection while updating the front of the list.
    const first = new Set(data.items.map((i) => String(i.id)));
    const older = items.filter((i) => !first.has(String(i.id)) && data.more);
    items = [...data.items, ...older];
    if (older.length) data.more = hasMore;
  }
  hasMore = data.more;
  listStamp = Date.now();
  const active = current();
  if ((!pinned && active.id && active.phase !== "ended") || !selected) select(active.id || items[0]?.id, false);
  renderList();
  renderAccess();
  renderControls();
}
function renderAccess() {
  const node = $("access"),
    interactive = state.interactive || {},
    broadcast = state.broadcast || {};
  const key = JSON.stringify([
    scope,
    broadcast,
    interactive.id,
    interactive.phase,
    state.watchPort,
    state.gamePort,
  ]);
  if (key === accessKey) return;
  accessKey = key;
  node.replaceChildren();
  if (scope === "rounds") return;
  const isGame = scope === "interactive",
    row = el("div", undefined, "address");
  const status = isGame ? interactive.phase || "waiting" : broadcast.phase || "waiting";
  row.append(
    el("span", isGame ? "互动服务器" : "只读转播", "label"),
    el("code", (location.hostname || "127.0.0.1") + ":" + (isGame ? state.gamePort || 6568 : state.watchPort || 6567)),
    el("small", label(status), ["live", "standby", "working"].includes(status) ? "live" : ""),
  );
  if (isGame && (!interactive.id || status === "ended")) {
    const arena = el("select");
    arena.setAttribute("aria-label", "互动局场地");
    for (const a of ["A", "B"]) arena.add(new Option("场地 " + a, a));
    row.append(
      arena,
      button(
        "新建互动局",
        async () => {
          const game = await api("/api/interactive", { action: "start", arena: arena.value });
          state.interactive = game;
          pinned = false;
          select(game.id, false);
          renderAccess();
        },
        "primary",
      ),
    );
  }
  if (!isGame && broadcast.error) row.append(el("small", broadcast.error));
  node.append(row);
}
function renderControls() {
  const game = state.interactive || {};
  const visible =
    scope === "interactive" && game.id && game.id === selected && !["ended", "closing"].includes(game.phase);
  const key = JSON.stringify([!!visible, game.id]);
  if (key !== controlsKey) {
    controlsKey = key;
    const root = $("controls");
    root.hidden = !visible;
    root.replaceChildren();
    if (visible) {
      const id = game.id;
      const send = (text) => api("/api/interactive", { action: "message", id, text });
      const form = el("form", undefined, "inputrow"),
        input = el("input");
      input.placeholder = "询问 AI，或描述要修改、试跑的策略";
      input.maxLength = 4000;
      input.required = true;
      input.setAttribute("aria-label", "互动调试消息");
      const go = el("button", "发送", "primary");
      go.type = "submit";
      form.append(input, go);
      form.onsubmit = async (e) => {
        e.preventDefault();
        const text = input.value;
        try {
          await send(text);
          input.value = "";
        } catch (err) {
          showError(err);
        }
      };
      const bar = el("div", undefined, "toolbar");
      const run = button("试跑 30 秒", () => send("run 30"));
      run.id = "run-policy";
      bar.append(
        run,
        button("停止动作", () => send("stop")),
        button("结束互动局", () => api("/api/interactive", { action: "end", id })),
      );
      root.append(
        el("h3", "同场调试"),
        form,
        bar,
        el("div", "游戏聊天输入 @ai 加消息，也可使用 @ai run 30 或 @ai stop。", "hint"),
      );
    }
  }
  if ($("run-policy")) $("run-policy").disabled = game.phase !== "standby";
}
function renderMeta(meta) {
  const node = $("match");
  node.replaceChildren();
  const title =
    scope === "rounds"
      ? "第 " + meta.id + " 轮开发"
      : label(meta.purpose) + (meta.arena ? " · " + meta.arena : "");
  node.append(el("h1", title), el("small", scope === "rounds" ? meta.created : meta.id, "mono"));
  const details = el("div", undefined, "detail");
  function field(name, value) {
    if (value !== undefined && value !== null) {
      const span = el("span", name + " ");
      span.append(el("b", value));
      details.append(span);
    }
  }
  field("状态", label(meta.outcome || meta.phase || meta.status));
  field("版本", (meta.version || meta.parent)?.slice(0, 10));
  if (meta.t !== undefined || meta.duration !== undefined)
    field("用时", Math.round(meta.t ?? meta.duration) + " s");
  field("波次", meta.wave);
  field("玩家", meta.players);
  field("进展分", meta.progress);
  node.append(details);
  const note = meta.error || meta.detail?.reason || meta.detail?.hypothesis;
  if (note) node.append(el("p", note));
  if (meta.decision || latest) {
    const summary = el("div", undefined, "hint");
    summary.append(
      el("strong", meta.decision ? "策略决策　" : "最近摘要　"),
      document.createTextNode(meta.decision || latest),
    );
    node.append(summary);
  }
}
function eventNode(event) {
  const node = el("details", undefined, "event"),
    s = el("summary");
  s.append(
    el(
      "time",
      event.step !== undefined ? "第 " + event.step + " 步" : "+" + Number(event.t || 0).toFixed(1) + " s",
    ),
    el("span", actor[event.actor] || event.actor, "who"),
  );
  if (event.tool) s.append(el("code", event.tool, "op"));
  s.append(el("span", event.summary || ("result" in event ? "调用结果" : "调用参数"), "summary"));
  node.append(s);
  for (const [key, title] of [
    ["request", "调用参数"],
    ["result", "结果"],
  ]) {
    if (key in event) {
      const value = event[key];
      node.append(
        el("small", value?.truncated ? title + "（预览已截断）" : title),
        el("pre", typeof value === "string" ? value : JSON.stringify(value, null, 2)),
      );
    }
  }
  if (!("request" in event) && !("result" in event) && event.summary) node.append(el("pre", event.summary));
  return node;
}
async function loadEvidence(older = false) {
  if (!selected || evidenceBusy || (loaded && !older && (archiveComplete || !$("follow").checked))) return;
  const token = revision;
  evidenceBusy = true;
  try {
    const path = "/api/records/" + scope + "/" + selected,
      query = older ? "?before=" + before : loaded ? "?after=" + after : "";
    const data = await api(path + query);
    if (token !== revision) return;
    const box = $("events"),
      fragment = document.createDocumentFragment();
    for (const event of data.events) {
      const node = eventNode(event);
      if (!fragment.childNodes.length) node.dataset.cursor = data.before;
      fragment.append(node);
      if (!older && event.summary) latest = event.summary;
    }
    if (older) {
      const h = box.scrollHeight;
      box.prepend(fragment);
      box.scrollTop += box.scrollHeight - h;
    } else {
      const stick = !loaded || box.scrollHeight - box.scrollTop - box.clientHeight < 55;
      box.append(fragment);
      if (stick) {
        if (box.childElementCount > 400) {
          while (box.childElementCount > 240 || !box.firstElementChild.hasAttribute("data-cursor"))
            box.firstElementChild.remove();
          before = Number(box.firstElementChild.dataset.cursor);
          $("older").hidden = false;
        }
        box.scrollTop = box.scrollHeight;
      }
    }
    if (!loaded || older) {
      before = data.before;
      $("older").hidden = !data.older;
    }
    if (!older) after = data.after;
    loaded = true;
    if (!older)
      archiveComplete =
        !data.newer &&
        Boolean(data.meta.outcome || ["promoted", "rejected", "interrupted"].includes(data.meta.status));
    $("notice").textContent = data.legacy
      ? "旧版记录仅含当时留存的动作与抽样观测。"
      : !box.childElementCount
        ? "等待首条事件"
        : "";
    $("notice").className = $("notice").textContent ? "hint" : "";
    renderMeta(data.meta);
    if (data.newer && !older) setTimeout(() => loadEvidence().catch(showError), 20);
  } finally {
    if (token === revision) evidenceBusy = false;
  }
}
async function tick() {
  try {
    const previous = current().id;
    state = await api("/api/state");
    // Older, still-running debug windows can link to the standalone V2 observer.
    const board = new URL(state.research || "/", location.href);
    if (!state.research) board.port = "8766";
    $("research-link").href = board.href;
    $("connection").textContent = "本机已连接";
    $("connection").className = "ok";
    if (Date.now() - listStamp > 6000 || previous !== current().id) await refreshList();
    renderAccess();
    renderControls();
    await loadEvidence();
  } catch (err) {
    $("connection").className = "";
    $("connection").textContent = "连接异常";
    showError(err);
  } finally {
    setTimeout(tick, 1200);
  }
}
for (const b of document.querySelectorAll("nav button")) b.onclick = () => changeTab(b.dataset.tab);
$("older").onclick = () => loadEvidence(true).catch(showError);
$("refresh").onclick = () => refreshList().catch(showError);
$("more").onclick = () => refreshList(true).catch(showError);
resetEvidence();
tick();
