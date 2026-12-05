// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";

const $ = (sel) => document.querySelector(sel);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null) n.append(kid);
  return n;
};

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "content-type": "application/json" },
    ...opts,
    body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || res.statusText);
    err.status = res.status;
    throw err;
  }
  return data;
}

function toast(msg, isErr = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (isErr ? " err" : "");
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), 4000);
}

// --------------------------------------------------------------------------
// state
// --------------------------------------------------------------------------

const STORAGE_KEY = "robolab-launcher-config-v1";
let schema = null;
const state = {
  policy: null,
  extra: "isaac51",
  gpu: "",
  perPolicy: {},            // policy -> {flag: value}
  common: { "--headless": true, "--task": [] },
  extraArgs: "",
  recordDir: "",
};
const taskFilter = { q: "", attrs: new Set() };

function loadState() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (saved) Object.assign(state, saved);
  } catch (_) { /* storage unavailable */ }
}
function saveState() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (_) { /* ignore */ }
}

const isServerArg = (a) => /remote|^--ws-/.test(a.flag);
const TASK_FLAGS = new Set(["--tag", "--task-dirs", "--instruction-type"]);
const RUN_FLAGS = ["--output-folder-name", "--seed", "--num-envs", "--num-runs", "--video-mode"];

function policyValues() {
  return (state.perPolicy[state.policy] ||= {});
}

function currentConfig() {
  const values = {};
  for (const [k, v] of Object.entries(policyValues())) values[k] = v;
  for (const [k, v] of Object.entries(state.common)) values[k] = v;
  if (!values["--task"] || values["--task"].length === 0) delete values["--task"];
  for (const k of Object.keys(values)) {
    const v = values[k];
    if (v === "" || v === null || v === false || (Array.isArray(v) && !v.length)) delete values[k];
  }
  return {
    policy: state.policy,
    extra: state.extra,
    gpu: state.gpu,
    values,
    extra_args: state.extraArgs,
    record_dir: state.recordDir,
  };
}

function applyConfig(cfg) {
  state.policy = cfg.policy;
  state.extra = cfg.extra || "isaac51";
  state.gpu = cfg.gpu || "";
  const pol = schema.policies[cfg.policy];
  const polFlags = new Set(pol.args.map((a) => a.flag));
  state.perPolicy[cfg.policy] = {};
  state.common = { "--headless": false, "--task": [] };
  for (const [k, v] of Object.entries(cfg.values || {})) {
    if (polFlags.has(k)) state.perPolicy[cfg.policy][k] = v;
    else state.common[k] = v;
  }
  state.extraArgs = cfg.extra_args || "";
  state.recordDir = cfg.record_dir || "";
  renderAll();
}

// --------------------------------------------------------------------------
// field rendering
// --------------------------------------------------------------------------

function fieldFor(arg, store, opts = {}) {
  const value = store[arg.flag];
  const changed = value !== undefined && value !== "" && value !== false &&
    !(Array.isArray(value) && !value.length);
  const help = arg.help ? el("span", { class: "help", text: arg.help }) : null;
  const set = (v) => { store[arg.flag] = v; onChange(); };

  if (arg.kind === "bool") {
    const label = arg.negate ? `${arg.flag}` : arg.flag;
    return el("label", { class: "field check wide" + (changed ? " changed" : "") },
      el("input", { type: "checkbox", checked: !!value, onchange: (e) => set(e.target.checked) }),
      el("span", {}, el("span", { class: "label", text: label }), el("br"), help));
  }

  let input;
  if (opts.select) {
    input = opts.select(value, set);
  } else if (arg.kind === "choice") {
    input = el("select", { onchange: (e) => set(e.target.value) },
      el("option", { value: "", text: `default (${arg.default ?? "unset"})` }),
      ...arg.choices.map((c) => el("option", { value: c, text: c, selected: value === c })));
  } else {
    const isNum = arg.kind === "int" || arg.kind === "float";
    const dflt = Array.isArray(arg.default) ? arg.default.join(" ") : arg.default;
    input = el("input", {
      type: isNum ? "number" : "text",
      step: arg.kind === "float" ? "any" : undefined,
      value: Array.isArray(value) ? value.join(" ") : (value ?? ""),
      placeholder: opts.placeholder ?? (dflt !== null && dflt !== undefined ? `default: ${dflt}` : "unset"),
      oninput: (e) => {
        const v = e.target.value;
        set(arg.kind === "list" ? v.split(/[\s,]+/).filter(Boolean) : v);
      },
    });
  }
  return el("label", { class: "field" + (opts.wide ? " wide" : "") + (changed ? " changed" : "") },
    el("span", { class: "label" }, arg.flag, opts.note ? el("em", { text: opts.note }) : null),
    input, help);
}

function renderPolicyTabs() {
  const tabs = $("#policy-tabs");
  tabs.replaceChildren(...Object.keys(schema.policies).map((name) =>
    el("button", {
      role: "tab", "aria-selected": String(name === state.policy), text: name,
      onclick: () => { state.policy = name; renderAll(); },
    })));
  const pol = schema.policies[state.policy];
  $("#policy-doc").textContent = `${pol.doc}  —  ${pol.script}`;
}

function renderPolicyFields() {
  const pol = schema.policies[state.policy];
  const store = policyValues();
  $("#policy-variant").replaceChildren(
    ...pol.args.filter((a) => !isServerArg(a)).sort((a, b) => (a.kind === "bool") - (b.kind === "bool"))
      .map((a) => fieldFor(a, store)));
  $("#server-fields").replaceChildren(
    ...pol.args.filter(isServerArg).map((a) => fieldFor(a, store, {
      note: a.flag === "--remote-token" ? "secret" : undefined,
    })));
}

function renderTaskFields() {
  const byFlag = Object.fromEntries(schema.common.map((a) => [a.flag, a]));
  $("#task-extra-fields").replaceChildren(
    ...[...TASK_FLAGS].filter((f) => byFlag[f]).map((f) => fieldFor(byFlag[f], state.common)));
}

function renderRunFields() {
  const byFlag = Object.fromEntries(schema.common.map((a) => [a.flag, a]));
  const app = Object.fromEntries(schema.app.map((a) => [a.flag, a]));
  if (state.common["--device"]) delete state.common["--device"];  // from older saved state
  const fields = RUN_FLAGS.filter((f) => byFlag[f]).map((f) => fieldFor(byFlag[f], state.common, {
    wide: f === "--output-folder-name",
    placeholder: f === "--output-folder-name" ? `default: <timestamp>_${state.policy}  (under output/)` : undefined,
  }));

  // GPU: exported as CUDA_VISIBLE_DEVICES (Isaac Sim 5.1 stalls with --device cuda:N>0).
  fields.push(el("label", { class: "field" },
    el("span", { class: "label", text: "GPU" }),
    el("select", { onchange: (e) => { state.gpu = e.target.value; onChange(); } },
      el("option", { value: "", text: "default (all visible)", selected: !state.gpu }),
      ...schema.gpus.map((g) => el("option", {
        value: String(g.index), selected: state.gpu === String(g.index), text: `GPU ${g.index} — ${g.name}`,
      }))),
    el("span", { class: "help", text: "Sets CUDA_VISIBLE_DEVICES; the run uses cuda:0 inside it." })));

  // Isaac extra (not a CLI flag of run.py: selects the uv environment)
  const extra = el("label", { class: "field" },
    el("span", { class: "label", text: "uv --extra" }),
    el("select", { onchange: (e) => { state.extra = e.target.value; onChange(); } },
      ...schema.extras.map((x) => el("option", { value: x, text: x, selected: x === state.extra }))),
    el("span", { class: "help", text: "Isaac Sim / Isaac Lab stack." }));
  fields.push(extra);
  fields.push(fieldFor(app["--headless"], state.common));
  $("#run-fields").replaceChildren(...fields);
}

function renderAdvanced() {
  const shown = new Set([...TASK_FLAGS, ...RUN_FLAGS, "--task"]);
  $("#advanced-fields").replaceChildren(
    ...schema.common.filter((a) => !shown.has(a.flag)).map((a) => fieldFor(a, state.common)));
  $("#extra-args").value = state.extraArgs;
  $("#record-dir").value = state.recordDir;
}

// --------------------------------------------------------------------------
// task picker
// --------------------------------------------------------------------------

function renderAttrChips() {
  const counts = {};
  for (const t of schema.tasks) for (const a of t.attributes) counts[a] = (counts[a] || 0) + 1;
  for (const t of schema.tasks) if (t.difficulty) counts[t.difficulty] = (counts[t.difficulty] || 0) + 1;
  $("#attr-chips").replaceChildren(...Object.keys(counts).sort().map((a) =>
    el("button", {
      class: "chip", "aria-pressed": String(taskFilter.attrs.has(a)), text: `${a} ${counts[a]}`,
      onclick: () => {
        taskFilter.attrs.has(a) ? taskFilter.attrs.delete(a) : taskFilter.attrs.add(a);
        renderAttrChips(); renderTaskList();
      },
    })));
}

function visibleTasks() {
  const q = taskFilter.q.toLowerCase();
  return schema.tasks.filter((t) => {
    if (q && !`${t.name} ${t.instruction} ${t.scene}`.toLowerCase().includes(q)) return false;
    for (const a of taskFilter.attrs) if (!t.attributes.includes(a) && t.difficulty !== a) return false;
    return true;
  });
}

function renderTaskList() {
  const selected = new Set(state.common["--task"] || []);
  const tasks = visibleTasks();
  // selected tasks first so they stay visible while filtering
  tasks.sort((a, b) => selected.has(b.name) - selected.has(a.name));
  $("#task-list").replaceChildren(...tasks.map((t) => {
    const cb = el("input", { type: "checkbox", checked: selected.has(t.name), "aria-label": t.name });
    const row = el("label", { class: "task", role: "listitem" }, cb,
      el("div", {}, el("div", { class: "name", text: t.name }), el("div", { class: "instr", text: t.instruction, title: t.instruction })),
      el("div", { class: "tags" }, t.attributes.join(", ") || "—", el("br"), `${t.episode_s}s · ${t.difficulty}`));
    cb.addEventListener("change", () => {
      const cur = new Set(state.common["--task"] || []);
      cb.checked ? cur.add(t.name) : cur.delete(t.name);
      state.common["--task"] = schema.tasks.map((x) => x.name).filter((n) => cur.has(n));
      updateTaskCount(); onChange();
    });
    return row;
  }));
  updateTaskCount();
}

function updateTaskCount() {
  const n = (state.common["--task"] || []).length;
  $("#task-count").textContent = n ? `${n} selected` : "all";
}

// --------------------------------------------------------------------------
// preview & launch
// --------------------------------------------------------------------------

let previewTimer = null;
let lastPreview = null;

function onChange() {
  saveState();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(refreshPreview, 200);
}

async function refreshPreview() {
  try {
    lastPreview = await api("/api/preview", { method: "POST", body: currentConfig() });
    $("#cmd-preview").textContent = lastPreview.shell;
    const warn = lastPreview.conflicts.length
      ? `Note: ${lastPreview.device} is already used by running job ${lastPreview.conflicts.join(", ")}.` : "";
    $("#cmd-error").hidden = !warn;
    $("#cmd-error").textContent = warn;
    $("#launch").disabled = false;
  } catch (e) {
    lastPreview = null;
    $("#cmd-preview").textContent = "";
    $("#cmd-error").hidden = false;
    $("#cmd-error").textContent = e.message;
    $("#launch").disabled = true;
  }
}

async function launch(force = false) {
  const body = { config: currentConfig(), label: $("#job-label").value.trim(), force };
  try {
    const job = await api("/api/jobs", { method: "POST", body });
    toast(`Started ${job.id}`);
    $("#job-label").value = "";
    selectedJob = job.id;
    resetLog();
    await refreshJobs();
  } catch (e) {
    if (e.status === 409 && confirm(`${e.message}.\nTwo Isaac Sim runs on one GPU may run out of memory. Launch anyway?`)) {
      return launch(true);
    }
    toast(e.message, true);
  }
}

async function checkServer() {
  const v = policyValues();
  const pol = schema.policies[state.policy];
  const dflt = (f) => (pol.args.find((a) => a.flag === f) || {}).default;
  if (v["--remote-uri"]) {
    $("#check-result").textContent = "remote URI set; check only works for host:port";
    return;
  }
  const host = v["--remote-host"] || dflt("--remote-host") || "localhost";
  const port = v["--remote-port"] || dflt("--remote-port");
  $("#check-result").textContent = `checking ${host}:${port}…`;
  try {
    const r = await api(`/api/check?host=${encodeURIComponent(host)}&port=${encodeURIComponent(port)}`);
    $("#check-result").textContent = `${host}:${port} — ${r.detail}`;
    $("#check-result").className = "small " + (r.ok ? "ok" : "bad");
  } catch (e) {
    $("#check-result").textContent = e.message;
  }
}

// --------------------------------------------------------------------------
// jobs
// --------------------------------------------------------------------------

let jobs = [];
let selectedJob = null;
let logOffset = 0;
let logText = "";

const fmtTime = (t) => new Date(t * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
function fmtDur(s) {
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`;
}

async function refreshJobs() {
  try { jobs = await api("/api/jobs"); } catch (_) { return; }
  $("#job-list").replaceChildren(...jobs.map((j) => el("div", {
    class: "job", "aria-current": String(j.id === selectedJob), tabindex: "0",
    onclick: () => { if (selectedJob !== j.id) { selectedJob = j.id; resetLog(); } renderJobs(); },
  },
    el("span", { class: `status ${j.status}`, text: j.status }),
    el("div", { style: "min-width:0" },
      el("div", { class: "title", text: j.label || j.policy }),
      el("div", { class: "sub", text: `${j.output_folder} · ${j.device}` })),
    el("div", { class: "when" }, fmtTime(j.started), el("br"),
      fmtDur((j.ended || Date.now() / 1000) - j.started)))));
  renderJobDetail();
}
const renderJobs = refreshJobs;

function renderJobDetail() {
  const j = jobs.find((x) => x.id === selectedJob);
  $("#job-detail").hidden = !j;
  if (!j) return;
  $("#jd-title").replaceChildren(el("span", { class: `status ${j.status}`, text: j.status }), ` ${j.label || j.policy}`);
  const meta = [
    ["job", j.id], ["pid", j.pid], ["output", j.output_dir],
    ...(j.env.MCS_RECORD_DIR ? [["recording", j.env.MCS_RECORD_DIR]] : []),
    ["command", j.shell],
    ...(j.returncode !== null ? [["exit code", j.returncode]] : []),
  ];
  $("#jd-meta").replaceChildren(...meta.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: String(v) })]));
  $("#jd-stop").hidden = j.status !== "running";
  $("#jd-delete").hidden = j.status === "running";
}

function resetLog() { logOffset = 0; logText = ""; $("#jd-log").textContent = ""; }

const ANSI = /\x1b\[[0-9;?]*[A-Za-z]/g;
async function pollLog() {
  if (!selectedJob) return;
  try {
    const r = await api(`/api/jobs/${selectedJob}/log?offset=${logOffset}`);
    if (r.truncated) logText = "[… earlier output truncated …]\n";
    if (!r.text) return;
    logOffset = r.offset;
    logText = (logText + r.text).slice(-600000);
    // Emulate carriage returns (tqdm progress bars) and drop colour codes.
    const shown = logText.replace(ANSI, "").split("\n")
      .map((line) => line.slice(line.lastIndexOf("\r", line.length - 2) + 1)).join("\n");
    const pre = $("#jd-log");
    pre.textContent = shown;
    if ($("#jd-follow").checked) pre.scrollTop = pre.scrollHeight;
  } catch (_) { /* job deleted */ }
}

async function pollResults() {
  if (!selectedJob) return;
  try {
    const r = await api(`/api/jobs/${selectedJob}/results`);
    const eps = r.episodes;
    const n = eps.length, s = eps.filter((e) => e.success).length;
    const rec = Object.entries(r.recordings).map(([k, v]) => `${k}: ${v} recorded`).join(", ");
    $("#jd-ep-count").textContent = n ? `${s}/${n} success${rec ? " · " + rec : ""}` : (rec || "none yet");
    $("#jd-results").replaceChildren(n ? el("table", {},
      el("thead", {}, el("tr", {}, ...["task", "run", "result", "steps", "score"].map((h) => el("th", { text: h })))),
      el("tbody", {}, ...eps.map((e) => el("tr", {},
        el("td", { text: e.task, title: e.instruction || "" }),
        el("td", { class: "num", text: e.run ?? "" }),
        el("td", { class: e.success ? "ok" : "bad", text: e.success ? "success" : "fail" }),
        el("td", { class: "num", text: e.steps ?? "" }),
        el("td", { class: "num", text: e.score != null ? Number(e.score).toFixed(2) : "" })))))
      : el("p", { class: "muted small", text: "No finished episodes yet." }));
  } catch (_) { /* ignore */ }
}

// --------------------------------------------------------------------------
// presets
// --------------------------------------------------------------------------

async function refreshPresets(select) {
  const presets = await api("/api/presets");
  $("#preset-select").replaceChildren(el("option", { value: "", text: "Presets…" }),
    ...Object.keys(presets).sort().map((n) => el("option", { value: n, text: n, selected: n === select })));
  return presets;
}

// --------------------------------------------------------------------------
// boot
// --------------------------------------------------------------------------

function renderAll() {
  if (!schema.policies[state.policy]) state.policy = Object.keys(schema.policies)[0];
  renderPolicyTabs();
  renderPolicyFields();
  renderTaskFields();
  renderRunFields();
  renderAdvanced();
  renderTaskList();
  onChange();
}

async function boot() {
  loadState();
  schema = await api("/api/schema");
  if (!state.policy) state.policy = schema.policies.gr00t ? "gr00t" : Object.keys(schema.policies)[0];
  if (!schema.extras.includes(state.extra)) state.extra = schema.extras[0];

  $("#task-search").addEventListener("input", (e) => { taskFilter.q = e.target.value; renderTaskList(); });
  $("#tasks-select-visible").addEventListener("click", () => {
    const cur = new Set(state.common["--task"] || []);
    visibleTasks().forEach((t) => cur.add(t.name));
    state.common["--task"] = schema.tasks.map((x) => x.name).filter((n) => cur.has(n));
    renderTaskList(); onChange();
  });
  $("#tasks-clear").addEventListener("click", () => { state.common["--task"] = []; renderTaskList(); onChange(); });
  $("#extra-args").addEventListener("input", (e) => { state.extraArgs = e.target.value; onChange(); });
  $("#record-dir").addEventListener("input", (e) => { state.recordDir = e.target.value; onChange(); });
  $("#check-server").addEventListener("click", checkServer);
  $("#launch").addEventListener("click", () => launch(false));
  $("#copy-cmd").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("#cmd-preview").textContent); toast("Command copied"); }
    catch (_) { toast("Clipboard unavailable", true); }
  });

  $("#jd-stop").addEventListener("click", async () => {
    if (!confirm("Stop this run? (SIGINT, then SIGTERM/SIGKILL if it does not exit)")) return;
    await api(`/api/jobs/${selectedJob}/stop`, { method: "POST" }); refreshJobs();
  });
  $("#jd-delete").addEventListener("click", async () => {
    if (!confirm("Remove this job and its log from the list? Results in output/ are kept.")) return;
    await api(`/api/jobs/${selectedJob}`, { method: "DELETE" });
    selectedJob = null; refreshJobs();
  });
  $("#jd-reuse").addEventListener("click", () => {
    const j = jobs.find((x) => x.id === selectedJob);
    if (j) { applyConfig(j.config); toast("Loaded job configuration"); }
  });

  $("#preset-save").addEventListener("click", async () => {
    const name = prompt("Preset name", $("#preset-select").value || "");
    if (!name) return;
    await api(`/api/presets/${encodeURIComponent(name)}`, { method: "PUT", body: currentConfig() });
    await refreshPresets(name); toast(`Saved preset "${name}"`);
  });
  $("#preset-load").addEventListener("click", async () => {
    const name = $("#preset-select").value;
    if (!name) return;
    const presets = await api("/api/presets");
    if (presets[name]) { applyConfig(presets[name]); toast(`Loaded "${name}"`); }
  });
  $("#preset-delete").addEventListener("click", async () => {
    const name = $("#preset-select").value;
    if (!name || !confirm(`Delete preset "${name}"?`)) return;
    await api(`/api/presets/${encodeURIComponent(name)}`, { method: "DELETE" });
    await refreshPresets();
  });

  renderAttrChips();
  renderAll();
  await refreshPresets();
  await refreshJobs();
  if (!selectedJob && jobs.length) { selectedJob = jobs[0].id; renderJobDetail(); }

  setInterval(refreshJobs, 3000);
  setInterval(pollLog, 1000);
  setInterval(pollResults, 5000);
  pollLog(); pollResults();

  setInterval(async () => {
    try {
      const g = await api("/api/gpus");
      $("#gpu-status").textContent = g.map((x) => `GPU${x.index} ${x.util}% · ${(x.mem_used / 1024).toFixed(1)}/${(x.mem_total / 1024).toFixed(0)} GB`).join("   ");
    } catch (_) { /* ignore */ }
  }, 5000);
}

boot().catch((e) => toast(`Failed to load: ${e.message}`, true));
