"use strict";

const byId = id => document.getElementById(id);
const escapeMap = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"};
const esc = value => String(value ?? "").replace(/[&<>"']/g, char => escapeMap[char]);
const money = value => value == null ? "—" : "¥" + Number(value).toFixed(4).replace(/(\.\d\d)0{1,2}$/, "$1").replace(/(\.\d{3})0$/, "$1");
const time = (value, short = false) => value ? new Date(value).toLocaleString("zh-CN", {
  month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  ...(short ? {} : {second: "2-digit"}), hour12: false,
}) : "—";

const labels = {
  INITIALIZED: "已规划", RUNNING: "执行中", AWAITING_REVIEW: "待独立复核", ESCALATED_PARTIAL: "需排查",
  FAILED: "未通过", PASSED: "已通过", BUDGET_EXCEEDED: "预算已达上限", CANCELLED: "已取消",
  PENDING: "等待执行", KEYFRAME_GATE: "关键帧质检", GENERATING: "生成中", AUDITING: "复核中",
  REPAIRING: "返工中", ESCALATED: "需排查", UNKNOWN: "准备中",
};
const views = {
  front: "正面", back: "背面", top: "顶部", bottom: "底部", detail: "细节", packaging: "包装",
  logo_closeup: "标识特写", side_left: "左侧", side_right: "右侧", in_use: "使用场景",
};
const stages = ["商品母版", "分镜规划", "关键帧", "视频生成", "画面质检", "返工复查", "合成验收"];
const stageOf = {KEYFRAME_GATE: 2, GENERATING: 3, AUDITING: 4, REPAIRING: 5};
const reviewName = {keyframe: "关键帧", video_shot: "视频", assembled_video: "成片"};
const repairs = {L1:"调整提示词", L2:"重新生成关键帧", L3:"收紧运动范围", L4:"切换生成策略", L5:"本地合成或拆镜"};
const defects = {
  LOGO_GARBLE:"标识乱码", BRAND_TEXT_CORRUPTION:"品牌文字错误", FORBIDDEN_TEXT:"出现禁用文字",
  HALLUCINATED_OVERLAY_TEXT:"多余贴字", SHAPE_MUTATION:"轮廓变形", ASPECT_DISTORTION:"比例失真",
  COLOR_SHIFT:"色偏", MATERIAL_DRIFT:"材质变化", STRUCTURAL_HALLUCINATION:"结构错误",
  MISSING_COMPONENT:"部件缺失", TRIM_HARDWARE_MISMATCH:"辅料不符", FRONT_BACK_INVERSION:"正反颠倒",
  ZONE_VIOLATION:"区域错位",
};
const refreshEvery = 5000;
let timer, tick = 0, current = "", lastDetail = "";

function badge(status, dry = false) {
  const tone = dry ? "neutral" : status === "PASSED" ? "ok" :
    ["FAILED", "ESCALATED", "ESCALATED_PARTIAL", "BUDGET_EXCEEDED", "AWAITING_REVIEW", "需核对"].includes(status)
      ? "warn" : ["UNKNOWN", "PENDING", "CANCELLED", "INITIALIZED"].includes(status) ? "neutral" : "live";
  return `<span class="badge ${tone}">${dry ? "仅演练" : esc(labels[status] || status)}</span>`;
}

function list(items, selected) {
  byId("count").textContent = items.length;
  const html = items.map(item => `
    <a class="run" href="#${encodeURIComponent(item.dir_name)}" ${item.dir_name === selected ? 'aria-current="page"' : ""}>
      <div class="row"><strong>${esc(item.product_name)}</strong>${badge(item.status, item.progress.dry_run)}</div>
      <div class="mono dim">${esc(item.dir_name)}</div>
      <div class="row small"><span>${time(item.updated_at, true)}</span>
        <span>${item.progress.dry_run ? item.shot_count + " 镜" : item.passed_shots + " / " + item.shot_count + " 镜通过"}</span>
      </div>
    </a>`).join("");
  if (html !== current) {
    byId("runs").innerHTML = html;
    current = html;
  }
}

function notice(p) {
  const shot = p.review?.shot_id || p.active_shots.join("、");
  const stage = reviewName[p.review?.stage] || "";
  const blocked = p.blocked_shots.join("、");
  const messages = {
    reconcile_submission: "提交状态待核对，Agent 需先查回执，避免重复扣费。",
    track_existing_task: "渠道已接收任务，等待生成结果。",
    revise_plan: "预计超出预算，需重新规划。",
    independent_review: [shot, stage, "等待独立 Agent 复核"].filter(Boolean).join(" · "),
    resume: "独立复核结论已记录，等待 Agent 验证后续跑。",
    budget_stop: "任务已触及预算上限，暂停付费调用。",
    stopped: "任务已取消。",
    resolve_inputs: "分镜存在素材或渠道限制，需先核对以下镜头。",
    review_estimate: "分镜和预算已生成。本次演练未调用生成模型。",
    monitor: shot ? shot + " · Agent 正在处理" : "Agent 正在执行任务",
    inspect_failed_shots: blocked + " · 需检查未通过的镜头",
    inspect_final: "成片尚未通过验收，需检查最终审片结果。",
    check_plan: "等待任务写入下一阶段记录。",
    verify_delivery: p.provider === "mock" ? "离线模拟已通过，样片仅用于验证流程。" : "质检已通过，交付前由 Agent 核验成片与母版。",
  };
  const notes = Object.entries(p.missing_views).map(([id, names]) =>
    [id, "缺少" + names.map(name => views[name] || name).join("、") + "参考图"]);
  notes.push(...Object.entries(p.route_issues));
  if (p.within_budget === false) notes.push(["预算", "预计费用超过上限"]);
  const warning = (notes.length && p.next_action !== "verify_delivery") || ["reconcile_submission", "budget_stop", "inspect_failed_shots", "inspect_final"].includes(p.next_action);
  return `<div class="notice ${warning ? "attention" : ""}">
    <strong>${esc(messages[p.next_action])}</strong>
    ${notes.map(([id, reason]) => `<div><code>${esc(id)}</code> ${esc(reason)}</div>`).join("")}
  </div>`;
}

function pipeline(run, shots) {
  const review = run.progress.review;
  const at = review ? {keyframe: 2, video_shot: 4, assembled_video: 6}[review.stage]
    : stageOf[shots.find(s => stageOf[s.status] != null)?.status];
  return `<ol class="stages">${run.pipeline_stages.map((item, i) => {
    let status = item.status;
    if (i === at) status = "active";
    else if (i > 1 && i < 6 && status === "done" && shots.some(s => s.status !== "PASSED")) status = "partial";
    return `<li class="${esc(status)}"><b>0${i + 1}</b>${stages[i]}</li>`;
  }).join("")}</ol>`;
}

function shotRow(shot, spec, run) {
  const versions = shot.candidates;
  const selected = versions.find(c => c.candidate_id === shot.best_candidate_id) || versions.at(-1);
  const media = run.media_urls.candidates[selected?.candidate_id];
  const score = selected ? Number(selected.composite_score).toFixed(1) : "—";
  const trace = versions.map(c => Number(c.composite_score).toFixed(1)).join(" → ");
  const last = shot.repair_history.at(-1);
  const repair = last?.repair_level?.split("_")[0];
  const category = run.candidate_audits[last?.from_candidate_id]?.defects?.[0]?.category;
  const reason = category ? (defects[category] || category) : "";
  const change = [reason, repairs[repair] || repair].filter(Boolean).join(" → ");
  const missing = run.progress.missing_views[shot.shot_id] || run.progress.route_issues[shot.shot_id];
  const state = run.progress.dry_run ? (missing ? "需核对" : "已规划") : shot.status;
  const details = shot.escalation_report?.reason;
  return `<tr>
    <td><code>${esc(shot.shot_id)}</code><div class="title">${esc(spec?.scene_title || "未命名镜头")}</div>
      ${details ? `<small>${esc(details)}</small>` : ""}</td>
    <td>${badge(state)}</td>
    <td>${esc(spec?.duration_sec ?? "—")} s</td>
    <td>${shot.repair_history.length}${change ? "<small>" + esc(change) + "</small>" : ""}</td>
    <td><strong>${score}</strong>${versions.length > 1 ? `<small>${trace}</small>` : ""}</td>
    <td>${media?.video_url ? `<a class="link" target="_blank" rel="noopener" href="${esc(media.video_url)}">查看 ↗</a>` : "—"}</td>
  </tr>`;
}

function detail(run) {
  const state = run.iteration_state || {};
  const p = run.progress;
  const plan = run.shot_plan;
  const shots = state.shots || [];
  const bible = run.bible || {};
  const route = plan?.metadata?.model_route;
  const hero = run.media_urls.bible_assets[bible.canonical_pack?.hero_front_asset_id];
  const score = run.final_audit?.composite_score;
  const local = ["mock", "local_composite"].includes(p.provider);
  const info = local ? [["执行方式", p.provider === "mock" ? "离线模拟" : "本地合成"]] : route ? [
    ["模型方案", route.profile], ["关键帧", route.image], ["视频", route.video], ["备用复核", route.vision_api],
  ] : [];
  const metrics = [
    [p.dry_run ? "计划镜头" : "通过镜头", p.dry_run ? p.shot_count : p.passed_shots + " / " + p.shot_count],
    ["累计返工", p.repairs + " 次"],
    [score == null ? "放行门槛" : "成片得分", Number(score ?? run.target_score).toFixed(1) + " 分"],
    [p.dry_run ? "首轮预估" : "累计支出", money(p.dry_run ? p.estimate_cny : p.spent_cny)],
  ];
  return `<div class="heading">
    ${hero ? `<img class="hero" src="${esc(hero)}" alt="商品正面参考">` : ""}
    <div class="identity"><div class="mono dim">${esc(bible.brand_name)} · ${esc(run.run_id)}</div>
      <div class="name"><h1>${esc(bible.product_name || run.run_id)}</h1>${badge(run.status, p.dry_run)}</div></div>
    <div class="links">
      ${run.final_video_url ? `<a href="${esc(run.final_video_url)}" target="_blank" rel="noopener">查看成片 ↗</a>` : ""}
      <a href="${esc(run.report_url)}" target="_blank" rel="noopener">质检报告 ↗</a>
    </div>
  </div>
  <section class="panel overview">
    <div class="metrics">${metrics.map(([label,value]) => `<div><small>${label}</small><b>${value}</b></div>`).join("")}</div>
    ${pipeline(run, shots)}
    ${notice(p)}
  </section>
  <section class="panel">
    <div class="panel-head"><h2>镜头进度</h2><small>任务更新于 ${time(state.updated_at)}</small></div>
    <div class="scroll"><table><thead><tr><th>分镜</th><th>状态</th><th>时长</th><th>返工</th><th>最佳得分</th><th>片段</th></tr></thead>
      <tbody>${shots.map(s => shotRow(s, plan?.shots.find(x => x.shot_id === s.shot_id), run)).join("")}</tbody></table></div>
    ${!shots.length ? '<p class="empty">分镜尚未生成</p>' : ""}
  </section>
  <div class="meta">${[...info, ["支出 / 上限", money(p.spent_cny) + " / " + money(p.budget_cap_cny)]]
    .map(([label, value]) => `<span>${label} <b>${esc(value)}</b></span>`).join("")}</div>`;
}

async function read(path) {
  const response = await fetch(path, {cache: "no-store"});
  if (!response.ok) throw new Error("Run unavailable");
  return response.json();
}

async function refresh() {
  clearTimeout(timer);
  const id = ++tick;
  try {
    const {runs} = await read("/api/runs");
    if (id !== tick) return;
    const selected = runs.find(r => "#" + encodeURIComponent(r.dir_name) === location.hash) || runs[0];
    const run = selected && await read("/api/runs/" + encodeURIComponent(selected.dir_name));
    if (id !== tick) return;
    list(runs, selected?.dir_name);
    const html = run ? detail(run) : '<section class="panel empty"><h2>暂无任务</h2><p>Agent 写入任务记录后，进度会自动显示在这里。</p></section>';
    if (html !== lastDetail) {
      byId("detail").innerHTML = html;
      lastDetail = html;
    }
    byId("sync").textContent = "只读 · 已同步 " + new Date().toLocaleTimeString("zh-CN", {hour12: false});
    byId("sync").className = "connected";
  } catch {
    if (id !== tick) return;
    byId("sync").textContent = "同步中断 · 正在重试";
    byId("sync").className = "disconnected";
  } finally {
    if (id === tick && !document.hidden) timer = setTimeout(refresh, refreshEvery);
  }
}
window.addEventListener("hashchange", refresh);
document.addEventListener("visibilitychange", () => document.hidden ? clearTimeout(timer) : refresh());
refresh();
