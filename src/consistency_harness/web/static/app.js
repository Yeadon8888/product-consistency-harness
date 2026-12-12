/* 99% Product Consistency Video Harness Studio — Vanilla Frontend Controller */
(function () {
  "use strict";

  const VIEW_ROLES = [
    "front",
    "back",
    "side_left",
    "side_right",
    "logo_closeup",
    "packaging",
    "three_quarter",
    "top",
    "bottom",
    "detail",
    "in_use",
  ];

  const SAMPLE_SCRIPT_ZH = `# FLOWFIELD LUMIERE 精华瓶短视频脚本

镜头1：品牌定格与Logo特写（4秒）
画面：桌面静物正面展示 FLOWFIELD LUMIERE 祖母绿精华瓶，微距镜头缓缓微推聚焦瓶身 Logo 与烫金字标。
口播：全新 FLOWFIELD LUMIERE 精华，一眼高级质感。
字幕：FLOWFIELD 质感焕新

镜头2：单手轻拿与环绕展示（5秒）
画面：柔和自然光下单手拿起精华瓶，镜头缓慢环绕45度展示瓶身侧面轮廓与背面成分表。
口播：立体哑光玻璃瓶身，细节经得起放大看。
字幕：360度精致工艺`;

  const state = {
    runs: [],
    activeRunId: null,
    activeRun: null,
    selectedShotId: null,
    selectedCandidateId: null,
    selectedFrameIndex: null,
    selectedRefAssetId: null,
    showBboxes: true,
    uploadedAssets: [], // { file, role, previewUrl }
    methodologyRules: [],
    methodologyPhase: "all",
    doctorData: null,
  };

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeHex(val) {
    return /^#[0-9A-Fa-f]{6}$/.test(String(val || "").trim())
      ? String(val).trim().toUpperCase()
      : "#64748B";
  }

  function showLoading(msg) {
    document.getElementById("loadingMessage").textContent = msg || "处理中…";
    document.getElementById("loadingOverlay").classList.remove("hidden");
  }

  function hideLoading() {
    document.getElementById("loadingOverlay").classList.add("hidden");
  }

  let toastTimer = null;
  function showToast(msg, isError) {
    const el = document.getElementById("toastBox");
    el.textContent = msg;
    el.style.borderColor = isError ? "#f43f5e" : "#10b981";
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 3600);
  }

  function inferRoleFromFilename(name, index) {
    const low = String(name || "").toLowerCase();
    if (low.includes("logo") || low.includes("closeup") || low.includes("mark")) return "logo_closeup";
    if (low.includes("back") || low.includes("rear") || low.includes("背面")) return "back";
    if (low.includes("side_left") || low.includes("left")) return "side_left";
    if (low.includes("side_right") || low.includes("right")) return "side_right";
    if (low.includes("side") || low.includes("侧面")) return "side_left";
    if (low.includes("pack") || low.includes("box") || low.includes("包装")) return "packaging";
    if (low.includes("top") || low.includes("cap")) return "top";
    if (low.includes("detail")) return "detail";
    if (low.includes("front") || low.includes("hero") || low.includes("正面")) return "front";
    return index === 0 ? "front" : "detail";
  }

  // ---------------------------------------------------------------------------
  // API Helpers
  // ---------------------------------------------------------------------------

  async function apiJson(url, opts) {
    const resp = await fetch(url, opts);
    let data = null;
    try {
      data = await resp.json();
    } catch (_err) {
      data = null;
    }
    if (!resp.ok) {
      const msg = (data && data.detail) || `HTTP ${resp.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  async function loadDoctor(openModal) {
    try {
      const data = await apiJson("/api/doctor");
      state.doctorData = data;
      const dot = document.getElementById("doctorStatusDot");
      dot.className = "status-dot " + (data.ready_for_offline ? "dot-ok" : "dot-fail");
      if (openModal) renderDoctorModal(data);
    } catch (err) {
      if (openModal) showToast("Doctor 检查失败: " + err.message, true);
    }
  }

  async function loadMethodology(openDrawer) {
    try {
      const data = await apiJson("/api/methodology");
      state.methodologyRules = data.rules || [];
      if (openDrawer) {
        renderMethodologyDrawer();
        document.getElementById("methodologyBackdrop").classList.remove("hidden");
      }
    } catch (err) {
      showToast("加载方法论规则失败: " + err.message, true);
    }
  }

  async function loadRunsList(autoSelectLatest) {
    try {
      const data = await apiJson("/api/runs");
      state.runs = data.runs || [];
      renderRunsSidebar();
      if (autoSelectLatest && state.runs.length > 0 && !state.activeRunId) {
        await selectRun(state.runs[0].dir_name || state.runs[0].run_id);
      }
    } catch (err) {
      showToast("刷新任务列表失败: " + err.message, true);
    }
  }

  async function selectRun(runId) {
    showLoading("加载任务遥测与逐帧质检数据…");
    try {
      const detail = await apiJson(`/api/runs/${encodeURIComponent(runId)}`);
      state.activeRunId = runId;
      state.activeRun = detail;
      const shots = (detail.iteration_state && detail.iteration_state.shots) || [];
      if (shots.length > 0) {
        const keepShot = shots.find((s) => s.shot_id === state.selectedShotId);
        const targetShot = keepShot || shots[0];
        state.selectedShotId = targetShot.shot_id;
        pickDefaultCandidateForShot(targetShot);
      } else {
        state.selectedShotId = null;
        state.selectedCandidateId = null;
      }
      if (detail.bible && detail.bible.canonical_pack) {
        state.selectedRefAssetId = detail.bible.canonical_pack.hero_front_asset_id;
      }
      switchMainView("inspector");
      renderRunsSidebar();
      renderRunInspector();
    } catch (err) {
      showToast("加载任务失败: " + err.message, true);
    } finally {
      hideLoading();
    }
  }

  function pickDefaultCandidateForShot(shot) {
    if (!shot || !shot.candidates || shot.candidates.length === 0) {
      state.selectedCandidateId = null;
      state.selectedFrameIndex = null;
      return;
    }
    const best =
      shot.candidates.find((c) => c.candidate_id === shot.best_candidate_id) ||
      shot.candidates[shot.candidates.length - 1];
    state.selectedCandidateId = best.candidate_id;
    pickDefaultFrameForCandidate(best.candidate_id);
  }

  function pickDefaultFrameForCandidate(candidateId) {
    const audits = (state.activeRun && state.activeRun.candidate_audits) || {};
    const audit = audits[candidateId];
    if (!audit || !audit.sampled_frames || audit.sampled_frames.length === 0) {
      state.selectedFrameIndex = null;
      return;
    }
    const defFrame = audit.sampled_frames.find((f) => f.defect_ids && f.defect_ids.length > 0);
    state.selectedFrameIndex = defFrame ? defFrame.frame_index : audit.sampled_frames[0].frame_index;
  }

  function switchMainView(mode) {
    const newRunEl = document.getElementById("viewNewRun");
    const inspEl = document.getElementById("viewRunInspector");
    if (mode === "new") {
      newRunEl.classList.remove("hidden");
      inspEl.classList.add("hidden");
    } else {
      newRunEl.classList.add("hidden");
      inspEl.classList.remove("hidden");
    }
  }

  // ---------------------------------------------------------------------------
  // Renderers: Sidebar, Pipeline, Executive Dashboard, Diff Inspector
  // ---------------------------------------------------------------------------

  function renderRunsSidebar() {
    document.getElementById("runsCountLabel").textContent = `${state.runs.length} run(s)`;
    const host = document.getElementById("runsList");
    if (!state.runs.length) {
      host.innerHTML = '<div class="empty-rail muted">暂无运行记录。点击右上角「新建任务」开始。</div>';
      return;
    }
    host.innerHTML = state.runs
      .map((r) => {
        const key = r.dir_name || r.run_id;
        const activeCls = key === state.activeRunId ? " active" : "";
        const dotCls = r.passed ? "dot-ok" : r.status === "RUNNING" ? "dot-warn" : "dot-fail";
        const label = [r.brand_name, r.product_name].filter(Boolean).join(" · ") || key;
        return `
          <button type="button" class="run-item${activeCls}" data-run-id="${esc(key)}">
            <div class="run-item-top">
              <span class="run-item-title"><span class="status-dot ${dotCls}"></span> ${esc(label)}</span>
              <span class="mono tiny">${Number(r.overall_score || 0).toFixed(1)}%</span>
            </div>
            <div class="run-item-meta mono">
              <span>${esc(r.status)} · ${r.passed_shots}/${r.shot_count}</span>
              <span>¥${Number(r.spent_cny || 0).toFixed(2)}</span>
            </div>
          </button>
        `;
      })
      .join("");
  }

  function renderGlobalCostMeter(run) {
    const budget = run && run.iteration_state && run.iteration_state.budget;
    const cfg = run && run.iteration_state && run.iteration_state.config;
    const spent = budget ? Number(budget.spent_cny || 0) : 0;
    const cap = cfg ? Number(cfg.max_total_spend_cny || 30) : 30;
    const pct = cap > 0 ? Math.min(100, (spent / cap) * 100) : 0;
    document.getElementById("costMeterText").textContent = `¥${spent.toFixed(2)} / ¥${cap.toFixed(2)}`;
    document.getElementById("costMeterFill").style.width = `${pct.toFixed(1)}%`;
  }

  function renderGaugeSvg(score, target, passed) {
    const val = Math.max(0, Math.min(100, Number(score || 0)));
    const r = 52;
    const c = 2 * Math.PI * r;
    const off = c * (1 - val / 100);
    const stroke = passed ? "#10b981" : val >= 85 ? "#f59e0b" : "#f43f5e";
    return `
      <svg class="gauge-svg" viewBox="0 0 132 132">
        <circle class="gauge-track" cx="66" cy="66" r="${r}" />
        <circle class="gauge-arc" cx="66" cy="66" r="${r}" stroke="${stroke}"
          stroke-dasharray="${c.toFixed(2)}" stroke-dashoffset="${off.toFixed(2)}" />
        <text class="gauge-val" x="66" y="64" text-anchor="middle">${val.toFixed(1)}%</text>
        <text class="gauge-sub" x="66" y="84" text-anchor="middle">GATE ${Number(target || 99).toFixed(1)}%</text>
      </svg>
    `;
  }

  function renderRunInspector() {
    const run = state.activeRun;
    if (!run) return;
    renderGlobalCostMeter(run);

    // 7-Stage Pipeline Bar
    const stages = run.pipeline_stages || [];
    document.getElementById("pipelineBar").innerHTML = stages
      .map(
        (st) => `
          <div class="stage-node st-${esc(st.status)}">
            <div class="stage-id mono">${esc(st.id)} · ${esc(st.status.toUpperCase())}</div>
            <div class="stage-title">${esc(st.name_zh || st.name)}</div>
            <div class="stage-detail mono">${esc(st.detail)}</div>
          </div>
        `
      )
      .join("");

    // Executive Hero
    const bible = run.bible || {};
    const it = run.iteration_state || {};
    const shots = it.shots || [];
    const passedShots = shots.filter((s) => s.status === "PASSED").length;
    const totalIter = shots.reduce((acc, s) => acc + (s.candidates ? s.candidates.length : 0), 0);
    const spent = it.budget ? Number(it.budget.spent_cny || 0) : 0;

    document.getElementById("inspRunIdLabel").textContent = `RUN ${run.run_id}`;
    document.getElementById("inspTitle").textContent =
      [bible.brand_name, bible.product_name].filter(Boolean).join(" · ") || run.run_id;

    const pill = document.getElementById("inspStatusPill");
    pill.textContent = run.status;
    pill.className = "pill " + (run.passed ? "pill-pass" : "pill-fail");

    document.getElementById("inspKpiStrip").innerHTML = `
      <div class="kpi-box"><div class="k">Shots Passed</div><div class="v mono">${passedShots} / ${shots.length}</div></div>
      <div class="kpi-box"><div class="k">Total Attempts</div><div class="v mono">${totalIter}</div></div>
      <div class="kpi-box"><div class="k">Spend (CNY)</div><div class="v mono">¥${spent.toFixed(2)}</div></div>
      <div class="kpi-box"><div class="k">Composite</div><div class="v mono">${Number(run.overall_score || 0).toFixed(2)}%</div></div>
    `;
    document.getElementById("inspGaugeMount").innerHTML = renderGaugeSvg(
      run.overall_score,
      run.target_score,
      run.passed
    );
    document.getElementById("btnOpenHtmlReport").href = run.report_url || "#";

    // 5 Dimensions
    const dims = run.dimension_scores;
    const dimHost = document.getElementById("inspDimStrip");
    if (dims) {
      const rows = [
        ["品牌/Logo文字", "25%", dims.brand_logo_text],
        ["几何轮廓比例", "25%", dims.geometry_silhouette],
        ["颜色材质 ΔE₀₀", "20%", dims.color_material],
        ["细节与分区隔离", "15%", dims.detail_zone_ownership],
        ["时序稳定性 SSIM", "15%", dims.temporal_stability],
      ];
      dimHost.innerHTML = rows
        .map(([label, wt, d]) => {
          const sc = Number((d && d.score) || 0);
          const color = sc >= 99 ? "#10b981" : sc >= 85 ? "#f59e0b" : "#f43f5e";
          return `
            <div class="dim-tile">
              <div class="dim-tile-head"><span>${esc(label)}</span><span class="mono tiny muted">${wt}</span></div>
              <div class="dim-tile-val mono">${sc.toFixed(2)}%</div>
              <div class="dim-bar"><i style="width:${Math.max(0, Math.min(100, sc))}%;background:${color}"></i></div>
              <div class="tiny muted" style="margin-top:6px">${esc((d && d.notes) || "")}</div>
            </div>
          `;
        })
        .join("");
    } else {
      dimHost.innerHTML = '<div class="muted tiny">暂无五维得分数据（Dry Run 或尚未执行质检）。</div>';
    }

    // Escalation Card
    const escShots = shots.filter((s) => s.status === "ESCALATED" || s.status === "FAILED" || s.escalation_report);
    const escCard = document.getElementById("inspEscalationCard");
    if (escShots.length > 0) {
      escCard.classList.remove("hidden");
      escCard.innerHTML = `
        <div class="card-head">
          <h3>人工介入升级清单 · Escalation Action Checklist</h3>
          <span class="pill pill-fail">${escShots.length} SHOT(S) NEED REVIEW</span>
        </div>
        ${escShots
          .map((s) => {
            const rep = s.escalation_report || {};
            const actions = rep.recommended_human_actions || [
              "在右侧「外科级重迭代」面板选择更高修复层级或自定义 Prompt 重新生成。",
            ];
            return `
              <div style="margin-bottom:10px">
                <div class="mono tiny"><strong>${esc(s.shot_id)}</strong> · ${esc(rep.reason || s.status)}</div>
                <ul style="margin:6px 0 0;padding-left:18px;font-size:13px">
                  ${actions.map((a) => `<li>${esc(a)}</li>`).join("")}
                </ul>
              </div>
            `;
          })
          .join("")}
      `;
    } else {
      escCard.classList.add("hidden");
    }

    // Final Assembled Video
    const vidCard = document.getElementById("inspFinalVideoCard");
    if (run.final_video_url) {
      vidCard.classList.remove("hidden");
      const vidEl = document.getElementById("inspFinalVideo");
      if (vidEl.getAttribute("src") !== run.final_video_url) {
        vidEl.setAttribute("src", run.final_video_url);
      }
      document.getElementById("inspFinalVideoMeta").textContent = run.final_video_url.split("/").pop();
    } else {
      vidCard.classList.add("hidden");
    }

    // Shot Selector Row
    const planShots = (run.shot_plan && run.shot_plan.shots) || [];
    const specById = Object.fromEntries(planShots.map((s) => [s.shot_id, s]));
    const shotRow = document.getElementById("shotSelectorRow");
    shotRow.innerHTML = shots
      .map((s) => {
        const spec = specById[s.shot_id] || {};
        const active = s.shot_id === state.selectedShotId ? " active" : "";
        const pillCls = s.status === "PASSED" ? "pill-pass" : s.status === "ESCALATED" ? "pill-fail" : "pill-info";
        const traj = (s.candidates || []).map((c) => `v${c.attempt_index}`).join("→") || "—";
        return `
          <button type="button" class="shot-tile${active}" data-shot-id="${esc(s.shot_id)}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
              <strong class="mono">${esc(s.shot_id)}</strong>
              <span class="pill ${pillCls}">${esc(s.status)}</span>
            </div>
            <div style="font-size:13px;font-weight:500">${esc(spec.scene_title || s.shot_id)}</div>
            <div class="mono tiny muted" style="display:flex;justify-content:space-between">
              <span>${esc(spec.risk_tier || "")} · ${esc(traj)}</span>
              <strong>${Number(s.best_score || 0).toFixed(1)}%</strong>
            </div>
          </button>
        `;
      })
      .join("");

    renderSelectedShotWorkspace();
  }

  function renderSparklineSvg(candidates, targetScore) {
    if (!candidates || !candidates.length) return '<div class="muted tiny">暂无候选迭代记录。</div>';
    const w = 480;
    const h = 122;
    const padL = 38, padR = 22, padT = 18, padB = 24;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const scores = candidates.map((c) => Number(c.composite_score || 0));
    const minY = Math.max(0, Math.min(60, Math.min(...scores) - 8));
    const span = Math.max(1, 100 - minY);
    const toY = (v) => padT + ph * (1 - (Math.max(minY, Math.min(100, v)) - minY) / span);
    const n = candidates.length;
    const xs = candidates.map((_, i) => padL + (n === 1 ? pw / 2 : (pw * i) / (n - 1)));
    const ys = scores.map(toY);
    const ty = toY(targetScore || 99);
    const pts = xs.map((x, i) => `${x.toFixed(1)},${ys[i].toFixed(1)}`).join(" ");

    let body = `
      <line x1="${padL}" y1="${ty.toFixed(1)}" x2="${w - padR}" y2="${ty.toFixed(1)}"
        stroke="#d4af37" stroke-dasharray="4 3" stroke-width="1.2" />
      <text x="${padL - 6}" y="${(ty + 3).toFixed(1)}" text-anchor="end" fill="#d4af37" font-size="10" font-family="monospace">99%</text>
    `;
    if (n >= 2) {
      body += `<polyline points="${pts}" fill="none" stroke="#94a3b8" stroke-width="2" />`;
    }
    candidates.forEach((c, i) => {
      const col = c.passed ? "#10b981" : c.critical_count > 0 ? "#f43f5e" : "#f59e0b";
      if (c.selected_as_best) {
        body += `<circle cx="${xs[i].toFixed(1)}" cy="${ys[i].toFixed(1)}" r="8" fill="none" stroke="#d4af37" stroke-width="1.5" />`;
      }
      body += `<circle cx="${xs[i].toFixed(1)}" cy="${ys[i].toFixed(1)}" r="4.8" fill="${col}" stroke="#080b0f" stroke-width="1.5" />`;
      body += `<text x="${xs[i].toFixed(1)}" y="${Math.max(11, ys[i] - 9).toFixed(1)}" text-anchor="middle" fill="${col}" font-size="10" font-family="monospace" font-weight="700">${scores[i].toFixed(1)}</text>`;
      body += `<text x="${xs[i].toFixed(1)}" y="${h - 6}" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="monospace">v${c.attempt_index}${c.selected_as_best ? "★" : ""}</text>`;
    });
    return `<svg viewBox="0 0 ${w} ${h}">${body}</svg>`;
  }

  function renderSelectedShotWorkspace() {
    const run = state.activeRun;
    const ws = document.getElementById("shotWorkspace");
    const shots = (run && run.iteration_state && run.iteration_state.shots) || [];
    const shot = shots.find((s) => s.shot_id === state.selectedShotId);
    if (!shot) {
      ws.classList.add("hidden");
      return;
    }
    ws.classList.remove("hidden");

    const planShots = (run.shot_plan && run.shot_plan.shots) || [];
    const spec = planShots.find((s) => s.shot_id === shot.shot_id) || {};
    document.getElementById("shotDetailTitle").textContent = `${shot.shot_id} · ${spec.scene_title || ""}`;
    document.getElementById("shotDetailMeta").textContent = [
      spec.risk_tier,
      spec.shot_strategy,
      spec.provider ? `${spec.provider}/${spec.model || ""}` : "",
      `${(shot.candidates || []).length}/${shot.max_attempts} attempts`,
    ]
      .filter(Boolean)
      .join(" · ");
    document.getElementById("surgicalShotBadge").textContent = shot.shot_id;

    // Candidate Version Pills
    const cands = shot.candidates || [];
    const pillsHost = document.getElementById("candidateVersionPills");
    pillsHost.innerHTML = cands
      .map((c) => {
        const active = c.candidate_id === state.selectedCandidateId ? " active" : "";
        const mark = c.selected_as_best ? " ★" : c.is_regression ? " ↩" : "";
        return `
          <button type="button" class="ver-pill${active}" data-cand-id="${esc(c.candidate_id)}">
            v${c.attempt_index}${mark} (${Number(c.composite_score || 0).toFixed(1)}%)
          </button>
        `;
      })
      .join("");

    document.getElementById("shotSparklineHost").innerHTML = renderSparklineSvg(
      cands,
      run.target_score
    );

    const cand = cands.find((c) => c.candidate_id === state.selectedCandidateId) || cands[cands.length - 1];
    renderCandidateDetails(cand, cands);
  }

  function renderCandidateDetails(cand, allCands) {
    const run = state.activeRun;
    const repairHost = document.getElementById("repairInfoHost");
    if (!cand) {
      repairHost.innerHTML = '<div class="muted tiny" style="margin-top:10px">该镜头尚未生成候选视频。</div>';
      document.getElementById("refImageStage").innerHTML = '<div class="muted tiny">—</div>';
      document.getElementById("sampledFrameStage").innerHTML = '<div class="muted tiny">—</div>';
      document.getElementById("frameFilmstrip").innerHTML = "";
      document.getElementById("colorChipsHost").innerHTML = "";
      document.getElementById("ocrDiffHost").innerHTML = "";
      document.getElementById("defectsListHost").innerHTML = "";
      document.getElementById("candidateVideoBox").classList.add("hidden");
      return;
    }

    // Repair Action + Prompt Snapshot
    if (cand.repair_applied) {
      const rep = cand.repair_applied;
      repairHost.innerHTML = `
        <div class="repair-callout">
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <span class="pill pill-info">${esc(rep.repair_level)}</span>
            <strong>${esc(rep.action_type)}</strong>
            <span class="mono tiny muted">${esc(rep.from_candidate_id)} → ${esc(rep.to_candidate_id)}</span>
          </div>
          <div style="font-size:13px">${esc(rep.rationale)}</div>
          <div class="prompt-box mono">${esc(cand.prompt_snapshot || "")}</div>
        </div>
      `;
    } else {
      repairHost.innerHTML = cand.prompt_snapshot
        ? `<div style="margin-top:10px"><div class="tiny muted">Compiled Prompt Snapshot</div><div class="prompt-box mono">${esc(cand.prompt_snapshot)}</div></div>`
        : "";
    }

    // Canonical Reference Asset Selector
    const bibleAssets = (run.bible && run.bible.assets) || [];
    const bibleUrls = (run.media_urls && run.media_urls.bible_assets) || {};
    const refSel = document.getElementById("refAssetSelector");
    refSel.innerHTML = bibleAssets
      .map(
        (a) =>
          `<option value="${esc(a.asset_id)}"${a.asset_id === state.selectedRefAssetId ? " selected" : ""}>Ref: ${esc(a.role)} (${esc(a.asset_id)})</option>`
      )
      .join("");
    const activeRefUrl = bibleUrls[state.selectedRefAssetId] || Object.values(bibleUrls)[0];
    document.getElementById("refImageStage").innerHTML = activeRefUrl
      ? `<img src="${esc(activeRefUrl)}" alt="Canonical Product Ref" />`
      : '<div class="muted tiny">无参考图</div>';

    // Candidate Audit & Frames
    const audit = (run.candidate_audits && run.candidate_audits[cand.candidate_id]) || null;
    const candMedia =
      (run.media_urls && run.media_urls.candidates && run.media_urls.candidates[cand.candidate_id]) ||
      {};
    const frames = (audit && audit.sampled_frames) || [];

    if (
      frames.length > 0 &&
      !frames.some((f) => f.frame_index === state.selectedFrameIndex)
    ) {
      const defF = frames.find((f) => f.defect_ids && f.defect_ids.length > 0);
      state.selectedFrameIndex = defF ? defF.frame_index : frames[0].frame_index;
    }

    const activeFrame = frames.find((f) => f.frame_index === state.selectedFrameIndex) || frames[0];
    const frameUrl =
      activeFrame && candMedia.frames ? candMedia.frames[String(activeFrame.frame_index)] : null;
    const defects = (audit && audit.defects) || [];

    const caption = activeFrame
      ? `SAMPLED FRAME #${activeFrame.frame_index} · t=${Number(activeFrame.timestamp_sec || 0).toFixed(2)}s`
      : "SAMPLED VIDEO FRAME · 暂无抽帧";
    document.getElementById("sampledFrameCaption").textContent = caption;

    let bboxSvg = "";
    if (state.showBboxes && activeFrame && defects.length > 0) {
      const matched = defects.filter(
        (d) => d.bbox_norm && d.frame_index === activeFrame.frame_index
      );
      const boxes = matched.length ? matched : defects.filter((d) => d.bbox_norm);
      if (boxes.length) {
        bboxSvg =
          '<svg class="bbox-svg" viewBox="0 0 100 100" preserveAspectRatio="none">' +
          boxes
            .map((d) => {
              const [x, y, w, h] = d.bbox_norm;
              const col =
                d.severity === "critical" ? "#f43f5e" : d.severity === "major" ? "#f59e0b" : "#38bdf8";
              return `
                <rect x="${(x * 100).toFixed(2)}" y="${(y * 100).toFixed(2)}"
                  width="${Math.max(1, w * 100).toFixed(2)}" height="${Math.max(1, h * 100).toFixed(2)}"
                  fill="${col}" fill-opacity="0.16" stroke="${col}" stroke-width="1" />
                <text x="${(x * 100).toFixed(2)}" y="${Math.max(4, y * 100 - 1.2).toFixed(2)}"
                  fill="${col}" font-size="3.6" font-family="monospace" font-weight="700">${esc(d.defect_id)} ${esc(d.category)}</text>
              `;
            })
            .join("") +
          "</svg>";
      }
    }

    document.getElementById("sampledFrameStage").innerHTML = frameUrl
      ? `<img src="${esc(frameUrl)}" alt="Sampled Frame" />${bboxSvg}`
      : '<div class="muted tiny">暂无抽帧图像</div>';

    // Filmstrip
    const stripHost = document.getElementById("frameFilmstrip");
    stripHost.innerHTML = frames
      .map((f) => {
        const u = candMedia.frames && candMedia.frames[String(f.frame_index)];
        if (!u) return "";
        const act = f.frame_index === state.selectedFrameIndex ? " active" : "";
        const hasDef = f.defect_ids && f.defect_ids.length > 0 ? " has-defect" : "";
        return `
          <button type="button" class="film-btn${act}${hasDef}" data-frame-idx="${f.frame_index}">
            <img src="${esc(u)}" alt="f#${f.frame_index}" loading="lazy" />
            <div class="mono tiny">f#${f.frame_index} · ${Number(f.timestamp_sec || 0).toFixed(1)}s</div>
          </button>
        `;
      })
      .join("");

    // Color Chips
    const colorHost = document.getElementById("colorChipsHost");
    const colorParts =
      (audit &&
        audit.deterministic_metrics &&
        audit.deterministic_metrics.color_metrics &&
        audit.deterministic_metrics.color_metrics.per_part_delta_e) ||
      [];
    colorHost.innerHTML = colorParts.length
      ? colorParts
          .map((c) => {
            const eh = safeHex(c.expected_hex);
            const oh = safeHex(c.observed_hex);
            return `
              <div class="color-chip">
                <div class="swatch-pair">
                  <i style="background:${eh}" title="Expected ${eh}"></i>
                  <i style="background:${oh}" title="Observed ${oh}"></i>
                </div>
                <div style="flex:1">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <strong>${esc(c.part_name)}</strong>
                    <span class="pill ${c.passed ? "pill-pass" : "pill-fail"}">${c.passed ? "PASS" : "DRIFT"}</span>
                  </div>
                  <div class="mono tiny muted">${eh} → ${oh} · ΔE₀₀ ${Number(c.delta_e_00 || 0).toFixed(2)} / ≤${Number(c.max_allowed || 6).toFixed(1)}</div>
                </div>
              </div>
            `;
          })
          .join("")
      : '<div class="muted tiny">暂无色差采样。</div>';

    // OCR Table
    const ocrHost = document.getElementById("ocrDiffHost");
    const ocr =
      audit && audit.deterministic_metrics && audit.deterministic_metrics.ocr_results;
    if (ocr) {
      const rows = (ocr.expected_matches || []).map(
        (m) => `
          <tr>
            <td class="mono">${esc(m.expected_text)}</td>
            <td class="mono">${esc(m.best_observed_text || "<none>")}</td>
            <td class="mono">${(Number(m.similarity || 0) * 100).toFixed(1)}%</td>
            <td><span class="pill ${m.matched ? "pill-pass" : "pill-fail"}">${m.matched ? "OK" : "FAIL"}</span></td>
          </tr>
        `
      );
      (ocr.forbidden_hits || []).forEach((h) => {
        rows.push(
          `<tr><td class="mono">FORBIDDEN</td><td class="mono" style="color:#fda4af">${esc(h.text)}</td><td class="mono">0%</td><td><span class="pill pill-fail">VETO</span></td></tr>`
        );
      });
      (ocr.hallucinated_overlay_hits || []).forEach((h) => {
        rows.push(
          `<tr><td class="mono">OVERLAY</td><td class="mono" style="color:#fda4af">${esc(h.text)}</td><td class="mono">0%</td><td><span class="pill pill-fail">VETO</span></td></tr>`
        );
      });
      ocrHost.innerHTML = rows.length
        ? `<table class="data-table"><thead><tr><th>Expected</th><th>Observed</th><th>Sim</th><th>Gate</th></tr></thead><tbody>${rows.join("")}</tbody></table>`
        : `<div class="muted tiny">Engine: ${esc(ocr.engine)} · ${ocr.frames_scanned} frames scanned.</div>`;
    } else {
      ocrHost.innerHTML = '<div class="muted tiny">暂无 OCR 数据。</div>';
    }

    // Defects List
    const defHost = document.getElementById("defectsListHost");
    defHost.innerHTML = defects.length
      ? defects
          .map(
            (d) => `
              <div class="defect-item sev-${esc(d.severity)}">
                <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:4px">
                  <span class="mono">${esc(d.defect_id)}</span>
                  <span class="pill ${d.severity === "critical" ? "pill-fail" : d.severity === "major" ? "pill-warn" : "pill-info"}">${esc(d.severity.toUpperCase())}</span>
                  <strong>${esc(d.category)}</strong>
                  <span class="mono tiny muted">f#${d.frame_index} · t=${Number(d.timestamp_sec || 0).toFixed(2)}s</span>
                </div>
                <div><span class="muted">Expected:</span> ${esc(d.expected)}</div>
                <div><span class="muted">Observed:</span> ${esc(d.observed)}</div>
                <div><span class="muted">Root Cause:</span> ${esc(d.root_cause_hypothesis)}</div>
                <div class="mono tiny" style="color:#7dd3fc;margin-top:3px">Recommended: ${esc(d.recommended_repair_level)}</div>
              </div>
            `
          )
          .join("")
      : '<div style="color:#34d399;font-size:13px">✓ 零缺陷通过 · Zero product consistency defects detected.</div>';

    // Candidate Video Player
    const vBox = document.getElementById("candidateVideoBox");
    const vEl = document.getElementById("candidateVideoPlayer");
    if (candMedia.video_url) {
      vBox.classList.remove("hidden");
      if (vEl.getAttribute("src") !== candMedia.video_url) {
        vEl.setAttribute("src", candMedia.video_url);
      }
    } else {
      vBox.classList.add("hidden");
    }
  }

  // ---------------------------------------------------------------------------
  // Drawers & Modals
  // ---------------------------------------------------------------------------

  function renderMethodologyDrawer() {
    const phases = ["all", "bible", "planner", "keyframe", "video", "inspector", "repair"];
    document.getElementById("methodologyPhaseTabs").innerHTML = phases
      .map(
        (p) =>
          `<button type="button" class="phase-tab${p === state.methodologyPhase ? " active" : ""}" data-phase="${p}">${p.toUpperCase()}</button>`
      )
      .join("");

    const filtered =
      state.methodologyPhase === "all"
        ? state.methodologyRules
        : state.methodologyRules.filter((r) => r.phase === state.methodologyPhase);

    document.getElementById("methodologyRulesBody").innerHTML = filtered
      .map(
        (r) => `
          <div class="rule-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:5px">
              <strong class="mono" style="color:#fde68a">${esc(r.rule_id)} · ${esc(r.title)}</strong>
              <span class="pill pill-info">${esc(r.phase)}</span>
            </div>
            <div class="tiny muted" style="margin-bottom:6px"><strong>Trigger:</strong> ${esc(r.trigger_condition)}</div>
            <div style="font-size:13px">${esc(r.prescription)}</div>
          </div>
        `
      )
      .join("");
  }

  function renderDoctorModal(data) {
    const bins = Object.entries(data.binaries || {})
      .map(
        ([k, v]) => `
          <tr>
            <td class="mono">${esc(k)}</td>
            <td><span class="pill ${v.available ? "pill-pass" : "pill-fail"}">${v.available ? "OK" : "MISSING"}</span></td>
            <td class="mono tiny muted">${esc(v.version || v.path || "not found")}</td>
          </tr>
        `
      )
      .join("");
    const provs = Object.entries(data.providers || {})
      .map(
        ([k, v]) => `
          <tr>
            <td class="mono">${esc(k)}</td>
            <td><span class="pill ${v.configured ? "pill-pass" : "pill-warn"}">${v.configured ? "READY" : "UNSET"}</span></td>
            <td class="mono tiny muted">keys: ${esc((v.present_env_keys || []).join(", ") || "none")}</td>
          </tr>
        `
      )
      .join("");

    document.getElementById("doctorModalBody").innerHTML = `
      <div class="kpi-strip">
        <div class="kpi-box"><div class="k">Offline Mock</div><div class="v mono">${data.ready_for_offline ? "READY" : "BLOCKED"}</div></div>
        <div class="kpi-box"><div class="k">Live API</div><div class="v mono">${data.ready_for_live ? "READY" : "UNSET"}</div></div>
        <div class="kpi-box"><div class="k">Local OCR</div><div class="v mono">${data.ocr_ready ? "READY" : "MISSING"}</div></div>
        <div class="kpi-box"><div class="k">Python</div><div class="v mono">${esc(data.python && data.python.version)}</div></div>
      </div>
      <div class="card">
        <div class="card-head"><h3>Local Binaries</h3></div>
        <table class="data-table"><thead><tr><th>Binary</th><th>Status</th><th>Version / Path</th></tr></thead><tbody>${bins}</tbody></table>
      </div>
      <div class="card">
        <div class="card-head"><h3>Providers (Env Key Names Only — Zero Secret Exposure)</h3></div>
        <table class="data-table"><thead><tr><th>Provider</th><th>Status</th><th>Configured Keys</th></tr></thead><tbody>${provs}</tbody></table>
      </div>
    `;
    document.getElementById("doctorBackdrop").classList.remove("hidden");
  }

  // ---------------------------------------------------------------------------
  // Upload Manager & Form Handlers
  // ---------------------------------------------------------------------------

  function addUploadedFiles(fileList) {
    Array.from(fileList || []).forEach((file) => {
      if (!file.type.startsWith("image/") && !/\.(png|jpe?g|webp|bmp)$/i.test(file.name)) return;
      const role = inferRoleFromFilename(file.name, state.uploadedAssets.length);
      state.uploadedAssets.push({
        file,
        role,
        previewUrl: URL.createObjectURL(file),
      });
    });
    renderUploadPreviews();
  }

  function renderUploadPreviews() {
    const grid = document.getElementById("uploadPreviewGrid");
    grid.innerHTML = state.uploadedAssets
      .map(
        (item, idx) => `
          <div class="upload-tile">
            <button type="button" class="upload-remove" data-remove-idx="${idx}" title="Remove">✕</button>
            <img src="${esc(item.previewUrl)}" alt="${esc(item.file.name)}" />
            <div class="upload-tile-name mono">${esc(item.file.name)}</div>
            <select class="mini-select" data-role-idx="${idx}">
              ${VIEW_ROLES.map(
                (r) => `<option value="${r}"${r === item.role ? " selected" : ""}>${r}</option>`
              ).join("")}
            </select>
          </div>
        `
      )
      .join("");
  }

  function syncProviderGuardUI() {
    const provider = document.getElementById("inputProvider").value;
    const dryRun = document.getElementById("inputDryRun").checked;
    const isLocal = provider === "mock" || provider === "local_composite";
    document.getElementById("mockDefectBox").classList.toggle("hidden", provider !== "mock");
    document.getElementById("liveGuardBox").classList.toggle("hidden", isLocal || dryRun);
  }

  async function handleNewRunSubmit(evt) {
    evt.preventDefault();
    const errEl = document.getElementById("newRunError");
    errEl.classList.add("hidden");

    if (!state.uploadedAssets.length) {
      errEl.textContent = "请至少上传 1 张产品图片（需包含 front 正面参考图）。";
      errEl.classList.remove("hidden");
      return;
    }

    const provider = document.getElementById("inputProvider").value;
    const dryRun = document.getElementById("inputDryRun").checked;
    const fastModeEl = document.getElementById("inputFastMode");
    const fastMode = fastModeEl ? fastModeEl.checked : false;
    const liveConfirmed = document.getElementById("inputLiveConfirmed").checked;
    if (provider !== "mock" && provider !== "local_composite" && !dryRun && !liveConfirmed) {
      errEl.textContent = "启用付费 Live API 前必须勾选下方确认框，或切换至 mock / Dry Run。";
      errEl.classList.remove("hidden");
      return;
    }

    const fd = new FormData();
    state.uploadedAssets.forEach((item) => {
      fd.append("files", item.file, item.file.name);
      fd.append("view_roles", item.role);
    });
    fd.append("brand", document.getElementById("inputBrand").value.trim());
    fd.append("product_name", document.getElementById("inputProductName").value.trim());
    fd.append("aspect_ratio", document.getElementById("inputAspectRatio").value);
    fd.append("target_score", document.getElementById("inputTargetScore").value);
    fd.append("must_preserve_text", document.getElementById("inputMustText").value.trim());
    fd.append("forbidden_text", document.getElementById("inputForbiddenText").value.trim());
    fd.append("script_text", document.getElementById("inputScript").value.trim());
    fd.append("provider", provider);
    fd.append("max_iterations", document.getElementById("inputMaxIterations").value);
    fd.append("max_spend_cny", document.getElementById("inputMaxSpend").value);
    fd.append("dry_run", dryRun ? "true" : "false");
    fd.append("fast_mode", fastMode ? "true" : "false");
    fd.append("live_confirmed", liveConfirmed ? "true" : "false");
    const defectStr = document.getElementById("inputDefectScenarios").value.trim();
    if (defectStr && provider === "mock") {
      fd.append("defect_scenarios", defectStr);
    }

    showLoading("正在执行 7 阶段产品一致性闭环管线（抽帧 · OCR · ΔE₀₀ · 自愈修复）…");
    try {
      const detail = await apiJson("/api/runs", { method: "POST", body: fd });
      state.activeRunId = detail.run_id;
      state.activeRun = detail;
      const shots = (detail.iteration_state && detail.iteration_state.shots) || [];
      if (shots.length > 0) {
        state.selectedShotId = shots[0].shot_id;
        pickDefaultCandidateForShot(shots[0]);
      }
      if (detail.bible && detail.bible.canonical_pack) {
        state.selectedRefAssetId = detail.bible.canonical_pack.hero_front_asset_id;
      }
      await loadRunsList(false);
      switchMainView("inspector");
      renderRunInspector();
      showToast(`任务完成：${detail.status} (${Number(detail.overall_score || 0).toFixed(2)}%)`);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
      showToast("任务执行失败: " + err.message, true);
    } finally {
      hideLoading();
    }
  }

  async function handleIterateSubmit(evt) {
    evt.preventDefault();
    if (!state.activeRunId || !state.selectedShotId) return;
    const errEl = document.getElementById("iterateError");
    errEl.classList.add("hidden");

    const payload = {
      force_repair_level: document.getElementById("iterForceLevel").value || null,
      strategy_override: document.getElementById("iterStrategyOverride").value || null,
      provider_override: document.getElementById("iterProviderOverride").value || null,
      prompt_override: document.getElementById("iterPromptOverride").value.trim() || null,
      max_extra_iterations: parseInt(document.getElementById("iterMaxExtra").value, 10) || 2,
      allow_live_apis: document.getElementById("iterAllowLive").checked,
    };

    showLoading(`正在对 ${state.selectedShotId} 执行外科级重迭代…`);
    try {
      const updated = await apiJson(
        `/api/runs/${encodeURIComponent(state.activeRunId)}/shots/${encodeURIComponent(state.selectedShotId)}/iterate`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );
      state.activeRun = updated;
      const shots = (updated.iteration_state && updated.iteration_state.shots) || [];
      const shot = shots.find((s) => s.shot_id === state.selectedShotId);
      if (shot && shot.candidates && shot.candidates.length) {
        const newest = shot.candidates[shot.candidates.length - 1];
        state.selectedCandidateId = newest.candidate_id;
        pickDefaultFrameForCandidate(newest.candidate_id);
      }
      await loadRunsList(false);
      renderRunInspector();
      showToast(`${state.selectedShotId} 重迭代完成 · 报告已实时更新`);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
      showToast("重迭代失败: " + err.message, true);
    } finally {
      hideLoading();
    }
  }

  // ---------------------------------------------------------------------------
  // Event Wiring
  // ---------------------------------------------------------------------------

  function init() {
    document.getElementById("btnNewRun").addEventListener("click", () => {
      state.activeRunId = null;
      renderRunsSidebar();
      switchMainView("new");
    });

    document.getElementById("btnRefreshRuns").addEventListener("click", () => loadRunsList(false));
    document.getElementById("btnDoctor").addEventListener("click", () => loadDoctor(true));
    document.getElementById("btnMethodology").addEventListener("click", () => loadMethodology(true));

    document.getElementById("btnCloseMethodology").addEventListener("click", () => {
      document.getElementById("methodologyBackdrop").classList.add("hidden");
    });
    document.getElementById("btnCloseDoctor").addEventListener("click", () => {
      document.getElementById("doctorBackdrop").classList.add("hidden");
    });

    document.getElementById("methodologyPhaseTabs").addEventListener("click", (evt) => {
      const btn = evt.target.closest("[data-phase]");
      if (!btn) return;
      state.methodologyPhase = btn.dataset.phase;
      renderMethodologyDrawer();
    });

    document.getElementById("btnLoadSampleScript").addEventListener("click", () => {
      document.getElementById("inputBrand").value = "FLOWFIELD";
      document.getElementById("inputProductName").value = "LUMIERE";
      document.getElementById("inputMustText").value = "FLOWFIELD, LUMIERE, 50ml";
      document.getElementById("inputScript").value = SAMPLE_SCRIPT_ZH;
      showToast("已填入示例品牌参数与中文脚本");
    });

    // Dropzone & upload controls
    const dz = document.getElementById("assetDropzone");
    const fileInput = document.getElementById("assetFileInput");
    dz.addEventListener("click", () => fileInput.click());
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      addUploadedFiles(e.dataTransfer.files);
    });
    fileInput.addEventListener("change", () => {
      addUploadedFiles(fileInput.files);
      fileInput.value = "";
    });

    document.getElementById("uploadPreviewGrid").addEventListener("click", (evt) => {
      const rm = evt.target.closest("[data-remove-idx]");
      if (!rm) return;
      const idx = parseInt(rm.dataset.removeIdx, 10);
      if (!Number.isNaN(idx) && state.uploadedAssets[idx]) {
        URL.revokeObjectURL(state.uploadedAssets[idx].previewUrl);
        state.uploadedAssets.splice(idx, 1);
        renderUploadPreviews();
      }
    });
    document.getElementById("uploadPreviewGrid").addEventListener("change", (evt) => {
      const sel = evt.target.closest("[data-role-idx]");
      if (!sel) return;
      const idx = parseInt(sel.dataset.roleIdx, 10);
      if (!Number.isNaN(idx) && state.uploadedAssets[idx]) {
        state.uploadedAssets[idx].role = sel.value;
      }
    });

    document.getElementById("mockDefectBox").addEventListener("click", (evt) => {
      const btn = evt.target.closest("[data-defect-preset]");
      if (!btn) return;
      document.getElementById("inputDefectScenarios").value = btn.dataset.defectPreset;
    });

    document.getElementById("inputProvider").addEventListener("change", syncProviderGuardUI);
    document.getElementById("inputDryRun").addEventListener("change", syncProviderGuardUI);
    document.getElementById("newRunForm").addEventListener("submit", handleNewRunSubmit);
    document.getElementById("iterateForm").addEventListener("submit", handleIterateSubmit);

    // Sidebar run click
    document.getElementById("runsList").addEventListener("click", (evt) => {
      const btn = evt.target.closest("[data-run-id]");
      if (btn) selectRun(btn.dataset.runId);
    });

    document.getElementById("btnReloadRun").addEventListener("click", () => {
      if (state.activeRunId) selectRun(state.activeRunId);
    });

    // Shot & candidate selection
    document.getElementById("shotSelectorRow").addEventListener("click", (evt) => {
      const btn = evt.target.closest("[data-shot-id]");
      if (!btn || !state.activeRun) return;
      const shots = (state.activeRun.iteration_state && state.activeRun.iteration_state.shots) || [];
      const found = shots.find((s) => s.shot_id === btn.dataset.shotId);
      if (!found) return;
      state.selectedShotId = found.shot_id;
      pickDefaultCandidateForShot(found);
      renderRunInspector();
    });

    document.getElementById("candidateVersionPills").addEventListener("click", (evt) => {
      const btn = evt.target.closest("[data-cand-id]");
      if (!btn) return;
      state.selectedCandidateId = btn.dataset.candId;
      pickDefaultFrameForCandidate(btn.dataset.candId);
      renderSelectedShotWorkspace();
    });

    document.getElementById("frameFilmstrip").addEventListener("click", (evt) => {
      const btn = evt.target.closest("[data-frame-idx]");
      if (!btn) return;
      state.selectedFrameIndex = parseInt(btn.dataset.frameIdx, 10);
      renderSelectedShotWorkspace();
    });

    document.getElementById("refAssetSelector").addEventListener("change", (evt) => {
      state.selectedRefAssetId = evt.target.value;
      renderSelectedShotWorkspace();
    });

    document.getElementById("toggleBboxOverlay").addEventListener("change", (evt) => {
      state.showBboxes = evt.target.checked;
      renderSelectedShotWorkspace();
    });

    syncProviderGuardUI();
    loadDoctor(false);
    loadRunsList(true);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
