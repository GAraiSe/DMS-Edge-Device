(() => {
  const $ = (id) => document.getElementById(id);

  // DOM references
  const statusBanner = $("statusBanner");
  const statusLevel = $("statusLevel");
  const statusReason = $("statusReason");
  const hdrFps = $("hdrFps");
  const hdrLatency = $("hdrLatency");
  const hdrBackend = $("hdrBackend");

  const videoCard = $("videoCard");
  const liveDot = $("liveDot");
  const faceBadge = $("faceBadge");
  const hudFaceScore = $("hudFaceScore");
  const hudClosedSec = $("hudClosedSec");
  const videoFeed = $("videoFeed");

  const perclosArc = $("perclosArc");
  const perclosValue = $("perclosValue");
  const valEye = $("valEye");
  const valYawn = $("valYawn");
  const valDrowsy = $("valDrowsy");
  const barEye = $("barEye");
  const barYawn = $("barYawn");
  const barDrowsy = $("barDrowsy");
  const statClosedSec = $("statClosedSec");
  const statYawnSec = $("statYawnSec");

  const poseDot = $("poseDot");
  const valYaw = $("valYaw");
  const valPitch = $("valPitch");
  const valRoll = $("valRoll");

  const chkPoseAlert = $("chkPoseAlert");
  const chkAudio = $("chkAudio");
  const chkOverlay = $("chkOverlay");

  const rngEyeThresh = $("rngEyeThresh");
  const rngYawnThresh = $("rngYawnThresh");
  const rngPitchThresh = $("rngPitchThresh");
  const lblEyeThresh = $("lblEyeThresh");
  const lblYawnThresh = $("lblYawnThresh");
  const lblPitchThresh = $("lblPitchThresh");

  const eventsGrid = $("eventsGrid");
  const eventCountBadge = $("eventCountBadge");
  const alertLog = $("alertLog");
  const toastEl = $("toast");

  const eventModal = $("eventModal");
  const modalTitle = $("modalTitle");
  const modalImg = $("modalImg");
  const modalMeta = $("modalMeta");

  const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 48; // r=48 -> 301.59
  const MAX_POINTS = 150; // ~30s at 5Hz polling
  const history = {
    eye: [],
    yawn: [],
    perclos: [],
  };

  let slidersDirtyUntil = 0;
  let toastTimer = null;
  let lastEventRefresh = 0;
  let authPrompted = false;

  // API Bearer Token support (URL ?token=... -> localStorage)
  function getApiToken() {
    const params = new URLSearchParams(window.location.search);
    const urlTok = params.get("token");
    if (urlTok) {
      localStorage.setItem("dms_api_token", urlTok);
      return urlTok;
    }
    return localStorage.getItem("dms_api_token") || "";
  }

  function authHeaders(extra = {}) {
    const tok = getApiToken();
    return tok ? { ...extra, Authorization: `Bearer ${tok}` } : { ...extra };
  }

  function withTokenUrl(url) {
    if (!url) return "";
    const tok = getApiToken();
    if (!tok) return url;
    const sep = url.includes("?") ? "&" : "?";
    return `${url}${sep}token=${encodeURIComponent(tok)}`;
  }

  function refreshVideoSrc() {
    if (videoFeed) {
      videoFeed.src = withTokenUrl("/video_feed");
    }
  }

  function handleUnauthorized() {
    if (authPrompted) return;
    authPrompted = true;
    const entered = window.prompt("Server đang bật --api-token. Nhập API token để kết nối:");
    if (entered && entered.trim()) {
      localStorage.setItem("dms_api_token", entered.trim());
      authPrompted = false;
      refreshVideoSrc();
      fetchEvents();
    } else {
      statusReason.textContent = "Thiếu API token (401 Unauthorized)";
      liveDot.classList.add("offline");
    }
  }

  refreshVideoSrc();

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2600);
  }

  async function sendControl(action, extra = {}) {
    try {
      const res = await fetch("/api/control", {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ action, ...extra }),
      });
      if (res.status === 401) {
        handleUnauthorized();
        return null;
      }
      const data = await res.json();
      if (data.message) showToast(data.message);
      if (action === "snapshot") {
        setTimeout(fetchEvents, 700);
      }
      return data;
    } catch (err) {
      showToast("Không gửi được lệnh tới server");
      return null;
    }
  }

  // Bind buttons
  $("btnCalibrate").addEventListener("click", () => sendControl("calibrate"));
  $("btnCalibrate2").addEventListener("click", () => sendControl("calibrate"));
  $("btnReset").addEventListener("click", () => sendControl("reset"));
  $("btnMirror").addEventListener("click", () => sendControl("toggle_mirror"));
  $("btnSnapshot").addEventListener("click", () => sendControl("snapshot"));
  $("btnRefreshEvents").addEventListener("click", fetchEvents);

  $("btnFullscreen").addEventListener("click", () => {
    const stage = $("videoStage");
    if (!document.fullscreenElement) {
      stage.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  });

  // Bind toggles
  chkPoseAlert.addEventListener("change", () => sendControl("toggle_pose_alert"));
  chkAudio.addEventListener("change", () => sendControl("toggle_audio"));
  chkOverlay.addEventListener("change", () => sendControl("toggle_overlay"));

  // Bind sliders
  function bindSlider(inputEl, labelEl, key, fmt) {
    inputEl.addEventListener("input", () => {
      slidersDirtyUntil = Date.now() + 1500;
      labelEl.textContent = fmt(inputEl.value);
    });
    inputEl.addEventListener("change", () => {
      slidersDirtyUntil = Date.now() + 1000;
      sendControl("update_thresholds", { [key]: parseFloat(inputEl.value) });
    });
  }

  bindSlider(rngEyeThresh, lblEyeThresh, "eye_thresh", (v) => Number(v).toFixed(2));
  bindSlider(rngYawnThresh, lblYawnThresh, "yawn_thresh", (v) => Number(v).toFixed(2));
  bindSlider(rngPitchThresh, lblPitchThresh, "pitch_thresh", (v) => `${Number(v).toFixed(0)}°`);

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
    const k = e.key.toLowerCase();
    if (k === "c") sendControl("calibrate");
    else if (k === "r") sendControl("reset");
    else if (k === "escape") closeModal();
  });

  // Modal controls
  function openModal(ev) {
    modalTitle.textContent = `${ev.reason} — ${ev.time}`;
    modalImg.src = ev.image_url ? withTokenUrl(ev.image_url) : "";
    modalImg.style.display = ev.image_url ? "block" : "none";
    const metaPairs = [
      ["Mức cảnh báo", ev.level || "--"],
      ["PERCLOS", ev.perclos != null ? `${(ev.perclos * 100).toFixed(1)}%` : "--"],
      ["Nhắm liên tục", ev.consec_closed_sec != null ? `${ev.consec_closed_sec}s` : "--"],
      ["Eye Prob", ev.eye_closed_prob != null ? `${(ev.eye_closed_prob * 100).toFixed(0)}%` : "--"],
      ["Yawn Prob", ev.yawn_prob != null ? `${(ev.yawn_prob * 100).toFixed(0)}%` : "--"],
    ];
    modalMeta.innerHTML = metaPairs
      .map(([k, v]) => `<div class="modal-meta-item"><span>${k}</span><strong class="mono">${v}</strong></div>`)
      .join("");
    eventModal.classList.remove("hidden");
  }

  function closeModal() {
    eventModal.classList.add("hidden");
  }

  $("modalClose").addEventListener("click", closeModal);
  $("modalBackdrop").addEventListener("click", closeModal);

  // Realtime Canvas Chart
  const canvas = $("telemetryChart");
  const ctx = canvas.getContext("2d");

  function drawChart(eyeThresh) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width));
    const h = Math.max(120, Math.floor(rect.height));

    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const padL = 34;
    const padR = 10;
    const padT = 10;
    const padB = 20;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Grid lines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    ctx.font = "11px Consolas, monospace";
    ctx.fillStyle = "#64748b";

    [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
      const y = padT + plotH * (1 - v);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(`${Math.round(v * 100)}%`, 2, y + 3);
    });

    // Eye threshold dashed line
    const yThresh = padT + plotH * (1 - Math.min(1, Math.max(0, eyeThresh)));
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.beginPath();
    ctx.moveTo(padL, yThresh);
    ctx.lineTo(w - padR, yThresh);
    ctx.stroke();
    ctx.restore();

    function plotSeries(arr, stroke, fill) {
      if (arr.length < 2) return;
      ctx.beginPath();
      arr.forEach((val, idx) => {
        const x = padL + (idx / (MAX_POINTS - 1)) * plotW;
        const y = padT + plotH * (1 - Math.min(1, Math.max(0, val)));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2;
      ctx.stroke();

      if (fill) {
        const lastX = padL + ((arr.length - 1) / (MAX_POINTS - 1)) * plotW;
        ctx.lineTo(lastX, padT + plotH);
        ctx.lineTo(padL, padT + plotH);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      }
    }

    plotSeries(history.eye, "#38bdf8", "rgba(56, 189, 248, 0.12)");
    plotSeries(history.yawn, "#f59e0b", null);
    plotSeries(history.perclos, "#f43f5e", "rgba(244, 63, 94, 0.10)");

    ctx.restore();
  }

  function updateUI(st) {
    // Topbar status
    const lvl = st.level || "NORMAL";
    statusBanner.classList.remove("level-normal", "level-warning", "level-critical");
    videoCard.classList.remove("state-warning", "state-critical");

    if (lvl === "ALERT_LEVEL_2_CRITICAL") {
      statusBanner.classList.add("level-critical");
      videoCard.classList.add("state-critical");
      statusLevel.textContent = "KHẨN CẤP CẤP 2";
    } else if (lvl === "ALERT_LEVEL_1_WARNING") {
      statusBanner.classList.add("level-warning");
      videoCard.classList.add("state-warning");
      statusLevel.textContent = "CẢNH BÁO CẤP 1";
    } else {
      statusBanner.classList.add("level-normal");
      statusLevel.textContent = "AN TOÀN";
    }
    statusReason.textContent = st.reason || "Lái xe bình thường";

    // Header performance
    hdrFps.textContent = Number(st.fps || 0).toFixed(1);
    hdrLatency.textContent = `${Number(st.latency_ms || 0).toFixed(1)} ms`;
    hdrBackend.textContent = (st.backend_core || "--").replace("ONNXRuntime(", "ORT:").replace(")", "");

    // Video badges
    liveDot.classList.toggle("offline", !st.camera_ok);
    if (st.face_detected) {
      faceBadge.textContent = "Đã khóa khuôn mặt";
      faceBadge.className = "badge badge-ok";
    } else {
      faceBadge.textContent = st.camera_ok ? "Chưa thấy mặt" : "Camera tắt";
      faceBadge.className = "badge badge-muted";
    }
    hudFaceScore.textContent = Number(st.face_score || 0).toFixed(2);
    hudClosedSec.textContent = `${Number(st.consec_closed_sec || 0).toFixed(1)}s`;

    // PERCLOS Gauge
    const perclos = Math.min(1, Math.max(0, Number(st.perclos || 0)));
    const pct = perclos * 100;
    perclosValue.textContent = `${pct.toFixed(1)}%`;
    const offset = GAUGE_CIRCUMFERENCE * (1 - Math.min(1, perclos / 0.4)); // 40% fills ring visually
    perclosArc.style.strokeDashoffset = offset.toFixed(2);
    const s = st.settings || {};
    if (perclos >= (s.perclos_critical || 0.2)) {
      perclosArc.style.stroke = "#ef4444";
    } else if (perclos >= (s.perclos_warning || 0.15)) {
      perclosArc.style.stroke = "#f59e0b";
    } else {
      perclosArc.style.stroke = "#10b981";
    }

    // Core probabilities
    const eyeP = Math.round(Number(st.eye_ema ?? st.eye_closed_prob ?? 0) * 100);
    const yawnP = Math.round(Number(st.yawn_ema ?? st.yawn_prob ?? 0) * 100);
    const drowsyP = Math.round(Number(st.drowsy_prob || 0) * 100);

    valEye.textContent = `${eyeP}%`;
    barEye.style.width = `${eyeP}%`;
    valYawn.textContent = `${yawnP}%`;
    barYawn.style.width = `${yawnP}%`;
    valDrowsy.textContent = `${drowsyP}%`;
    barDrowsy.style.width = `${drowsyP}%`;

    statClosedSec.textContent = `${Number(st.consec_closed_sec || 0).toFixed(1)} s`;
    statYawnSec.textContent = `${Number(st.yawn_sec_in_window || 0).toFixed(1)} s`;

    // Head pose radar
    const yaw = Number(st.yaw || 0);
    const pitch = Number(st.pitch || 0);
    const roll = Number(st.roll || 0);
    valYaw.textContent = `${yaw >= 0 ? "+" : ""}${yaw.toFixed(1)}°`;
    valPitch.textContent = `${pitch >= 0 ? "+" : ""}${pitch.toFixed(1)}°`;
    valRoll.textContent = `${roll >= 0 ? "+" : ""}${roll.toFixed(1)}°`;

    const nx = Math.max(-1, Math.min(1, yaw / 45));
    const ny = Math.max(-1, Math.min(1, -pitch / 40)); // negative pitch = nodding down -> dot goes down
    poseDot.style.left = `${50 + nx * 38}%`;
    poseDot.style.top = `${50 + ny * 38}%`;
    poseDot.style.background = pitch < (s.pitch_thresh ?? -25) ? "#ef4444" : "#38bdf8";

    // Sync controls
    if (s) {
      chkPoseAlert.checked = Boolean(s.pose_alert_enabled);
      chkAudio.checked = Boolean(s.audio_enabled);
      chkOverlay.checked = Boolean(s.overlay_enabled);

      if (Date.now() > slidersDirtyUntil) {
        if (s.eye_thresh != null) {
          rngEyeThresh.value = s.eye_thresh;
          lblEyeThresh.textContent = Number(s.eye_thresh).toFixed(2);
        }
        if (s.yawn_thresh != null) {
          rngYawnThresh.value = s.yawn_thresh;
          lblYawnThresh.textContent = Number(s.yawn_thresh).toFixed(2);
        }
        if (s.pitch_thresh != null) {
          rngPitchThresh.value = s.pitch_thresh;
          lblPitchThresh.textContent = `${Number(s.pitch_thresh).toFixed(0)}°`;
        }
      }
    }

    // Session alert log
    const logs = st.alert_history || [];
    if (logs.length === 0) {
      alertLog.innerHTML = '<div class="empty-state">Chưa có cảnh báo nào trong phiên này.</div>';
    } else {
      alertLog.innerHTML = logs
        .slice(0, 12)
        .map((item) => {
          const isCrit = item.level === "ALERT_LEVEL_2_CRITICAL";
          return `
            <div class="log-row ${isCrit ? "crit" : ""}">
              <span>${item.reason}</span>
              <span class="log-time mono">${item.time}</span>
            </div>
          `;
        })
        .join("");
    }

    // Push chart data
    history.eye.push(Number(st.eye_ema ?? st.eye_closed_prob ?? 0));
    history.yawn.push(Number(st.yawn_ema ?? st.yawn_prob ?? 0));
    history.perclos.push(perclos);
    if (history.eye.length > MAX_POINTS) {
      history.eye.shift();
      history.yawn.shift();
      history.perclos.shift();
    }
    drawChart(s.eye_thresh ?? 0.65);

    // Refresh events gallery periodically or on critical alert
    if (lvl === "ALERT_LEVEL_2_CRITICAL" && Date.now() - lastEventRefresh > 6000) {
      fetchEvents();
    }
  }

  async function fetchEvents() {
    lastEventRefresh = Date.now();
    try {
      const res = await fetch("/api/events", { headers: authHeaders() });
      if (res.status === 401) {
        handleUnauthorized();
        return;
      }
      const data = await res.json();
      const events = data.events || [];
      eventCountBadge.textContent = `${events.length} sự kiện`;

      if (events.length === 0) {
        eventsGrid.innerHTML = '<div class="empty-state">Chưa có sự kiện nào được ghi trong thư mục <code>events/</code>.</div>';
        return;
      }

      eventsGrid.innerHTML = "";
      events.forEach((ev) => {
        const card = document.createElement("div");
        card.className = "event-item";
        const thumbUrl = ev.image_url ? withTokenUrl(ev.image_url) : "";
        card.innerHTML = `
          ${thumbUrl ? `<img class="event-thumb" src="${thumbUrl}" alt="${ev.id}" loading="lazy" />` : '<div class="event-thumb"></div>'}
          <div class="event-info">
            <div class="event-reason" title="${ev.reason}">${ev.reason}</div>
            <div class="event-time mono">${ev.time}</div>
          </div>
        `;
        card.addEventListener("click", () => openModal(ev));
        eventsGrid.appendChild(card);
      });
    } catch (_) {
      // Ignore transient errors
    }
  }

  async function pollState() {
    try {
      const res = await fetch("/api/state", { cache: "no-store", headers: authHeaders() });
      if (res.status === 401) {
        handleUnauthorized();
      } else if (res.ok) {
        const data = await res.json();
        updateUI(data);
      }
    } catch (_) {
      statusReason.textContent = "Mất kết nối tới server DMS...";
      liveDot.classList.add("offline");
    } finally {
      setTimeout(pollState, 200);
    }
  }

  fetchEvents();
  pollState();
})();
