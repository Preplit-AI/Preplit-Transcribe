(() => {
  "use strict";

  const CSRF_HEADER = { "X-Requested-With": "PreplitTestUI" };
  const DEFAULT_BRAND_SUBTITLE = "Fast VAD · Modal Qwen3-ASR-1.7B · OpenRouter";

  const els = {
    brandSubtitle: document.getElementById("brand-subtitle"),
    globalAlert: document.getElementById("global-alert"),
    sessionControls: document.getElementById("session-controls"),
    sessionUser: document.getElementById("session-user"),
    logoutBtn: document.getElementById("logout-btn"),
    loginSection: document.getElementById("login-section"),
    loginForm: document.getElementById("login-form"),
    usernameInput: document.getElementById("username"),
    passwordInput: document.getElementById("password"),
    togglePasswordBtn: document.getElementById("toggle-password"),
    loginError: document.getElementById("login-error"),
    loginSubmit: document.getElementById("login-submit"),
    dashboardSection: document.getElementById("dashboard-section"),
    transcribeForm: document.getElementById("transcribe-form"),
    modeRecord: document.getElementById("mode-record"),
    modeUpload: document.getElementById("mode-upload"),
    recordPanel: document.getElementById("record-panel"),
    uploadPanel: document.getElementById("upload-panel"),
    recordToggleBtn: document.getElementById("record-toggle-btn"),
    recordClearBtn: document.getElementById("record-clear-btn"),
    recordIndicator: document.getElementById("record-indicator"),
    recordStatus: document.getElementById("record-status"),
    recordTimer: document.getElementById("record-timer"),
    audioFileInput: document.getElementById("audio-file"),
    audioPreviewBox: document.getElementById("audio-preview-box"),
    audioPreviewName: document.getElementById("audio-preview-name"),
    audioPreview: document.getElementById("audio-preview"),
    summaryLanguage: document.getElementById("summary-language"),
    courseKeywords: document.getElementById("course-keywords"),
    translateTranscript: document.getElementById("translate-transcript"),
    skipSummary: document.getElementById("skip-summary"),
    transcribeError: document.getElementById("transcribe-error"),
    transcribeSubmit: document.getElementById("transcribe-submit"),
    completionBadge: document.getElementById("completion-badge"),
    progressBox: document.getElementById("progress-box"),
    progressStage: document.getElementById("progress-stage"),
    transcribeProgress: document.getElementById("transcribe-progress"),
    progressEta: document.getElementById("progress-eta"),
    progressPct: document.getElementById("progress-pct"),
    elapsedTimer: document.getElementById("elapsed-timer"),
    resultsSection: document.getElementById("results-section"),
    resultsWarnings: document.getElementById("results-warnings"),
    statOriginal: document.getElementById("stat-original"),
    statTrimmed: document.getElementById("stat-trimmed"),
    statSilence: document.getElementById("stat-silence"),
    statLanguage: document.getElementById("stat-language"),
    statModal: document.getElementById("stat-modal"),
    statDeleted: document.getElementById("stat-deleted"),
    summaryEmpty: document.getElementById("summary-empty"),
    summaryContent: document.getElementById("summary-content"),
    sumTitle: document.getElementById("sum-title"),
    sumTldr: document.getElementById("sum-tldr"),
    sumKeypoints: document.getElementById("sum-keypoints"),
    sumTermsWrap: document.getElementById("sum-terms-wrap"),
    sumTermsBody: document.getElementById("sum-terms-body"),
    sumQuestionsWrap: document.getElementById("sum-questions-wrap"),
    sumQuestions: document.getElementById("sum-questions"),
    sumActionsWrap: document.getElementById("sum-actions-wrap"),
    sumActions: document.getElementById("sum-actions"),
    toggleRawJsonBtn: document.getElementById("toggle-raw-json-btn"),
    rawJsonPanel: document.getElementById("raw-json-panel"),
    rawJsonCode: document.getElementById("raw-json-code"),
    translatedCard: document.getElementById("translated-card"),
    copyTranslatedBtn: document.getElementById("copy-translated-btn"),
    translatedTextBody: document.getElementById("translated-text-body"),
    copyTranscriptBtn: document.getElementById("copy-transcript-btn"),
    transcriptEmpty: document.getElementById("transcript-empty"),
    transcriptSegments: document.getElementById("transcript-segments"),
    historyEmpty: document.getElementById("history-empty"),
    historyList: document.getElementById("history-list"),
    clearHistoryBtn: document.getElementById("clear-history-btn"),
    liveAnnouncer: document.getElementById("live-announcer"),
  };

  let mediaRecorder = null;
  let mediaStream = null;
  let recordedChunks = [];
  let recordedBlob = null;
  let recordedMime = "audio/webm";
  let previewObjectUrl = null;
  let recordStartTime = 0;
  let recordedDurationSeconds = 0;
  let selectedFileDurationSeconds = 0;
  let activePreviewLabelBase = "";
  let recordTimerId = null;
  let elapsedTimerId = null;
  let activeRunAbort = null;
  let lastTranscriptText = "";
  let lastTranslatedText = "";

  const supportsUserInvalid = CSS.supports("selector(:user-invalid)");
  const dirtyState = new WeakMap();
  const flaggedAria = new WeakSet();

  function announce(message) {
    els.liveAnnouncer.textContent = "";
    window.setTimeout(() => {
      els.liveAnnouncer.textContent = message;
    }, 50);
  }

  function linkError(el, shown) {
    const errorId = el.dataset.error;
    if (!errorId) return;
    const ids = (el.getAttribute("aria-describedby") || "")
      .split(/\s+/)
      .filter((id) => id && id !== errorId);
    if (shown) ids.push(errorId);
    if (ids.length) {
      el.setAttribute("aria-describedby", ids.join(" "));
    } else {
      el.removeAttribute("aria-describedby");
    }
  }

  function syncFieldValidity(el, announceErr = false) {
    if (!el.matches?.("input, select, textarea")) return;
    let isInvalid = false;

    if (supportsUserInvalid) {
      isInvalid = el.matches(":user-invalid") || (el.classList.contains("user-invalid-fallback") && !el.validity.valid);
      if (el.validity.valid) {
        el.classList.remove("user-invalid-fallback");
      }
    } else {
      const state = dirtyState.get(el);
      if (state && state.hasInteracted && state.hasBlurred) {
        isInvalid = !el.validity.valid;
        el.classList.toggle("user-invalid-fallback", isInvalid);
        el.classList.toggle("user-valid-fallback", !isInvalid);
      }
    }

    if (isInvalid) {
      el.setAttribute("aria-invalid", "true");
      linkError(el, true);
      flaggedAria.add(el);
      if (announceErr) {
        const errNode = document.getElementById(el.dataset.error || "");
        if (errNode) announce(errNode.textContent.trim());
      }
    } else if (flaggedAria.has(el) || el.getAttribute("aria-invalid") !== "true") {
      el.setAttribute("aria-invalid", "false");
      linkError(el, false);
      flaggedAria.delete(el);
    }
  }

  function initFieldValidation(form) {
    form.querySelectorAll("input, select, textarea").forEach((el) => {
      el.setAttribute("aria-invalid", "false");
    });

    form.addEventListener(
      "blur",
      (e) => {
        if (!supportsUserInvalid && e.target.checkValidity) {
          const st = dirtyState.get(e.target) || { hasInteracted: false, hasBlurred: false };
          st.hasBlurred = true;
          dirtyState.set(e.target, st);
        }
        syncFieldValidity(e.target, true);
      },
      true
    );

    form.addEventListener("input", (e) => {
      if (!supportsUserInvalid && e.target.checkValidity) {
        const st = dirtyState.get(e.target) || { hasInteracted: false, hasBlurred: false };
        st.hasInteracted = true;
        dirtyState.set(e.target, st);
      }
      if (e.target.hasAttribute("aria-invalid")) {
        syncFieldValidity(e.target, false);
      }
    });

    form.addEventListener(
      "invalid",
      (e) => {
        if (!supportsUserInvalid) {
          dirtyState.set(e.target, { hasInteracted: true, hasBlurred: true });
        } else if (e.target.classList) {
          e.target.classList.add("user-invalid-fallback");
        }
        syncFieldValidity(e.target, false);
      },
      true
    );
  }

  function formatDuration(seconds) {
    const total = Math.max(0, Math.round(seconds));
    const mins = Math.floor(total / 60);
    const secs = total % 60;
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  function formatStopwatch(seconds) {
    const clamped = Math.max(0, seconds);
    const mins = Math.floor(clamped / 60);
    const secs = Math.floor(clamped % 60);
    const tenths = Math.floor((clamped * 10) % 10);
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
  }

  const STAGE_KEYS = ["upload", "decode", "vad_encode", "r2_upload", "modal", "openrouter"];
  const COMPACT_TOKEN_LANGS = new Set([
    "English",
    "Chinese (Simplified)",
    "Japanese",
    "Korean",
  ]);

  function formatEstimate(seconds) {
    const s = Math.max(1, Math.round(seconds));
    if (s < 60) return `~${s}s`;
    const mins = Math.floor(s / 60);
    const secs = s % 60;
    return secs === 0 ? `~${mins}m` : `~${mins}m ${secs}s`;
  }

  function computeStepEstimates({
    rawDurationSec = 0,
    trimmedDurationSec = 0,
    sizeBytes = 0,
    skipSummary = false,
    translateTranscript = false,
    summaryLanguage = "English",
  }) {
    const effectiveRawSec =
      Number.isFinite(rawDurationSec) && rawDurationSec > 0
        ? rawDurationSec
        : Math.max(10, (sizeBytes || 0) / 8000);
    const rawHours = effectiveRawSec / 3600;
    const speechHours =
      Number.isFinite(trimmedDurationSec) && trimmedDurationSec > 0
        ? trimmedDurationSec / 3600
        : rawHours * 0.84;
    const sizeMB = Math.max(0.05, (sizeBytes || 0) / (1024 * 1024));

    const upload = 0.35 + sizeMB / 18.0;
    const decode = 0.20 + 3.45 * rawHours;
    const vad_encode = 0.25 * rawHours + 2.00 * speechHours;
    const r2_upload = 0.25 + 1.50 * speechHours;
    const localPrep = decode + vad_encode + r2_upload;
    const residualColdStart = Math.max(0, 6.2 - localPrep);
    const modal = 1.40 + residualColdStart + 11.5 * speechHours;

    const summarySec = skipSummary ? 0 : 2.2 + 2.0 * speechHours;
    const transRate = COMPACT_TOKEN_LANGS.has(summaryLanguage) ? 48.0 : 65.0;
    const translateSec = translateTranscript ? 3.5 + transRate * speechHours : 0;
    const openrouter = Math.max(summarySec, translateSec);
    const poll = 0.5;

    return {
      upload,
      decode,
      vad_encode,
      r2_upload,
      modal,
      openrouter,
      poll,
      total: upload + decode + vad_encode + r2_upload + modal + openrouter + poll,
    };
  }

  function classifyStageIndex(stageText) {
    const s = String(stageText || "").toLowerCase();
    if (s.includes("uploading audio to server")) return 0;
    if (s.includes("queued") || s.includes("decoding audio")) return 1;
    if (s.includes("trimming silence")) return 2;
    if (s.includes("cloudflare r2") && s.includes("uploading")) return 3;
    if (s.includes("modal gpu")) return 4;
    if (s.includes("r2 audio deleted") || s.includes("generating summary") || s.includes("translating") || s.includes("deepseek")) return 5;
    return 1;
  }

  function updatePreviewLabel(durationSeconds, sizeBytes) {
    if (!activePreviewLabelBase) return;
    const durLabel =
      Number.isFinite(durationSeconds) && durationSeconds > 0
        ? ` · ${formatDuration(durationSeconds)}`
        : "";
    const steps = computeStepEstimates({
      rawDurationSec: durationSeconds,
      sizeBytes,
      skipSummary: els.skipSummary.checked,
      translateTranscript: els.translateTranscript.checked,
      summaryLanguage: els.summaryLanguage.value,
    });
    els.audioPreviewName.textContent = `${activePreviewLabelBase}${durLabel} · Est. ${formatEstimate(steps.total)}`;
  }

  function refreshActivePreviewLabel() {
    if (!activePreviewLabelBase) return;
    if (els.modeRecord.checked && recordedBlob) {
      updatePreviewLabel(recordedDurationSeconds, recordedBlob.size);
    } else if (els.modeUpload.checked) {
      const file = els.audioFileInput.files?.[0];
      if (file) {
        updatePreviewLabel(selectedFileDurationSeconds, file.size);
      }
    }
  }

  function formatTimestamp(seconds) {
    const total = Math.max(0, seconds);
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = Math.floor(total % 60);
    if (hrs > 0) {
      return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    }
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  function revokePreviewUrl() {
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    activePreviewLabelBase = "";
    els.audioPreview.removeAttribute("src");
    els.audioPreview.load();
    els.audioPreviewBox.hidden = true;
    els.audioPreviewName.textContent = "";
  }

  function setPreviewMedia(blobOrFile, label, knownDuration = 0) {
    revokePreviewUrl();
    activePreviewLabelBase = label;
    previewObjectUrl = URL.createObjectURL(blobOrFile);
    els.audioPreview.src = previewObjectUrl;
    updatePreviewLabel(knownDuration, blobOrFile.size);
    els.audioPreviewBox.hidden = false;
  }

  els.audioPreview.addEventListener("loadedmetadata", () => {
    const dur = els.audioPreview.duration;
    if (Number.isFinite(dur) && dur > 0) {
      if (els.modeUpload.checked) {
        selectedFileDurationSeconds = dur;
        const file = els.audioFileInput.files?.[0];
        updatePreviewLabel(dur, file?.size || 0);
      } else if (recordedBlob && recordedDurationSeconds <= 0) {
        recordedDurationSeconds = dur;
        updatePreviewLabel(dur, recordedBlob.size);
      }
    }
  });

  function stopMediaTracks() {
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
  }

  function clearRecordingState() {
    if (recordTimerId) {
      window.clearInterval(recordTimerId);
      recordTimerId = null;
    }
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
    stopMediaTracks();
    recordedChunks = [];
    recordedBlob = null;
    recordedDurationSeconds = 0;
    els.recordToggleBtn.textContent = "Start recording";
    els.recordToggleBtn.classList.remove("btn-danger");
    els.recordToggleBtn.classList.add("btn-accent");
    els.recordToggleBtn.setAttribute("aria-pressed", "false");
    els.recordClearBtn.hidden = true;
    els.recordIndicator.hidden = true;
    els.recordStatus.textContent = "Ready to record";
    els.recordTimer.textContent = "00:00";
    if (els.modeRecord.checked) {
      revokePreviewUrl();
    }
  }

  function renderHistory(items) {
    els.historyList.replaceChildren();
    if (!Array.isArray(items) || items.length === 0) {
      els.historyEmpty.hidden = false;
      return;
    }
    els.historyEmpty.hidden = true;
    for (const item of items) {
      const li = document.createElement("li");
      li.className = "history-item";

      const meta = document.createElement("div");
      meta.className = "history-meta";

      const title = document.createElement("span");
      title.className = "history-title";
      const sumTitle = item.result?.summary?.title;
      title.textContent = sumTitle ? `${sumTitle} (${item.filename})` : item.filename;

      const sub = document.createElement("span");
      sub.className = "history-sub";
      const when = new Date((item.created_at || 0) * 1000).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
      const lang = item.result?.summary_language || "-";
      const origSec = Number(item.result?.audio_stats?.original_duration_seconds || 0).toFixed(1);
      sub.textContent = `${when} · ${lang} · ${origSec}s`;

      meta.append(title, sub);

      const loadBtn = document.createElement("button");
      loadBtn.type = "button";
      loadBtn.className = "btn btn-secondary btn-sm";
      loadBtn.textContent = "View result";
      loadBtn.addEventListener("click", () => {
        if (item.result) {
          renderResults(item.result);
          els.resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });

      li.append(meta, loadBtn);
      els.historyList.appendChild(li);
    }
  }

  async function refreshHistory() {
    try {
      const resp = await fetch("/api/test-history", { credentials: "same-origin" });
      if (!resp.ok) return;
      const data = await resp.json();
      renderHistory(data.items || []);
    } catch {
      // non-critical, skip if history refresh fails
    }
  }

  function showAuthView(authenticated, username = "", openrouterModel = "") {
    if (authenticated) {
      if (els.brandSubtitle) {
        const modelLabel = openrouterModel ? (openrouterModel.split("/").pop() || openrouterModel) : "";
        els.brandSubtitle.textContent = modelLabel
          ? `${DEFAULT_BRAND_SUBTITLE} (${modelLabel})`
          : DEFAULT_BRAND_SUBTITLE;
      }
      els.loginSection.hidden = true;
      els.dashboardSection.hidden = false;
      els.sessionControls.hidden = false;
      els.sessionUser.textContent = `Signed in as ${username}`;
      refreshHistory();
    } else {
      if (els.brandSubtitle) {
        els.brandSubtitle.textContent = DEFAULT_BRAND_SUBTITLE;
      }
      if (activeRunAbort) {
        activeRunAbort.abort();
        activeRunAbort = null;
      }
      clearRecordingState();
      revokePreviewUrl();
      els.audioFileInput.value = "";
      selectedFileDurationSeconds = 0;
      els.completionBadge.hidden = true;
      els.progressBox.hidden = true;
      els.resultsSection.hidden = true;
      els.historyList.replaceChildren();
      els.dashboardSection.hidden = true;
      els.sessionControls.hidden = true;
      els.loginSection.hidden = false;
      els.passwordInput.value = "";
    }
  }

  async function checkSession() {
    try {
      const resp = await fetch("/api/auth/session", { credentials: "same-origin" });
      if (!resp.ok) {
        throw new Error(`Session check failed (${resp.status})`);
      }
      const data = await resp.json();
      showAuthView(Boolean(data.authenticated), data.username || "", data.openrouter_model || "");
    } catch (err) {
      els.globalAlert.textContent = err.message || "Unable to verify session.";
      els.globalAlert.hidden = false;
    }
  }

  els.togglePasswordBtn.addEventListener("click", () => {
    const showing = els.passwordInput.type === "text";
    els.passwordInput.type = showing ? "password" : "text";
    els.togglePasswordBtn.textContent = showing ? "Show" : "Hide";
    els.togglePasswordBtn.setAttribute("aria-pressed", showing ? "false" : "true");
    els.togglePasswordBtn.setAttribute("aria-label", showing ? "Show password" : "Hide password");
  });

  els.loginForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    els.loginError.hidden = true;
    els.loginError.textContent = "";

    if (!els.loginForm.checkValidity()) {
      const firstInvalid = els.loginForm.querySelector(":invalid");
      if (firstInvalid) firstInvalid.focus();
      return;
    }

    els.loginSubmit.disabled = true;
    els.loginSubmit.textContent = "Signing in...";

    try {
      const resp = await fetch("/api/auth/login", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", ...CSRF_HEADER },
        body: JSON.stringify({
          username: els.usernameInput.value.trim(),
          password: els.passwordInput.value,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || `Login failed (${resp.status})`);
      }
      showAuthView(true, data.username || els.usernameInput.value.trim(), data.openrouter_model || "");
      announce("Signed in successfully.");
    } catch (err) {
      els.loginError.textContent = err.message || "Authentication failed.";
      els.loginError.hidden = false;
    } finally {
      els.loginSubmit.disabled = false;
      els.loginSubmit.textContent = "Sign in";
    }
  });

  els.logoutBtn.addEventListener("click", async () => {
    try {
      await fetch("/api/auth/logout", {
        method: "POST",
        credentials: "same-origin",
        headers: { ...CSRF_HEADER },
      });
    } finally {
      showAuthView(false);
      announce("Signed out.");
    }
  });

  function updateInputMode() {
    const isRecord = els.modeRecord.checked;
    els.recordPanel.hidden = !isRecord;
    els.uploadPanel.hidden = isRecord;
    els.transcribeError.hidden = true;

    if (isRecord) {
      if (recordedBlob) {
        setPreviewMedia(
          recordedBlob,
          `Recorded clip (${(recordedBlob.size / 1024).toFixed(1)} KB)`,
          recordedDurationSeconds
        );
      } else {
        revokePreviewUrl();
      }
    } else {
      const file = els.audioFileInput.files?.[0];
      if (file) {
        setPreviewMedia(file, `Selected file: ${file.name}`, selectedFileDurationSeconds);
      } else {
        revokePreviewUrl();
      }
    }
  }

  els.modeRecord.addEventListener("change", updateInputMode);
  els.modeUpload.addEventListener("change", updateInputMode);

  els.audioFileInput.addEventListener("change", () => {
    els.transcribeError.hidden = true;
    els.completionBadge.hidden = true;
    els.progressBox.hidden = true;
    selectedFileDurationSeconds = 0;
    const file = els.audioFileInput.files?.[0];
    if (file) {
      setPreviewMedia(file, `Selected file: ${file.name}`, 0);
    } else {
      revokePreviewUrl();
    }
  });

  els.summaryLanguage.addEventListener("change", refreshActivePreviewLabel);
  els.translateTranscript.addEventListener("change", refreshActivePreviewLabel);
  els.skipSummary.addEventListener("change", refreshActivePreviewLabel);

  function pickRecorderMimeType() {
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    for (const mime of candidates) {
      if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(mime)) {
        return mime;
      }
    }
    return "";
  }

  els.recordToggleBtn.addEventListener("click", async () => {
    els.transcribeError.hidden = true;

    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
      els.transcribeError.textContent = "Browser microphone recording is unavailable here. Use Upload audio file instead.";
      els.transcribeError.hidden = false;
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      els.transcribeError.textContent = `Microphone permission denied or unavailable: ${err.message}`;
      els.transcribeError.hidden = false;
      return;
    }

    recordedChunks = [];
    recordedBlob = null;
    revokePreviewUrl();

    const chosenMime = pickRecorderMimeType();
    mediaRecorder = chosenMime
      ? new MediaRecorder(mediaStream, { mimeType: chosenMime })
      : new MediaRecorder(mediaStream);
    recordedMime = mediaRecorder.mimeType || chosenMime || "audio/webm";

    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) {
        recordedChunks.push(event.data);
      }
    });

    mediaRecorder.addEventListener("stop", () => {
      if (recordTimerId) {
        window.clearInterval(recordTimerId);
        recordTimerId = null;
      }
      stopMediaTracks();
      els.recordIndicator.hidden = true;
      els.recordToggleBtn.textContent = "Start recording";
      els.recordToggleBtn.classList.remove("btn-danger");
      els.recordToggleBtn.classList.add("btn-accent");
      els.recordToggleBtn.setAttribute("aria-pressed", "false");

      if (recordedChunks.length > 0) {
        recordedDurationSeconds = Math.max(0.1, (Date.now() - recordStartTime) / 1000);
        recordedBlob = new Blob(recordedChunks, { type: recordedMime });
        els.recordStatus.textContent = "Recording ready";
        els.recordClearBtn.hidden = false;
        setPreviewMedia(
          recordedBlob,
          `Recorded clip (${(recordedBlob.size / 1024).toFixed(1)} KB)`,
          recordedDurationSeconds
        );
        announce("Recording stopped and ready to transcribe.");
      } else {
        recordedDurationSeconds = 0;
        els.recordStatus.textContent = "Ready to record";
      }
    });

    mediaRecorder.start(500);
    recordStartTime = Date.now();
    els.recordTimer.textContent = "00:00";
    recordTimerId = window.setInterval(() => {
      els.recordTimer.textContent = formatDuration((Date.now() - recordStartTime) / 1000);
    }, 250);

    els.recordToggleBtn.textContent = "Stop recording";
    els.recordToggleBtn.classList.remove("btn-accent");
    els.recordToggleBtn.classList.add("btn-danger");
    els.recordToggleBtn.setAttribute("aria-pressed", "true");
    els.recordClearBtn.hidden = true;
    els.recordIndicator.hidden = false;
    els.recordStatus.textContent = "Recording...";
  });

  els.recordClearBtn.addEventListener("click", () => {
    clearRecordingState();
    announce("Recording cleared.");
  });

  function renderTextList(listEl, items) {
    listEl.replaceChildren();
    for (const text of items) {
      const li = document.createElement("li");
      li.textContent = text;
      listEl.appendChild(li);
    }
  }

  function renderResults(data) {
    els.resultsSection.hidden = false;

    const warnings = Array.isArray(data.warnings) ? data.warnings : [];
    if (warnings.length > 0) {
      els.resultsWarnings.textContent = warnings.join(" ");
      els.resultsWarnings.hidden = false;
    } else {
      els.resultsWarnings.hidden = true;
      els.resultsWarnings.textContent = "";
    }

    const stats = data.audio_stats || {};
    els.statOriginal.textContent = `${Number(stats.original_duration_seconds || 0).toFixed(1)}s`;
    els.statTrimmed.textContent = `${Number(stats.trimmed_duration_seconds || 0).toFixed(1)}s`;
    els.statSilence.textContent = `${Number(stats.silence_removed_seconds || 0).toFixed(1)}s (${Number(stats.silence_removed_percent || 0).toFixed(1)}%)`;

    if (data.detected_language) {
      const pct = typeof data.language_probability === "number"
        ? ` (${Math.round(data.language_probability * 100)}%)`
        : "";
      els.statLanguage.textContent = `${data.detected_language}${pct}`;
    } else {
      els.statLanguage.textContent = data.no_speech_detected ? "No speech" : "Auto (multilingual)";
    }

    const gpuLabel = typeof data.modal_gpu === "string" && data.modal_gpu.trim()
      ? data.modal_gpu.trim()
      : "";
    const procSec = data.modal_processing_seconds;
    const estCost = data.estimated_modal_cost_usd;
    const gpuPrefix = gpuLabel ? `${gpuLabel} · ` : "";
    if (typeof procSec === "number" && typeof estCost === "number") {
      els.statModal.textContent = `${gpuPrefix}${procSec.toFixed(2)}s ($${estCost.toFixed(5)})`;
    } else if (typeof procSec === "number") {
      els.statModal.textContent = `${gpuPrefix}${procSec.toFixed(2)}s`;
    } else if (gpuLabel) {
      els.statModal.textContent = gpuLabel;
    } else {
      els.statModal.textContent = "-";
    }

    if (data.audio_deleted && data.r2_deleted !== false) {
      els.statDeleted.textContent = "Deleted (R2 + Local)";
    } else if (data.audio_deleted) {
      els.statDeleted.textContent = "Deleted";
    } else {
      els.statDeleted.textContent = "Cleanup pending (1hr TTL)";
    }

    const summary = data.summary;
    if (summary) {
      els.summaryEmpty.hidden = true;
      els.summaryContent.hidden = false;
      els.sumTitle.textContent = summary.title || "Untitled Lecture";
      els.sumTldr.textContent = summary.tldr || "";
      renderTextList(els.sumKeypoints, summary.key_points || []);

      const terms = Array.isArray(summary.terminology) ? summary.terminology : [];
      els.sumTermsBody.replaceChildren();
      if (terms.length > 0) {
        els.sumTermsWrap.hidden = false;
        for (const item of terms) {
          const tr = document.createElement("tr");
          const tdTerm = document.createElement("td");
          const tdOrig = document.createElement("td");
          const tdMean = document.createElement("td");
          tdTerm.textContent = item.term || "";
          tdOrig.textContent = item.original_script || "-";
          tdMean.textContent = item.meaning || "";
          tr.append(tdTerm, tdOrig, tdMean);
          els.sumTermsBody.appendChild(tr);
        }
      } else {
        els.sumTermsWrap.hidden = true;
      }

      const questions = Array.isArray(summary.study_questions) ? summary.study_questions : [];
      if (questions.length > 0) {
        els.sumQuestionsWrap.hidden = false;
        renderTextList(els.sumQuestions, questions);
      } else {
        els.sumQuestionsWrap.hidden = true;
      }

      const actions = Array.isArray(summary.action_items) ? summary.action_items : [];
      if (actions.length > 0) {
        els.sumActionsWrap.hidden = false;
        renderTextList(els.sumActions, actions);
      } else {
        els.sumActionsWrap.hidden = true;
      }
    } else {
      els.summaryContent.hidden = true;
      els.summaryEmpty.hidden = false;
    }

    els.rawJsonCode.textContent = JSON.stringify(data, null, 2);

    lastTranslatedText = (data.translated_text || "").trim();
    if (lastTranslatedText) {
      els.translatedTextBody.textContent = lastTranslatedText;
      els.translatedCard.hidden = false;
    } else {
      els.translatedTextBody.textContent = "";
      els.translatedCard.hidden = true;
    }

    lastTranscriptText = data.full_text || "";
    const segments = Array.isArray(data.segments) ? data.segments : [];
    els.transcriptSegments.replaceChildren();
    if (segments.length === 0) {
      els.transcriptEmpty.hidden = false;
    } else {
      els.transcriptEmpty.hidden = true;
      for (const seg of segments) {
        const li = document.createElement("li");
        li.className = "segment-item";

        const ts = document.createElement("span");
        ts.className = "segment-ts";
        ts.textContent = `[${formatTimestamp(seg.start)} - ${formatTimestamp(seg.end)}]`;

        const txt = document.createElement("span");
        txt.textContent = seg.text || "";

        li.append(ts, txt);
        els.transcriptSegments.appendChild(li);
      }
    }
  }

  els.toggleRawJsonBtn.addEventListener("click", () => {
    const expanded = els.toggleRawJsonBtn.getAttribute("aria-expanded") === "true";
    els.toggleRawJsonBtn.setAttribute("aria-expanded", expanded ? "false" : "true");
    els.rawJsonPanel.hidden = expanded;
  });

  async function copyTextWithFeedback(button, text, announcement) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      if (!button.dataset.origLabel) {
        button.dataset.origLabel = button.textContent;
      }
      if (button._copyTimer) {
        window.clearTimeout(button._copyTimer);
      }
      button.textContent = "Copied";
      announce(announcement);
      button._copyTimer = window.setTimeout(() => {
        button.textContent = button.dataset.origLabel || button.textContent;
        button._copyTimer = null;
      }, 1500);
    } catch {
      announce("Clipboard copy unavailable.");
    }
  }

  els.copyTranslatedBtn.addEventListener("click", () => {
    copyTextWithFeedback(
      els.copyTranslatedBtn,
      lastTranslatedText,
      "Translated transcript copied to clipboard."
    );
  });

  els.copyTranscriptBtn.addEventListener("click", () => {
    copyTextWithFeedback(
      els.copyTranscriptBtn,
      lastTranscriptText,
      "Full transcript copied to clipboard."
    );
  });

  els.clearHistoryBtn.addEventListener("click", async () => {
    try {
      const resp = await fetch("/api/test-history", {
        method: "DELETE",
        credentials: "same-origin",
        headers: { ...CSRF_HEADER },
      });
      if (resp.ok) {
        renderHistory([]);
        announce("Recent test run cache cleared.");
      }
    } catch {
      // ignore
    }
  });

  els.transcribeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    els.transcribeError.hidden = true;
    els.transcribeError.textContent = "";
    els.completionBadge.hidden = true;

    let uploadFile = null;
    let clipDuration = 0;
    if (els.modeRecord.checked) {
      if (mediaRecorder && mediaRecorder.state === "recording") {
        els.transcribeError.textContent = "Stop recording before submitting.";
        els.transcribeError.hidden = false;
        return;
      }
      if (!recordedBlob) {
        els.transcribeError.textContent = "Record an audio clip first, or switch to Upload audio file.";
        els.transcribeError.hidden = false;
        return;
      }
      const ext = recordedMime.includes("ogg")
        ? "ogg"
        : recordedMime.includes("mp4")
          ? "m4a"
          : "webm";
      uploadFile = new File([recordedBlob], `recording.${ext}`, { type: recordedMime });
      clipDuration = recordedDurationSeconds;
    } else {
      const selected = els.audioFileInput.files?.[0];
      if (!selected) {
        els.transcribeError.textContent = "Choose an audio file to upload.";
        els.transcribeError.hidden = false;
        els.audioFileInput.focus();
        return;
      }
      uploadFile = selected;
      clipDuration = selectedFileDurationSeconds;
    }

    const formData = new FormData();
    formData.append("file", uploadFile);
    formData.append("summary_language", els.summaryLanguage.value);
    formData.append("translate_transcript", els.translateTranscript.checked ? "true" : "false");
    formData.append("skip_summary", els.skipSummary.checked ? "true" : "false");
    const keywords = els.courseKeywords.value.trim();
    if (keywords) {
      formData.append("course_keywords", keywords);
    }

    const runOpts = {
      rawDurationSec: clipDuration,
      trimmedDurationSec: 0,
      sizeBytes: uploadFile.size,
      skipSummary: els.skipSummary.checked,
      translateTranscript: els.translateTranscript.checked,
      summaryLanguage: els.summaryLanguage.value,
    };
    let stepEst = computeStepEstimates(runOpts);
    let liveStage = "Uploading audio to server...";
    const startedAt = Date.now();
    let currentStageIdx = 0;
    let stageEnteredAt = startedAt;
    let maxPctSeen = 2;
    let completed = false;

    const setStageText = (newStage) => {
      liveStage = newStage;
      const nextIdx = classifyStageIndex(newStage);
      if (nextIdx > currentStageIdx) {
        currentStageIdx = nextIdx;
        stageEnteredAt = Date.now();
      }
    };

    const updateProgressUi = () => {
      const now = Date.now();
      const elapsedSec = (now - startedAt) / 1000;
      const stageElapsed = (now - stageEnteredAt) / 1000;
      els.elapsedTimer.textContent = formatStopwatch(elapsedSec);
      els.progressStage.textContent = liveStage;

      const stageKey = STAGE_KEYS[currentStageIdx];
      const stageBudget = stepEst[stageKey] || 0;
      let remCurrent;
      if (stageBudget <= 0) {
        remCurrent = 0;
      } else if (stageElapsed < stageBudget) {
        remCurrent = stageBudget - stageElapsed;
      } else {
        remCurrent = Math.max(0.5, 2.5 * Math.exp(-(stageElapsed - stageBudget) / 6));
      }

      let remFuture = stepEst.poll;
      for (let i = currentStageIdx + 1; i < STAGE_KEYS.length; i += 1) {
        remFuture += stepEst[STAGE_KEYS[i]];
      }

      const remainingSec = remCurrent + remFuture;
      const dynamicTotalSec = elapsedSec + remainingSec;

      const rawPct = Math.min(
        97,
        Math.max(2, Math.round((elapsedSec / Math.max(1, dynamicTotalSec)) * 96))
      );
      maxPctSeen = Math.max(maxPctSeen, rawPct);
      els.transcribeProgress.value = maxPctSeen;
      els.progressPct.textContent = `${maxPctSeen}%`;
      els.progressEta.textContent = `Est. ${formatEstimate(dynamicTotalSec)} total · ${formatEstimate(Math.max(1, Math.ceil(remainingSec)))} remaining`;
    };

    const runAbort = new AbortController();
    if (activeRunAbort) {
      activeRunAbort.abort();
    }
    activeRunAbort = runAbort;

    els.transcribeSubmit.disabled = true;
    els.progressBox.hidden = false;
    updateProgressUi();
    elapsedTimerId = window.setInterval(updateProgressUi, 100);

    try {
      const createResp = await fetch("/api/transcribe/jobs", {
        method: "POST",
        credentials: "same-origin",
        headers: { ...CSRF_HEADER },
        body: formData,
        signal: runAbort.signal,
      });

      if (createResp.status === 401) {
        showAuthView(false);
        throw new Error("Session expired. Please sign in again.");
      }

      const jobInit = await createResp.json().catch(() => ({}));
      if (!createResp.ok || !jobInit.job_id) {
        throw new Error(jobInit.detail || `Failed to start job (${createResp.status})`);
      }

      setStageText(jobInit.stage || "Queued for audio processing...");
      updateProgressUi();

      let finalResult = null;
      let transientErrors = 0;
      let refinedEstimateFromVad = false;

      while (true) {
        await new Promise((resolve, reject) => {
          const timer = window.setTimeout(resolve, 1000);
          runAbort.signal.addEventListener(
            "abort",
            () => {
              window.clearTimeout(timer);
              reject(new DOMException("Aborted", "AbortError"));
            },
            { once: true }
          );
        });

        let pollResp;
        try {
          pollResp = await fetch(
            `/api/transcribe/jobs/${encodeURIComponent(jobInit.job_id)}`,
            { credentials: "same-origin", signal: runAbort.signal }
          );
          transientErrors = 0;
        } catch (netErr) {
          if (runAbort.signal.aborted) {
            throw netErr;
          }
          transientErrors += 1;
          if (transientErrors > 3) {
            throw netErr;
          }
          continue;
        }

        if (pollResp.status === 401) {
          showAuthView(false);
          throw new Error("Session expired. Please sign in again.");
        }

        const job = await pollResp.json().catch(() => ({}));
        if (!pollResp.ok) {
          throw new Error(job.detail || `Job status check failed (${pollResp.status})`);
        }

        if (job.stage) {
          setStageText(job.stage);
        }
        if (!refinedEstimateFromVad && job.audio_stats) {
          const origDur = job.audio_stats.original_duration_seconds;
          const trimDur = job.audio_stats.trimmed_duration_seconds;
          if (typeof origDur === "number" && origDur > 0) {
            runOpts.rawDurationSec = origDur;
          }
          if (typeof trimDur === "number" && trimDur > 0) {
            runOpts.trimmedDurationSec = trimDur;
            refinedEstimateFromVad = true;
          }
          stepEst = computeStepEstimates(runOpts);
        }
        updateProgressUi();

        if (job.status === "completed") {
          finalResult = job.result;
          break;
        }
        if (job.status === "failed") {
          throw new Error(job.error || "Transcription failed.");
        }
      }

      if (!finalResult || typeof finalResult !== "object") {
        throw new Error("Transcription completed without a result payload.");
      }

      completed = true;
      const totalElapsed = (Date.now() - startedAt) / 1000;
      els.transcribeProgress.value = 100;
      els.progressPct.textContent = "100%";
      els.elapsedTimer.textContent = formatStopwatch(totalElapsed);
      els.progressStage.textContent = "Complete";
      els.progressEta.textContent = `Finished in ${totalElapsed.toFixed(1)}s`;
      els.completionBadge.textContent = `Finished in ${totalElapsed.toFixed(1)}s`;
      els.completionBadge.hidden = false;

      renderResults(finalResult);
      refreshHistory();
      announce(`Transcription complete in ${totalElapsed.toFixed(1)} seconds.`);
    } catch (err) {
      if (runAbort.signal.aborted) {
        return;
      }
      els.transcribeError.textContent = err.message || "Request failed.";
      els.transcribeError.hidden = false;
      announce(els.transcribeError.textContent);
    } finally {
      if (activeRunAbort === runAbort) {
        activeRunAbort = null;
      }
      if (elapsedTimerId) {
        window.clearInterval(elapsedTimerId);
        elapsedTimerId = null;
      }
      if (!completed) {
        els.progressBox.hidden = true;
      }
      els.transcribeSubmit.disabled = false;
    }
  });

  initFieldValidation(els.loginForm);
  initFieldValidation(els.transcribeForm);
  els.audioFileInput.value = "";
  updateInputMode();
  checkSession();
})();
