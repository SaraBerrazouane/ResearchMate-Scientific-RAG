const state = {
  papers: [],
  selectedDocIds: new Set(),
  searchType: "vector",
  useRerank: false,
  lastTurn: null, // { question, answer, contexts }
  citations: [],
  modal: { docId: null, title: "", page: 1, totalPages: 1, highlight: "" },
};

const el = {
  loginScreen: document.getElementById("login-screen"),
  loginForm: document.getElementById("login-form"),
  loginPassword: document.getElementById("login-password"),
  loginError: document.getElementById("login-error"),
  loginBtn: document.getElementById("login-btn"),
  openLibraryBtn: document.getElementById("open-library-btn"),
  libraryBadge: document.getElementById("library-badge"),
  emptyScreen: document.getElementById("empty-library-screen"),
  emptyDropZone: document.getElementById("empty-drop-zone"),
  emptyFileInput: document.getElementById("empty-file-input"),
  emptyBrowseBtn: document.getElementById("empty-browse-btn"),
  emptyUploadStatus: document.getElementById("empty-upload-status"),
  emptyIndexingState: document.getElementById("empty-indexing-state"),
  workspace: document.getElementById("workspace"),
  libraryDrawer: document.getElementById("library-drawer"),
  drawerBackdrop: document.getElementById("drawer-backdrop"),
  closeLibraryBtn: document.getElementById("close-library-btn"),
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("file-input"),
  browseBtn: document.getElementById("browse-btn"),
  uploadStatus: document.getElementById("upload-status"),
  paperList: document.getElementById("paper-list"),
  libraryCount: document.getElementById("library-count"),
  selectedCount: document.getElementById("selected-count"),
  toggleAllBtn: document.getElementById("toggle-all-btn"),
  segBtns: document.querySelectorAll(".seg-btn"),
  rerankSwitch: document.getElementById("rerank-switch"),
  askForm: document.getElementById("ask-form"),
  questionInput: document.getElementById("question-input"),
  askBtn: document.getElementById("ask-btn"),
  loadingArea: document.getElementById("loading-area"),
  resultsArea: document.getElementById("results-area"),
  metricsBar: document.getElementById("metrics-bar"),
  uncitedBanner: document.getElementById("uncited-banner"),
  answerBody: document.getElementById("answer-body"),
  citationsList: document.getElementById("citations-list"),
  ragasBtn: document.getElementById("ragas-btn"),
  groundTruthInput: document.getElementById("ground-truth-input"),
  ragasLoading: document.getElementById("ragas-loading"),
  ragasError: document.getElementById("ragas-error"),
  ragasResults: document.getElementById("ragas-results"),
  pdfModal: document.getElementById("pdf-modal"),
  modalBackdrop: document.getElementById("modal-backdrop"),
  closeModalBtn: document.getElementById("close-modal-btn"),
  modalTitle: document.getElementById("modal-title"),
  modalMeta: document.getElementById("modal-meta"),
  modalExcerptBanner: document.getElementById("modal-excerpt-banner"),
  prevPageBtn: document.getElementById("prev-page-btn"),
  nextPageBtn: document.getElementById("next-page-btn"),
  pageIndicator: document.getElementById("page-indicator"),
  rawPdfLink: document.getElementById("raw-pdf-link"),
  pdfPageImg: document.getElementById("pdf-page-img"),
  pageLoading: document.getElementById("page-loading"),
};

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getRetrievalMode() {
  if (state.searchType === "vector") return state.useRerank ? "vector_rerank" : "vector";
  return state.useRerank ? "bm25_rerank" : "bm25";
}

function syncControlsFromMode(mode) {
  if (!mode) return;
  const rerank = mode.endsWith("_rerank");
  const base = mode.startsWith("vector") ? "vector" : "bm25";

  state.searchType = base;
  state.useRerank = rerank;
  el.rerankSwitch.checked = rerank;
  el.segBtns.forEach((b) => b.classList.toggle("active", b.dataset.search === base));
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    syncControlsFromMode(data.default_retrieval_mode);

    if (data.auth_required && !data.authenticated) {
      el.loginScreen.classList.remove("hidden");
      return false;
    }
    el.loginScreen.classList.add("hidden");
    return true;
  } catch {
    return false;
  }
}

async function fetchPapers(autoSelectNew = false) {
  const res = await fetch("/api/papers");
  if (res.status === 401) {
    el.loginScreen.classList.remove("hidden");
    return;
  }
  const data = await res.json();
  const prevIds = new Set(state.papers.map((p) => p.doc_id));
  state.papers = data.papers || [];

  if (autoSelectNew) {
    state.papers.forEach((p) => {
      if (!prevIds.has(p.doc_id)) state.selectedDocIds.add(p.doc_id);
    });
  } else if (state.selectedDocIds.size === 0 && state.papers.length > 0) {
    state.papers.forEach((p) => state.selectedDocIds.add(p.doc_id));
  }

  const currentSet = new Set(state.papers.map((p) => p.doc_id));
  for (const id of [...state.selectedDocIds]) {
    if (!currentSet.has(id)) state.selectedDocIds.delete(id);
  }
  renderPapers();
}

function updateSelectionCounts() {
  const total = state.papers.length;
  const sel = state.selectedDocIds.size;
  el.libraryCount.textContent = total;
  el.selectedCount.textContent = sel;
  el.libraryBadge.textContent = `${sel} selected`;

  el.emptyScreen.classList.toggle("hidden", total > 0);
  el.workspace.classList.toggle("hidden", total === 0);

  if (total > 0) {
    el.toggleAllBtn.classList.remove("hidden");
    el.toggleAllBtn.textContent = sel === total ? "Clear all" : "Select all";
  } else {
    el.toggleAllBtn.classList.add("hidden");
  }
}

function renderPapers() {
  updateSelectionCounts();
  if (!state.papers.length) {
    el.paperList.innerHTML = '<p class="drawer-sub">No papers uploaded yet.</p>';
    return;
  }

  el.paperList.innerHTML = state.papers
    .map((p) => {
      const checked = state.selectedDocIds.has(p.doc_id);
      return `
      <div class="paper-item ${checked ? "selected" : ""}">
        <input type="checkbox" class="paper-check" data-id="${escapeHtml(p.doc_id)}" ${checked ? "checked" : ""} aria-label="Select ${escapeHtml(p.paper_title)}" />
        <div class="paper-info">
          <div class="paper-title" data-open="${escapeHtml(p.doc_id)}" data-title="${escapeHtml(p.paper_title)}">${escapeHtml(p.paper_title)}</div>
          <div class="paper-meta">
            <span>${p.num_pages}p · ${p.num_chunks} chunks</span>
            <button type="button" class="remove-btn" data-delete="${escapeHtml(p.doc_id)}" aria-label="Remove ${escapeHtml(p.paper_title)}">Remove</button>
          </div>
        </div>
      </div>`;
    })
    .join("");

  el.paperList.querySelectorAll(".paper-check").forEach((cb) => {
    cb.addEventListener("change", () => {
      const id = cb.dataset.id;
      if (cb.checked) state.selectedDocIds.add(id);
      else state.selectedDocIds.delete(id);
      cb.closest(".paper-item").classList.toggle("selected", cb.checked);
      updateSelectionCounts();
    });
  });

  el.paperList.querySelectorAll("[data-open]").forEach((node) => {
    node.addEventListener("click", () => {
      openPdfModal(node.dataset.open, node.dataset.title, 1, "");
    });
  });

  el.paperList.querySelectorAll("[data-delete]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.delete;
      await fetch(`/api/papers/${encodeURIComponent(id)}`, { method: "DELETE" });
      state.selectedDocIds.delete(id);
      await fetchPapers(false);
    });
  });
}

async function uploadFiles(files, statusEl) {
  if (!files || !files.length) return;
  const formData = new FormData();
  for (const f of files) formData.append("files", f);

  const isEmptyScreen = statusEl === el.emptyUploadStatus;
  const idleBox = el.emptyDropZone?.querySelector(".drop-idle-state");
  if (isEmptyScreen && idleBox && el.emptyIndexingState) {
    idleBox.classList.add("hidden");
    el.emptyIndexingState.classList.remove("hidden");
    statusEl.classList.add("hidden");
  } else {
    statusEl.classList.remove("hidden");
    statusEl.textContent = `Reading your paper...`;
  }

  try {
    const res = await fetch("/api/papers/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    statusEl.textContent = `Added ${data.uploaded.length} PDF(s).`;
    statusEl.classList.remove("hidden");
    await fetchPapers(true);
    setTimeout(() => statusEl.classList.add("hidden"), 2500);
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    statusEl.classList.remove("hidden");
  } finally {
    if (isEmptyScreen && idleBox && el.emptyIndexingState) {
      idleBox.classList.remove("hidden");
      el.emptyIndexingState.classList.add("hidden");
    }
  }
}

function formatAnswerHtml(answerText, citations) {
  const byNum = new Map(citations.map((c) => [c.citation_number, c]));
  const lines = answerText.split("\n");
  const out = [];
  let inList = false;

  const formatInline = (raw) => {
    let s = escapeHtml(raw);
    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\[(\d+)\]/g, (m, numStr) => {
      const num = Number(numStr);
      const c = byNum.get(num);
      if (!c) return m;
      const tip = escapeHtml(`${c.paper_title} · p.${c.page_number}`);
      return `<button type="button" class="cite-btn" data-cite="${num}" title="${tip}">[${num}]</button>`;
    });
    return s;
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      if (inList) { out.push("</ul>"); inList = false; }
      continue;
    }
    if (trimmed.startsWith("### ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h4>${formatInline(trimmed.slice(4))}</h4>`);
    } else if (trimmed.startsWith("## ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h3>${formatInline(trimmed.slice(3))}</h3>`);
    } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${formatInline(trimmed.slice(2))}</li>`);
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p>${formatInline(trimmed)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function renderResults(data) {
  el.loadingArea.classList.add("hidden");
  el.resultsArea.classList.remove("hidden");
  state.citations = data.citations || [];
  state.lastTurn = {
    question: data.question,
    answer: data.answer,
    contexts: state.citations.map((c) => c.excerpt),
  };

  // Reset RAGAS panel for the new answer (never prefill true answer)
  el.groundTruthInput.value = "";
  el.ragasError.classList.add("hidden");
  el.ragasResults.classList.add("hidden");
  el.ragasResults.innerHTML = "";

  el.metricsBar.innerHTML = `
    <span class="metric-pill">${escapeHtml(data.retrieval_mode)}</span>
    <span class="metric-pill">${data.retrieval_latency_ms} ms retrieval</span>
    <span class="metric-pill">${data.generation_latency_ms} ms LLM</span>
  `;

  const uncited = data.uncited_sentences || [];
  if (uncited.length > 0) {
    el.uncitedBanner.textContent = `${uncited.length} sentence(s) without a citation were flagged.`;
    el.uncitedBanner.classList.remove("hidden");
  } else {
    el.uncitedBanner.classList.add("hidden");
  }

  el.answerBody.innerHTML = formatAnswerHtml(data.answer, state.citations);
  el.answerBody.querySelectorAll(".cite-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const c = state.citations.find((x) => x.citation_number === Number(btn.dataset.cite));
      if (c) openPdfModal(c.doc_id, c.paper_title, c.page_number, c.excerpt);
    });
  });

  el.citationsList.innerHTML = state.citations
    .map(
      (c, i) => `
      <div class="citation-card ${c.cited_in_answer ? "cited" : ""}" data-cite="${c.citation_number}" style="animation-delay:${i * 45}ms">
        <div class="citation-top">
          <span class="citation-num">[${c.citation_number}]</span>
          <div class="citation-paper">${escapeHtml(c.paper_title)}</div>
          <span class="citation-page">p. ${c.page_number}</span>
        </div>
        <div class="citation-excerpt">${escapeHtml(c.excerpt)}</div>
      </div>`
    )
    .join("");

  el.citationsList.querySelectorAll(".citation-card").forEach((card) => {
    card.addEventListener("click", () => {
      const c = state.citations.find((x) => x.citation_number === Number(card.dataset.cite));
      if (c) openPdfModal(c.doc_id, c.paper_title, c.page_number, c.excerpt);
    });
  });
}

function renderRagasMetrics(payload) {
  const order = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
  ];
  const metrics = payload.metrics || {};
  const r = 20;
  const circ = 2 * Math.PI * r;

  el.ragasResults.innerHTML = order
    .map((key) => {
      const m = metrics[key];
      if (!m) return "";
      const hasScore = typeof m.score === "number";
      const pct = hasScore ? Math.max(0, Math.min(1, m.score)) : 0;
      const offset = hasScore ? circ * (1 - pct) : circ;
      const ringLabel = hasScore ? `${Math.round(pct * 100)}%` : "—";

      let extra = "";
      if (m.message) {
        extra = `<div class="ragas-msg">${escapeHtml(m.message)}</div>`;
      } else if (m.error) {
        extra = `<div class="ragas-err-inline">${escapeHtml(m.error)}</div>`;
      }

      return `
      <div class="ragas-card">
        <div class="ring-wrap">
          <svg class="ring" viewBox="0 0 48 48" aria-hidden="true">
            <circle class="ring-bg" cx="24" cy="24" r="${r}" />
            <circle class="ring-fill" cx="24" cy="24" r="${r}" stroke-dasharray="${circ}" stroke-dashoffset="${circ}" data-target="${offset}" />
          </svg>
          <span class="ring-text">${ringLabel}</span>
        </div>
        <div class="ragas-info">
          <h4>${escapeHtml(m.label)}</h4>
          <p>${escapeHtml(m.description)}</p>
          ${extra}
        </div>
      </div>`;
    })
    .join("");

  el.ragasResults.classList.remove("hidden");
  requestAnimationFrame(() => {
    el.ragasResults.querySelectorAll(".ring-fill").forEach((c) => {
      c.style.strokeDashoffset = c.dataset.target;
    });
  });
}

async function openPdfModal(docId, title, page, highlight) {
  state.modal = { docId, title, page: page || 1, totalPages: 1, highlight: highlight || "" };
  el.modalTitle.textContent = title;
  if (highlight) {
    el.modalExcerptBanner.textContent = `Highlighted chunk: "${highlight}"`;
    el.modalExcerptBanner.classList.remove("hidden");
  } else {
    el.modalExcerptBanner.classList.add("hidden");
  }
  el.pdfModal.classList.remove("hidden");
  await loadModalPage();
}

async function loadModalPage() {
  const { docId, page, highlight } = state.modal;
  el.pageLoading.classList.remove("hidden");
  el.rawPdfLink.href = `/api/papers/${encodeURIComponent(docId)}/pdf#page=${page}`;

  const params = new URLSearchParams();
  if (highlight) params.set("highlight", highlight);
  const res = await fetch(`/api/papers/${encodeURIComponent(docId)}/page/${page}?${params.toString()}`);
  if (!res.ok) {
    el.pageLoading.textContent = "Failed to render page.";
    return;
  }

  const totalPages = Number(res.headers.get("X-Total-Pages") || page);
  const hits = Number(res.headers.get("X-Highlight-Hits") || 0);
  state.modal.totalPages = totalPages;

  el.pageIndicator.textContent = `${page} / ${totalPages}`;
  el.modalMeta.textContent = highlight
    ? `Page ${page} of ${totalPages} · ${hits > 0 ? "Chunk highlighted" : "Cited page"}`
    : `Page ${page} of ${totalPages}`;
  el.prevPageBtn.disabled = page <= 1;
  el.nextPageBtn.disabled = page >= totalPages;

  const blob = await res.blob();
  const objUrl = URL.createObjectURL(blob);
  el.pdfPageImg.onload = () => {
    URL.revokeObjectURL(objUrl);
    el.pageLoading.classList.add("hidden");
  };
  el.pdfPageImg.src = objUrl;
}

function closeModal() {
  el.pdfModal.classList.add("hidden");
  el.pdfPageImg.src = "";
}

function wireDropZone(zone, input, browseBtn, statusEl) {
  browseBtn.addEventListener("click", () => input.click());
  zone.addEventListener("click", (e) => { if (e.target !== browseBtn) input.click(); });
  input.addEventListener("change", (e) => uploadFiles(e.target.files, statusEl));
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    uploadFiles(e.dataTransfer.files, statusEl);
  });
}

wireDropZone(el.dropZone, el.fileInput, el.browseBtn, el.uploadStatus);
wireDropZone(el.emptyDropZone, el.emptyFileInput, el.emptyBrowseBtn, el.emptyUploadStatus);

el.openLibraryBtn.addEventListener("click", () => el.libraryDrawer.classList.remove("hidden"));
el.closeLibraryBtn.addEventListener("click", () => el.libraryDrawer.classList.add("hidden"));
el.drawerBackdrop.addEventListener("click", () => el.libraryDrawer.classList.add("hidden"));

el.toggleAllBtn.addEventListener("click", () => {
  const allSelected = state.selectedDocIds.size === state.papers.length;
  if (allSelected) state.selectedDocIds.clear();
  else state.papers.forEach((p) => state.selectedDocIds.add(p.doc_id));
  renderPapers();
});

el.segBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    el.segBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.searchType = btn.dataset.search;
  });
});

el.rerankSwitch.addEventListener("change", () => {
  state.useRerank = el.rerankSwitch.checked;
});

el.askForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = el.questionInput.value.trim();
  if (!question) return;
  if (state.selectedDocIds.size === 0) {
    el.libraryDrawer.classList.remove("hidden");
    return;
  }

  el.askBtn.disabled = true;
  el.resultsArea.classList.add("hidden");
  el.loadingArea.classList.remove("hidden");

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        doc_ids: [...state.selectedDocIds],
        retrieval_mode: getRetrievalMode(),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Request failed");
    renderResults(data);
  } catch (err) {
    el.loadingArea.classList.add("hidden");
    alert(`Error: ${err.message}`);
  } finally {
    el.askBtn.disabled = false;
  }
});

el.ragasBtn.addEventListener("click", async () => {
  if (!state.lastTurn) return;
  el.ragasBtn.disabled = true;
  el.ragasError.classList.add("hidden");
  el.ragasResults.classList.add("hidden");
  el.ragasLoading.classList.remove("hidden");

  try {
    const res = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: state.lastTurn.question,
        answer: state.lastTurn.answer,
        contexts: state.lastTurn.contexts,
        ground_truth: el.groundTruthInput.value.trim() || null,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "RAGAS evaluation failed");
    renderRagasMetrics(data);
  } catch (err) {
    el.ragasError.textContent = err.message;
    el.ragasError.classList.remove("hidden");
  } finally {
    el.ragasLoading.classList.add("hidden");
    el.ragasBtn.disabled = false;
  }
});

el.prevPageBtn.addEventListener("click", () => {
  if (state.modal.page > 1) { state.modal.page -= 1; state.modal.highlight = ""; loadModalPage(); }
});
el.nextPageBtn.addEventListener("click", () => {
  if (state.modal.page < state.modal.totalPages) { state.modal.page += 1; state.modal.highlight = ""; loadModalPage(); }
});
el.closeModalBtn.addEventListener("click", closeModal);
el.modalBackdrop.addEventListener("click", closeModal);

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    el.libraryDrawer.classList.add("hidden");
    closeModal();
  }
});

el.loginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  el.loginError.classList.add("hidden");
  el.loginBtn.disabled = true;
  try {
    const res = await fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password: el.loginPassword.value }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Login failed.");
    el.loginPassword.value = "";
    el.loginScreen.classList.add("hidden");
    await fetchPapers(false);
  } catch (err) {
    el.loginError.textContent = err.message;
    el.loginError.classList.remove("hidden");
  } finally {
    el.loginBtn.disabled = false;
  }
});

(async () => {
  const ok = await fetchHealth();
  if (ok) await fetchPapers(false);
})();
