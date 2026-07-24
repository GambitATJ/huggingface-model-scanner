// HF Model Guard - content script
// Detects Hugging Face model pages and injects a status banner.

(function () {
  const BANNER_ID = "hf-model-guard-banner";
  const API_BASE  = "http://localhost:8000";

  // Paths that are NOT orgs/models
  const RESERVED = new Set([
    "models", "datasets", "spaces", "docs", "blog", "pricing",
    "login", "join", "settings", "new", "organizations", "search",
    "notifications", "posts", "papers", "collections", "tasks",
    "huggingface", "chat",
  ]);

  // -----------------------------------------------------------------------
  // URL parsing
  // -----------------------------------------------------------------------
  function parseRepo() {
    const parts = window.location.pathname.split("/").filter(Boolean);
    if (parts.length < 2) return null;
    const [org, model] = parts;
    if (RESERVED.has(org)) return null;
    return `${org}/${model}`;
  }

  // -----------------------------------------------------------------------
  // Banner DOM management
  // -----------------------------------------------------------------------
  function ensureBanner() {
    let banner = document.getElementById(BANNER_ID);
    if (banner) return banner;
    banner = document.createElement("div");
    banner.id = BANNER_ID;
    banner.className = "hf-mg-banner hf-mg-scanning";
    document.body.prepend(banner);
    document.body.style.paddingTop = "44px";
    return banner;
  }

  // Map API verdict → CSS class and display label
  const VERDICT_MAP = {
    SAFE:      { state: "safe",      label: "✓ No known risks detected" },
    SUSPICIOUS:{ state: "caution",   label: "⚠ Caution" },
    DANGEROUS: { state: "dangerous", label: "⚠ Danger: this model may be unsafe to download" },
  };

  function renderState(banner, verdict, repo, findings) {
    // Remove all state classes
    banner.classList.remove(
      "hf-mg-safe", "hf-mg-caution", "hf-mg-dangerous", "hf-mg-scanning"
    );

    const mapped = VERDICT_MAP[verdict];
    if (!mapped) {
      // Unknown verdict — keep scanning placeholder
      banner.classList.add("hf-mg-scanning");
      banner.innerHTML = `
        <span class="hf-mg-label">⟳ Scanning...</span>
        <span class="hf-mg-repo">${escHtml(repo)}</span>
        <span class="hf-mg-msg">Scanner unavailable</span>
      `;
      return;
    }

    banner.classList.add(`hf-mg-${mapped.state}`);

    // Build warning count for SUSPICIOUS
    const warnCount = (findings || []).length;
    const countLabel = (verdict === "SUSPICIOUS" && warnCount > 0)
      ? ` — ${warnCount} warning${warnCount === 1 ? "" : "s"} found`
      : "";

    // Build collapsible findings list for SUSPICIOUS / DANGEROUS
    const showFindings = findings && findings.length > 0
      && (verdict === "SUSPICIOUS" || verdict === "DANGEROUS");

    const detailsHtml = showFindings
      ? `<span class="hf-mg-toggle" role="button" tabindex="0" aria-expanded="false"
             onclick="this.nextElementSibling.classList.toggle('hf-mg-open');
                      this.setAttribute('aria-expanded',
                        this.nextElementSibling.classList.contains('hf-mg-open'))">
           ▸ Details
         </span>
         <ul class="hf-mg-findings">
           ${findings.map(f =>
             `<li class="hf-mg-finding hf-mg-sev-${f.severity.toLowerCase()}">
                [${escHtml(f.severity)}] ${escHtml(f.reason)}
              </li>`
           ).join("")}
         </ul>`
      : "";

    banner.innerHTML = `
      <span class="hf-mg-label">${mapped.label}${escHtml(countLabel)}</span>
      <span class="hf-mg-repo">${escHtml(repo)}</span>
      ${detailsHtml}
    `;
  }

  function escHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // -----------------------------------------------------------------------
  // API call
  // -----------------------------------------------------------------------
  async function scan(repo, banner) {
    renderState(banner, null, repo, null); // show "Scanning..."
    try {
      const res = await fetch(
        `${API_BASE}/scan?repo=${encodeURIComponent(repo)}`
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      // API returns { repo, verdict: "SAFE"|"SUSPICIOUS"|"DANGEROUS", findings: [...] }
      const verdict   = (data.verdict || "").toUpperCase();
      const findings  = data.findings || [];
      renderState(banner, verdict, repo, findings);

    } catch (_err) {
      // Backend not running or network error — show neutral placeholder
      renderState(banner, null, repo, null);
    }
  }

  // -----------------------------------------------------------------------
  // Entry point
  // -----------------------------------------------------------------------
  function run() {
    const repo = parseRepo();
    const existing = document.getElementById(BANNER_ID);
    if (!repo) {
      if (existing) {
        existing.remove();
        document.body.style.paddingTop = "";
      }
      return;
    }
    const banner = ensureBanner();
    scan(repo, banner);
  }

  // Initial run
  run();

  // Detect SPA navigations (HuggingFace is a SPA)
  let lastUrl = location.href;
  new MutationObserver(() => {
    if (location.href !== lastUrl) {
      lastUrl = location.href;
      run();
    }
  }).observe(document, { subtree: true, childList: true });
})();
