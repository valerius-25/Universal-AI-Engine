"""Self-contained 'Create Company' button & modal injected next to Swagger's Authorize button."""

from __future__ import annotations

TENANT_WIDGET_SNIPPET = """
<style>
  .btn-create-company {
    background: #1a2c22 !important;
    color: #3fb950 !important;
    border: 2px solid #2ea043 !important;
    border-radius: 4px;
    padding: 5px 14px;
    margin-right: 10px;
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.15s ease;
  }
  .btn-create-company:hover {
    background: #238636 !important;
    color: #ffffff !important;
  }
  #tenant-modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.72);
    z-index: 10001;
    display: none;
    align-items: center;
    justify-content: center;
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
  }
  #tenant-modal-backdrop.open { display: flex; }
  #tenant-modal {
    width: min(460px, calc(100vw - 32px));
    background: #12161f;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 12px;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.85);
    overflow: hidden;
  }
  .tm-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 18px;
    background: #161b22;
    border-bottom: 1px solid #262c3a;
    font-size: 15px;
    font-weight: 700;
  }
  .tm-body { padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; }
  .tm-field label { display: block; font-size: 12px; color: #9aa7b8; margin-bottom: 4px; }
  .tm-field input {
    width: 100%;
    box-sizing: border-box;
    background: #0b0d12;
    color: #f0f6fc;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 13px;
  }
  .tm-actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    padding: 12px 18px;
    background: #161b22;
    border-top: 1px solid #262c3a;
  }
  .tm-btn {
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid #384152;
    background: #21262d;
    color: #e6edf3;
  }
  .tm-btn-primary {
    background: #238636;
    border-color: #2ea043;
    color: #fff;
  }
  .tm-btn-primary:hover { background: #2ea043; }
  .tm-result {
    display: none;
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 12px;
    line-height: 1.5;
    word-break: break-all;
  }
  .tm-result.ok {
    display: block;
    background: #0f2419;
    border: 1px solid #2ea043;
    color: #aff5b4;
  }
  .tm-result.err {
    display: block;
    background: #2d1418;
    border: 1px solid #f85149;
    color: #ffa198;
  }
  .tm-key-box {
    margin-top: 6px;
    padding: 6px 8px;
    background: #0b0d12;
    border: 1px solid #30363d;
    border-radius: 6px;
    font-family: ui-monospace, monospace;
    color: #f0f6fc;
    user-select: all;
  }
</style>

<div id="tenant-modal-backdrop" role="dialog" aria-modal="true" aria-label="Create Company">
  <div id="tenant-modal">
    <div class="tm-header">
      <span>🏢 Create New Company (Tenant)</span>
      <button class="tm-btn" id="tm-close" type="button" style="padding:3px 9px">✕</button>
    </div>
    <form id="tm-form">
      <div class="tm-body">
        <div style="font-size:12px;color:#9aa7b8">
          No existing API key needed. Creates an isolated company CRM/RAG and auto-authorizes Swagger with its new key.
        </div>
        <div class="tm-field">
          <label for="tm-name">Company Name *</label>
          <input id="tm-name" type="text" required placeholder="Electro Armenia LLC" />
        </div>
        <div class="tm-field">
          <label for="tm-slug">Slug (lowercase, a-z, 0-9, -) *</label>
          <input id="tm-slug" type="text" required placeholder="electro-armenia" />
        </div>
        <div class="tm-field">
          <label for="tm-email">Admin Email *</label>
          <input id="tm-email" type="email" required placeholder="admin@electro-armenia.am" />
        </div>
        <div class="tm-field">
          <label for="tm-industry">Industry (optional)</label>
          <input id="tm-industry" type="text" placeholder="Electrical &amp; Hardware" />
        </div>
        <div class="tm-field">
          <label for="tm-key">Custom X-API-Key (optional, leave empty to auto-generate)</label>
          <input id="tm-key" type="text" placeholder="auto-generated if empty" />
        </div>
        <div id="tm-result" class="tm-result"></div>
      </div>
      <div class="tm-actions">
        <button class="tm-btn" id="tm-cancel" type="button">Close</button>
        <button class="tm-btn tm-btn-primary" id="tm-submit" type="submit">Create &amp; Authorize</button>
      </div>
    </form>
  </div>
</div>

<script>
(function () {
  const backdrop = document.getElementById("tenant-modal-backdrop");
  const form = document.getElementById("tm-form");
  const nameInput = document.getElementById("tm-name");
  const slugInput = document.getElementById("tm-slug");
  const emailInput = document.getElementById("tm-email");
  const industryInput = document.getElementById("tm-industry");
  const keyInput = document.getElementById("tm-key");
  const resultBox = document.getElementById("tm-result");
  const submitBtn = document.getElementById("tm-submit");

  let slugTouched = false;
  slugInput.addEventListener("input", () => { slugTouched = true; });
  nameInput.addEventListener("input", () => {
    if (slugTouched) return;
    slugInput.value = nameInput.value
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48);
  });

  function openModal() {
    resultBox.className = "tm-result";
    resultBox.textContent = "";
    backdrop.classList.add("open");
    nameInput.focus();
  }
  function closeModal() {
    backdrop.classList.remove("open");
  }

  document.getElementById("tm-close").onclick = closeModal;
  document.getElementById("tm-cancel").onclick = closeModal;
  backdrop.addEventListener("click", (e) => { if (e.target === backdrop) closeModal(); });

  function mountButtonNextToAuthorize() {
    const wrapper = document.querySelector(".swagger-ui .auth-wrapper");
    if (!wrapper || wrapper.querySelector(".btn-create-company")) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-create-company";
    btn.textContent = "🏢 Create Company";
    btn.title = "Register a new isolated company (no existing API key required)";
    btn.onclick = openModal;
    wrapper.insertBefore(btn, wrapper.firstChild);
  }

  const observer = new MutationObserver(mountButtonNextToAuthorize);
  observer.observe(document.body, { childList: true, subtree: true });
  setTimeout(mountButtonNextToAuthorize, 400);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    submitBtn.disabled = true;
    resultBox.className = "tm-result";
    resultBox.textContent = "";
    try {
      const payload = {
        name: nameInput.value.trim(),
        slug: slugInput.value.trim(),
        admin_email: emailInput.value.trim(),
        settings_json: industryInput.value.trim() ? { industry: industryInput.value.trim() } : {},
      };
      if (keyInput.value.trim()) payload.admin_api_key = keyInput.value.trim();

      const resp = await fetch("/tenants", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        const msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        resultBox.className = "tm-result err";
        resultBox.textContent = "Error: " + msg;
        return;
      }

      const newKey = data.users && data.users[0] ? data.users[0].api_key : "";
      if (newKey && window.ui && typeof window.ui.preauthorizeApiKey === "function") {
        window.ui.preauthorizeApiKey("APIKeyHeader", newKey);
      }
      const dagKeyInput = document.getElementById("dag-apikey");
      if (newKey && dagKeyInput) dagKeyInput.value = newKey;

      resultBox.className = "tm-result ok";
      resultBox.innerHTML =
        "<strong>Company created &amp; Swagger authorized!</strong><br/>" +
        "Save your X-API-Key (shown once):<div class='tm-key-box'>" +
        newKey.replace(/</g, "&lt;") +
        "</div>";
    } catch (err) {
      resultBox.className = "tm-result err";
      resultBox.textContent = "Network error: " + String(err);
    } finally {
      submitBtn.disabled = false;
    }
  });
})();
</script>
"""
