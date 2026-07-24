// HF Model Guard - popup (stubbed)

const autoScan = document.getElementById("autoScan");

chrome.storage?.local.get(["autoScan", "history"], (data) => {
  if (typeof data.autoScan === "boolean") autoScan.checked = data.autoScan;
  const history = Array.isArray(data.history) ? data.history : [];
  const list = document.getElementById("history");
  if (history.length) {
    list.innerHTML = "";
    for (const item of history) {
      const li = document.createElement("li");
      li.textContent = `${item.repo} — ${item.status}`;
      list.appendChild(li);
    }
  }
});

autoScan.addEventListener("change", () => {
  chrome.storage?.local.set({ autoScan: autoScan.checked });
});
