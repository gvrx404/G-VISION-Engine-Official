let selectedCell = null;
const $ = id => document.getElementById(id);
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function render(data) {
  const {done, partial, total} = data.roadmap;
  const percent = (100 * done / total).toFixed(1);
  $("percent").textContent = percent + "%";
  $("meter").style.setProperty("--progress", percent + "%");
  $("completed").textContent = done + " / " + total;
  $("partial").textContent = partial;
  $("branch").textContent = data.branch;
  $("tree").textContent = data.dirty ? "Modified" : "Clean";
  const areas = new Map([["Foundation and systems", data.phases.flatMap(p => p.items)]]);
  for (const group of data.groups || []) {
    if (!areas.has(group.area)) areas.set(group.area, []);
    areas.get(group.area).push(...group.items.map(item => ({...item, group: group.name})));
  }
  for (const [name, key] of [["Lighting", "cowtLighting"], ["Atmosphere", "cowtAtmosphere"], ["World systems", "cowtWorld"]]) {
    areas.set(name + " · COWT", data[key] || []);
  }
  const map = $("status-map");
  map.replaceChildren();
  for (const [name, items] of [...areas].sort((a, b) => b[1].length - a[1].length)) {
    const group = el("div", "map-group");
    group.append(el("strong", "", name), el("small", "", items.filter(i => i.status === "done").length + "/" + items.length));
    const cells = el("div", "map-cells");
    const detail = el("div", "map-detail");
    detail.hidden = true;
    items.forEach((item, index) => {
      const key = name + ":" + index;
      const cell = el("button", "map-cell " + item.status);
      cell.type = "button";
      cell.title = item.name + " · " + item.status;
      cell.setAttribute("aria-label", cell.title);
      function show() {
        detail.replaceChildren(el("strong", "", item.name), el("p", "", item.status + (item.group ? " · " + item.group : "")));
        for (const path of item.paths || []) detail.append(el("code", "", path));
        detail.hidden = false;
        cell.setAttribute("aria-expanded", "true");
      }
      cell.setAttribute("aria-expanded", "false");
      if (selectedCell === key) show();
      cell.addEventListener("click", () => {
        const closing = selectedCell === key;
        document.querySelectorAll(".map-cell[aria-expanded=true]").forEach(n => n.setAttribute("aria-expanded", "false"));
        document.querySelectorAll(".map-detail").forEach(n => n.hidden = true);
        selectedCell = closing ? null : key;
        if (!closing) show();
      });
      cells.append(cell);
    });
    group.append(cells, detail);
    map.append(group);
  }
}
async function refresh() {
  try {
    const response = await fetch(window.GVISION_STATIC ? "./progress-data.json" : "/api/progress", {cache:"no-store"});
    if (!response.ok) throw new Error("Dashboard unavailable");
    const data = await response.json();
    render(data);
    $("connection").textContent = window.GVISION_STATIC
      ? "Published · " + data.head
      : "Live · " + new Date().toLocaleTimeString();
  } catch {
    $("connection").textContent = "Offline · retrying";
  }
}
if (window.GVISION_STATIC) {
  const embedded = document.getElementById("published-snapshot");
  if (embedded) {
    try {
      const data = JSON.parse(embedded.textContent);
      render(data);
      $("connection").textContent = "Published " + data.head;
    } catch {}
  }
}
refresh();
setInterval(refresh, 10000);
