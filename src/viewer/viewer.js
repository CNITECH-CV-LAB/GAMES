const root = document.querySelector("#main");
let main = root;
const picker = document.querySelector("#scene");
const dialog = document.querySelector("#detail");
const detail = document.querySelector("#detail-body");
const sections = {
  observations: "Observations & instances",
  evidence: "Object evidence",
  layout: "Scene layout",
  assets: "Object assets",
  alignment: "Orientation alignment",
  assembly: "Initial scene",
  contacts: "Contact correction",
  appearance: "Material & lighting",
  completion: "Object completion",
  background: "Background refinement",
  refinement_objects: "Parent–child refinement",
};
let sceneIds = [],
  data,
  base,
  navigation = 0,
  loadedScene;

function el(tag, parent, text, cls) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}
function button(parent, text, action, cls) {
  const node = el("button", parent, text, cls);
  node.type = "button";
  node.onclick = action;
  return node;
}
function link(parent, text, path, cls) {
  const node = el("a", parent, text, cls);
  node.href = path;
  return node;
}
function image(parent, path, alt, lazy = true) {
  const node = el("img", parent);
  if (lazy) node.loading = "lazy";
  node.decoding = "async";
  node.alt = alt;
  node.src = base + path;
  return node;
}
function comparisonWipe(parent, left, right, leftLabel, rightLabel, lazy = true) {
  const wipe = el("div", parent, undefined, "wipe");
  image(wipe, right, rightLabel, lazy);
  image(wipe, left, leftLabel, lazy).className = "wipe-left";
  el("i", wipe).setAttribute("aria-hidden", "true");
  const slider = el("input", wipe);
  slider.type = "range";
  slider.value = 50;
  slider.setAttribute("aria-label", "Compare " + leftLabel + " and " + rightLabel);
  slider.oninput = () => wipe.style.setProperty("--cut", slider.value + "%");
  return wipe;
}
function status(parent, value) {
  el("span", parent, value, "status").dataset.value = value;
}
function title(key) {
  return key === "scene_parsing"
    ? "Scene parsing"
    : key.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
}
function href(scene, ...parts) {
  return "#/" + [scene, ...parts].map(encodeURIComponent).join("/");
}
async function json(url) {
  const res = await fetch(url);
  if (!res.ok) throw Error("Unable to read " + url);
  return res.json();
}
const stages = {
  scene_parsing: ["observations", "evidence", "layout"],
  scene_initialization: ["assets", "alignment", "assembly"],
  scene_refinement: ["background", "refinement_objects", "completion", "contacts", "appearance"],
};
function workspaceNavigation(stageKey, active) {
  const stagesNav = el("nav", main, undefined, "stage-bar");
  stagesNav.setAttribute("aria-label", "Reconstruction stages");
  for (const [stage, steps] of Object.entries(stages)) {
    const selected = stage === stageKey;
    const tab = link(stagesNav, title(stage), href(data.scene, "steps", selected ? active : steps[0]));
    if (selected) tab.setAttribute("aria-current", "true");
  }
  const stepsNav = el("nav", main, undefined, "step-bar");
  stepsNav.setAttribute("aria-label", title(stageKey) + " steps");
  for (const step of stages[stageKey]) {
    const tab = link(stepsNav, sections[step], href(data.scene, "steps", step));
    if (step === active) tab.setAttribute("aria-current", "page");
  }
}

function sceneOverview() {
  el("h1", main, "Scene overview", "heading");
  if (!sceneIds.length) {
    el("p", main, "No processed scenes found.", "empty");
    return;
  }
  const grid = el("div", main, undefined, "scene-grid");
  for (const id of sceneIds) {
    const card = link(grid, "", href(id), "scene-card");
    const cover = el("div", card, undefined, "scene-cover");
    const caption = el("div", card, undefined, "scene-caption");
    el("h2", caption, id);
    const stats = el("p", caption, undefined, "stats");
    const sceneBase = "/scenes/" + encodeURIComponent(id);
    json(sceneBase + "/summary").then(summary => {
      if (!card.isConnected) return;
      if (summary.cover) {
        const img = el("img", cover);
        img.alt = "";
        img.loading = "lazy";
        img.onerror = () => cover.replaceChildren("Preview unavailable");
        img.src = sceneBase + "/thumb" + summary.cover;
      } else cover.textContent = "Preview pending";
      for (const [key, label] of [["views", "training views"], ["instances", "instances"], ["relations", "graph relations"]]) {
        if (summary[key] != null) el("span", stats, summary[key] + " " + label);
      }
    }).catch(() => { cover.textContent = "Preview unavailable"; });
  }
}
function duration(seconds) {
  if (seconds == null) return "Elapsed time not recorded";
  return seconds >= 60 ? Math.floor(seconds / 60) + "m " + Math.floor(seconds % 60) + "s"
    : seconds.toFixed(1) + "s";
}
const runtimeGroups = {
  observations: ["Depth projection", "Instance segmentation & fusion"],
  evidence: ["Complementary views", "Object review & reference generation"],
  layout: ["Room structure", "Geometric relations", "Relation review & final graph"],
  assets: ["Modeling routes", "Object assets"],
  alignment: ["Orientation alignment"],
  assembly: ["Scene assembly"],
  background: ["Background refinement"],
  refinement_objects: ["Object refinement"],
  completion: ["Object completion"],
  contacts: ["Contact correction"],
  appearance: ["Material and lighting"],
};
const localSteps = new Set([
  "Depth projection", "Instance segmentation & fusion", "Complementary views", "Room structure",
  "Geometric relations", "Orientation alignment", "Scene assembly", "Contact correction",
]);

function refinementMeasurement(key, saved) {
  if (saved) return saved;
  const live = data[key === "refinement_objects" ? "refined_objects" : key];
  if (!live) return;
  if (key === "refinement_objects") {
    if (live.elapsed_seconds != null || live.scheduled_ids?.length) {
      return {seconds: live.elapsed_seconds, timing_partial: live.timing_partial, status: "running"};
    }
  } else if (key === "completion") {
    return {...live.usage, seconds: live.seconds, incomplete: live.usage_incomplete, status: live.status};
  } else if (key === "appearance" || key === "contacts") {
    return {...live, incomplete: live.usage_incomplete, timing_basis: key === "appearance" ? "run_window" : undefined};
  }
}

function runtimePanel(stage, active, record) {
  const rows = [];
  const saved = record?.runtime;
  for (const key of stages[stage]) {
    for (const name of runtimeGroups[key]) {
      const measured = saved?.steps?.[name];
      const row = stage === "scene_refinement" ? refinementMeasurement(key, measured) : measured;
      const local = localSteps.has(name) || row?.status === "reused";
      const counts = {};
      for (const field of ["input_tokens", "output_tokens"]) {
        const value = row?.[field];
        counts[field] = !row ? null : local ? 0 :
          Number.isFinite(value) && !(row.incomplete && !row.input_tokens && !row.output_tokens) ? value : null;
      }
      rows.push({name, key, ...row, ...counts, recorded: Boolean(row)});
    }
  }
  function total(items, field) {
    const values = items.map(r => r[field]).filter(Number.isFinite);
    return values.length ? values.reduce((sum, n) => sum + n, 0) : null;
  }
  function describe(items, seconds) {
    const partial = items.some(r => !r.recorded || r.incomplete || r.timing_partial ||
      (r.seconds == null && r.status !== "reused") || r.input_tokens == null || r.output_tokens == null ||
      ["running", "partial"].includes(r.status));
    const format = n => n == null ? "unrecorded" : n.toLocaleString("en-US");
    if (!items.some(r => r.recorded) && seconds == null) return "Not recorded";
    return [duration(seconds), format(total(items, "input_tokens")) + " input",
      format(total(items, "output_tokens")) + " output tokens", partial && "Partial",
      items.some(r => r.timing_basis === "run_window") && "Approx. elapsed"].filter(Boolean).join(" · ");
  }
  const panel = el("details", main, undefined, "runtime");
  const summary = el("summary", panel);
  el("strong", summary, title(stage) + " total");
  const seconds = stage === "scene_refinement" ? total(rows, "seconds") : saved?.seconds;
  el("span", summary, describe(rows, seconds));
  const selected = rows.filter(r => r.key === active);
  el("p", main, "This step · " + describe(selected, total(selected, "seconds")), "sub");
  const table = el("table", panel);
  const head = el("tr", el("thead", table));
  for (const name of ["Step", "Elapsed", "Input tokens", "Output tokens"]) el("th", head, name).scope = "col";
  const body = el("tbody", table);
  for (const row of rows) {
    const tr = el("tr", body);
    const label = el("th", tr, row.name);
    label.scope = "row";
    if (row.incomplete || row.timing_partial) el("small", label, "Partial");
    if (row.timing_basis === "run_window") el("small", label, "Approximate run window");
    el("td", tr, row.status === "reused" ? "Reused" : row.seconds == null ? "—" : duration(row.seconds));
    for (const key of ["input_tokens", "output_tokens"]) {
      el("td", tr, row[key] == null ? "—" : row[key].toLocaleString("en-US"));
    }
  }
}
function mediaTile(parent, label, path, thumb, missing) {
  const fig = el("figure", parent);
  if (path) image(fig, (thumb ? "/thumb" : "") + path, label, thumb);
  else el("span", fig, missing || "Unavailable", "emptytile");
  el("figcaption", fig, label);
}
function frameMedia(parent, f, thumb) {
  const group = el("div", parent, undefined, "media frame");
  for (const [name, path] of [
    ["RGB", f.rgb],
    ["Depth", "/depth/" + f.id],
    ["Masks", f.has_masks ? "/masks/" + f.id : null],
  ])
    mediaTile(group, name, path, thumb);
}
function objectMedia(parent, obj, thumb) {
  const group = el("div", parent, undefined, "media object");
  mediaTile(group, "Observations", obj.grid, thumb);
  mediaTile(
    group,
    "Reference",
    obj.reference,
    thumb,
    obj.status === "deferred" ? "Deferred" : "No reference",
  );
}
function openDetail(label) {
  detail.replaceChildren();
  el("h2", detail, label);
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
document.querySelector("#close").onclick = () => dialog.close();
dialog.addEventListener("close", () => { if (!dialog.open) detail.replaceChildren(); });
dialog.addEventListener("click", (e) => {
  if (e.target === dialog) dialog.close();
});
function frameDetail(f) {
  openDetail(f.name + " · Frame " + f.id);
  const modes = el("div", detail, undefined, "actions");
  const full = image(detail, f.rgb, f.name, false);
  full.className = "full-frame";
  for (const [label, path] of [
    ["RGB", f.rgb],
    ["Depth", "/depth/" + f.id],
    ["Masks", f.has_masks ? "/masks/" + f.id : null],
  ]) {
    if (!path) continue;
    const b = button(modes, label, () => {
      full.src = base + path;
      full.alt = label + " · " + f.name;
      for (const item of modes.children)
        item.setAttribute("aria-pressed", item === b);
    });
    b.setAttribute("aria-pressed", label === "RGB");
  }
  el("small", detail, "Camera depth · 0–10 m");
  const related = data.objects.filter((o) =>
    o.views.some((v) => v.frame_id === f.id),
  );
  if (related.length) {
    el("h3", detail, "Objects using this view");
    const links = el("div", detail, undefined, "actions");
    related.forEach((o) =>
      button(links, o.label + " #" + o.id, () => objectDetail(o)),
    );
  }
}
function objectDetail(o) {
  openDetail(o.label + " #" + o.id);
  status(detail, o.status);
  renderEvidence(detail, o);
}
function renderEvidence(host, o) {
  const panel = el("div", host, undefined, "evidence-detail");
  const images = el("div", panel);
  objectMedia(images, o, false);
  if (o.reason) el("p", images, o.reason, "review");
  if (!o.views.length) return;
  const observation = el("div", panel);
  const links = el("div", observation, undefined, "actions");
  const preview = el("div", observation);
  function show(v) {
    const frame = data.frames.find((f) => f.id === v.frame_id);
    preview.replaceChildren();
    if (!frame) return;
    const fig = el("figure", preview, undefined, "inspection");
    image(fig, frame.rgb, frame.name, false);
    const box = el("i", fig);
    const [x, y, x2, y2] = v.bbox;
    box.style.cssText = `left:${(100 * x) / frame.size[0]}%;top:${(100 * y) / frame.size[1]}%;width:${(100 * (x2 - x)) / frame.size[0]}%;height:${(100 * (y2 - y)) / frame.size[1]}%`;
    el("small", preview, frame.name + " · View score " + v.score.toFixed(3));
    Array.from(links.children).forEach((b) =>
      b.classList.toggle("active", b.dataset.id === String(v.frame_id)),
    );
  }
  for (const v of o.views)
    button(links, "Frame " + v.frame_id, () => show(v)).dataset.id = v.frame_id;
  show(o.views[0]);
}
function gallery(kind) {
  const frames = kind === "observations";
  const items = frames ? data.frames : data.objects;
  const row = el("div", main, undefined, "row");
  const count = el("h2", row);
  const filters = el("div", row, undefined, "gallery-filters");
  let disposition;
  if (!frames) {
    disposition = el("select", filters);
    disposition.setAttribute("aria-label", "Review status");
    el("option", disposition, "All statuses").value = "";
    const counts = new Map();
    for (const o of items)
      counts.set(o.status, (counts.get(o.status) || 0) + 1);
    const order = [
      "ready",
      "deferred",
      "structure",
      "pending",
      "failed",
      ...counts.keys(),
    ];
    for (const value of new Set(order)) {
      if (counts.has(value))
        el(
          "option",
          disposition,
          value[0].toUpperCase() +
            value.slice(1) +
            " (" +
            counts.get(value) +
            ")",
        ).value = value;
    }
    disposition.onchange = resetPage;
  }
  const search = el("input", filters, undefined, "search");
  search.type = "search";
  search.placeholder = frames
    ? "Find a filename or frame ID"
    : "Find a label, ID or status";
  search.setAttribute("aria-label", search.placeholder);
  const pageSize = 8;
  let page = 0;
  const pagers = [];
  function addPager() {
    const nav = el("nav", main, undefined, "object-pages");
    nav.setAttribute("aria-label", "Object evidence pages");
    const previous = button(nav, "Previous", () => changePage(-1));
    const current = el("span", nav);
    current.setAttribute("aria-live", "polite");
    const next = button(nav, "Next", () => changePage(1));
    pagers.push({ nav, previous, current, next });
  }
  function changePage(step) {
    page += step;
    draw();
    row.scrollIntoView({ block: "nearest" });
  }
  function resetPage() {
    page = 0;
    draw();
  }
  if (!frames) addPager();
  const grid = el("section", main, undefined, "gallery");
  if (!frames) addPager();
  function draw() {
    const query = search.value.trim().toLowerCase();
    const selectedStatus = disposition?.value;
    const visible = items.filter(
      (item) =>
        (!selectedStatus || item.status === selectedStatus) &&
        (frames
          ? item.name + " " + item.id
          : item.label + " #" + item.id + " " + item.status
        )
          .toLowerCase()
          .includes(query),
    );
    count.textContent =
      (query || selectedStatus ? visible.length + " of " : "") +
      items.length +
      (frames ? " frames" : " objects");
    grid.replaceChildren();
    const pages = Math.ceil(visible.length / pageSize);
    for (const { nav, previous, current, next } of pagers) {
      nav.hidden = pages < 2;
      previous.disabled = page === 0;
      next.disabled = page + 1 >= pages;
      current.textContent = pages ? `Page ${page + 1} of ${pages}` : "";
    }
    const pageItems = frames ? visible : visible.slice(page * pageSize, (page + 1) * pageSize);
    for (const item of pageItems) {
      const card = button(
        grid,
        "",
        () => (frames ? frameDetail(item) : objectDetail(item)),
        "card",
      );
      if (frames) frameMedia(card, item, true);
      else objectMedia(card, item, true);
      const cap = el("div", card, undefined, "caption");
      el("strong", cap, frames ? item.name : item.label + " #" + item.id);
      if (frames) el("small", cap, "Frame " + item.id);
      else status(cap, item.status);
    }
    if (!visible.length) el("p", grid, "No matches.", "empty");
  }
  search.oninput = resetPage;
  draw();
}

function corners(box) {
  const axes = box.normalizedAxes,
    lengths = box.axesLengths;
  return Array.from({ length: 8 }, (_, i) =>
    box.centroid.map((c, k) => {
      for (let j = 0; j < 3; j++)
        c += (i & (1 << j) ? 0.5 : -0.5) * lengths[j] * axes[j * 3 + k];
      return c;
    }),
  );
}
function layout() {
  const graph = data.graph || data.geometry;
  const nodes = new Map((graph?.nodes || []).map((n) => [n.id, n]));
  const boxColors = new Map([["ready", "#357f6d"], ["structure", "#687f9d"]]);
  const objects = new Map(
    data.objects.filter((o) => boxColors.has(o.status)).map((o) => [String(o.id), o]),
  );
  const room = data.room;
  const walls = Object.values(room?.walls || {});
  const openings = room?.openings || [];
  const structures = new Map();
  for (const w of walls) structures.set(w.id, w);
  for (const o of openings) structures.set(o.id, o);
  const layout = el("div", main, undefined, "layout");
  const board = el("article", layout, undefined, "board");
  const tools = el("div", board, undefined, "tools");
  el("strong", tools, "Room & instance boxes");
  let yaw = -0.68,
    pitch = 0.56,
    zoom = 1,
    offsetX = 0,
    offsetY = 0,
    selected = null;
  const iso = button(tools, "Orbit", () => {
    yaw = -0.68;
    pitch = 0.56;
    zoom = 1;
    offsetX = offsetY = 0;
    draw();
  });
  const plan = button(tools, "Top", () => {
    yaw = 0;
    pitch = Math.PI / 2;
    zoom = 1;
    offsetX = offsetY = 0;
    draw();
  });
  function zoomAt(factor, x = 430, y = 250) {
    const next = Math.max(0.35, Math.min(8, zoom * factor));
    if (next === zoom) return;
    // Scale around the pointer in SVG viewBox coordinates, including previous offsets.
    const ratio = next / zoom;
    offsetX += (x - 430 - offsetX) * (1 - ratio);
    offsetY += (y - 250 - offsetY) * (1 - ratio);
    zoom = next;
    draw();
  }
  for (const [label, factor] of [
    ["−", 1 / 1.25],
    ["+", 1.25],
  ]) {
    button(tools, label, () => zoomAt(factor)).setAttribute(
      "aria-label", factor > 1 ? "Zoom in" : "Zoom out",
    );
  }
  const zoomLevel = el("output", tools);
  zoomLevel.setAttribute("aria-label", "Scene zoom");
  let showCloud = Boolean(data.point_cloud);
  let cloud = null, cloudButton;
  if (showCloud) {
    cloudButton = button(tools, "Point cloud", () => {
      showCloud = !showCloud;
      draw();
    });
    cloudButton.title = "Show or hide the observed instance points";
  }
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.classList.add("stageview");
  svg.setAttribute("viewBox", "0 0 860 500");
  svg.setAttribute("aria-label", "Room layout with ready and structural instance boxes");
  board.append(svg);
  const cloudLayer = document.createElementNS(ns, "foreignObject");
  cloudLayer.setAttribute("width", "860");
  cloudLayer.setAttribute("height", "500");
  cloudLayer.setAttribute("pointer-events", "none");
  const canvas = document.createElement("canvas");
  canvas.width = 1290;
  canvas.height = 750;
  canvas.style.width = "860px";
  canvas.style.height = "500px";
  cloudLayer.append(canvas);
  const context = canvas.getContext("2d");
  let raster, depthBuffer;
  function drawCloud(screenCamera) {
    if (!raster) {
      raster = context.createImageData(canvas.width, canvas.height);
      depthBuffer = new Float32Array(canvas.width * canvas.height);
    }
    const pixels = new Uint32Array(raster.data.buffer);
    pixels.fill(0);
    depthBuffer.fill(-Infinity);
    const { positions, colors } = cloud;
    const [right, down, near, scale, tx, ty] = screenCamera;
    const { width, height } = canvas;
    const resolution = width / 860;
    for (let i = 0; i < positions.length; i += 4) {
      const x = positions[i] - center[0];
      const y = positions[i + 1] - center[1];
      const z = positions[i + 2] - center[2];
      const u = Math.floor(resolution * (tx + scale * (right[0] * x + right[1] * y)));
      const v = Math.floor(resolution * (ty + scale * (down[0] * x + down[1] * y + down[2] * z)));
      if (u < 0 || v < 0 || u >= width - 1 || v >= height - 1) continue;
      const depth = near[0] * x + near[1] * y + near[2] * z;
      const offset = v * width + u;
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const at = offset + dy * width + dx;
          if (depth > depthBuffer[at]) {
            depthBuffer[at] = depth;
            pixels[at] = colors[i + 3];
          }
        }
      }
    }
    context.putImageData(raster, 0, 0);
    svg.append(cloudLayer);
  }
  const legend = el("div", board, undefined, "legend");
  el("span", legend, "Drag to orbit · Scroll to zoom at pointer");
  for (const [status, color] of boxColors) {
    const key = el("span", legend);
    el("i", key, undefined, "dot").style.background = color;
    key.append(status === "ready" ? "Ready objects" : "Structural instances");
  }
  const tree = el("aside", layout, undefined, "tree");
  el("h3", tree, data.graph ? "Scene graph" : graph ? "Geometric proposal" : "Instance inventory");
  const info = el("div", main, undefined, "info");
  const boxes = Array.from(objects, ([id, o]) => ({
    id,
    o,
    points: o.obb ? corners(o.obb) : null,
  })).filter((b) => b.points);
  const wallFaces = walls.map((w) => {
    const [x, y] = w.start,
      [u, v] = w.end,
      z = w.bottom_z,
      e = w.end_z;
    return {
      id: w.id,
      points: [
        [x, y, z],
        [u, v, e],
        [u, v, e + w.height],
        [x, y, z + w.height],
      ],
    };
  });
  const openFaces = openings.flatMap((o) => {
    const w = room.walls[o.host];
    if (!w) return [];
    const dx = w.end[0] - w.start[0],
      dy = w.end[1] - w.start[1],
      l = Math.hypot(dx, dy);
    if (!l) return [];
    const [x, y, z] = o.projected_center || o.center;
    return [
      {
        id: o.id,
        points: [
          [-1, -1],
          [1, -1],
          [1, 1],
          [-1, 1],
        ].map(([s, t]) => [
          x + (((s * dx) / l) * o.width) / 2,
          y + (((s * dy) / l) * o.width) / 2,
          z + (t * o.height) / 2,
        ]),
      },
    ];
  });
  const all = [...boxes, ...wallFaces, ...openFaces].flatMap((x) => x.points);
  const center = [0, 1, 2].map((k) =>
    all.length
      ? (Math.min(...all.map((p) => p[k])) +
          Math.max(...all.map((p) => p[k]))) /
        2
      : 0,
  );
  const controls = new Map();
  function select(id) {
    selected = id;
    for (const [k, b] of controls) b.classList.toggle("active", k === id);
    draw();
    showInfo();
  }
  function showInfo() {
    info.replaceChildren();
    if (!selected) {
      el("strong", info, boxes.length + " instance boxes");
      el(
        "p",
        info,
        `${walls.length} walls · ${openings.length} openings · ${graph?.edges.length || 0} relations`,
      );
      return;
    }
    const o = objects.get(selected),
      n = nodes.get(selected),
      s = structures.get(selected);
    el("h3", info, o ? o.label + " #" + o.id : selected);
    if (o) {
      status(info, o.status);
      const parent = n?.parent_id,
        owner = objects.get(parent),
        prior = data.geometry?.nodes.find((v) => v.id === selected);
      if (parent)
        el(
          "p",
          info,
          (n.relation === "attached" ? "Attached to " : "Supported by ") +
            (owner ? owner.label + " #" + parent : parent),
        );
      else
        el(
          "p",
          info,
          n ? "Parent unresolved" : "Outside the reviewed object graph",
        );
      if (prior && prior.parent_id !== parent)
        el(
          "p",
          info,
          "Geometric proposal · " + (prior.parent_id || "Unresolved"),
        );
      if (data.decisions?.[selected])
        el("p", info, data.decisions[selected].reason);
      renderEvidence(info, o);
    } else if (s?.host)
      el(
        "p",
        info,
        s.kind +
          " · " +
          s.host +
          " · " +
          s.width.toFixed(2) +
          " × " +
          s.height.toFixed(2) +
          " m",
      );
    else if (n) el("p", info, n.children.length + " direct children");
  }
  function branch(host, id) {
    const n = nodes.get(id),
      o = objects.get(id),
      li = el("li", host);
    const b = button(li, o ? o.label + " #" + id : id, () => select(id));
    controls.set(id, b);
    if (n?.relation) el("small", li, n.relation);
    const hosted = openings.filter((v) => v.host === id);
    if (n?.children.length || hosted.length) {
      const ul = el("ul", li);
      (n?.children || []).forEach((c) => branch(ul, c));
      hosted.forEach((v) => branch(ul, v.id));
    }
  }
  const roots = el("ul", tree);
  (graph?.roots || walls.map((w) => w.id)).forEach((id) => branch(roots, id));
  for (const u of graph?.unresolved || [])
    if (!controls.has(u.id)) branch(roots, u.id);
  for (const [status, label] of [["ready", "Ready objects"], ["structure", "Structural instances"]]) {
    const others = Array.from(objects).filter(([id, o]) => o.status === status && !controls.has(id));
    if (!others.length) continue;
    const det = el("details", tree);
    el("summary", det, label + " · " + others.length);
    const list = el("ul", det);
    others.forEach(([id]) => branch(list, id));
  }
  function draw() {
    svg.replaceChildren();
    zoomLevel.value = Math.round(zoom * 100) + "%";
    iso.setAttribute("aria-pressed", pitch < 1.55);
    plan.setAttribute("aria-pressed", pitch >= 1.55);
    if (cloudButton) cloudButton.setAttribute("aria-pressed", showCloud);
    if (!all.length) return;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    // In top view +X points right and +Y points up. Larger depth is nearer the observer.
    const right = [cy, -sy, 0];
    const down = [-sy * sp, -cy * sp, -cp];
    const near = [-sy * cp, -cy * cp, sp];
    function camera(p) {
      const x = p[0] - center[0], y = p[1] - center[1], z = p[2] - center[2];
      return [
        right[0] * x + right[1] * y,
        down[0] * x + down[1] * y + down[2] * z,
        near[0] * x + near[1] * y + near[2] * z,
      ];
    }
    const projected = all.map(camera);
    const range = (k) => [
      Math.min(...projected.map((p) => p[k])),
      Math.max(...projected.map((p) => p[k])),
    ];
    const [xmin, xmax] = range(0),
      [ymin, ymax] = range(1);
    const scale =
      zoom *
      Math.min(
        770 / Math.max(0.1, xmax - xmin),
        425 / Math.max(0.1, ymax - ymin),
      );
    const tx = 430 + offsetX - ((xmin + xmax) / 2) * scale;
    const ty = 250 + offsetY - ((ymin + ymax) / 2) * scale;
    function screen(p) {
      const [x, y] = camera(p);
      return [tx + x * scale, ty + y * scale];
    }
    function shape(tag, attr, id) {
      const n = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attr)) n.setAttribute(k, v);
      if (id) {
        n.dataset.id = id;
        const tip = document.createElementNS(ns, "title");
        const o = objects.get(id);
        tip.textContent = o ? o.label + " #" + id : id;
        n.append(tip);
      }
      svg.append(n);
      return n;
    }
    function face(points, fill, alpha, stroke, width, id) {
      shape(
        "polygon",
        {
          points: points.map((p) => screen(p).join(",")).join(" "),
          fill,
          "fill-opacity": alpha,
          stroke,
          "stroke-width": width,
          "stroke-linejoin": "round",
        },
        id,
      );
    }
    const floor = room?.floor,
      polys =
        floor?.type === "MultiPolygon"
          ? floor.coordinates
          : floor?.type === "Polygon"
            ? [floor.coordinates]
            : [];
    for (const rings of polys) {
      const path = rings
        .map(
          (r) =>
            "M" +
            r
              .map(([x, y]) => screen([x, y, room.floor_z]).join(","))
              .join(" L") +
            " Z",
        )
        .join(" ");
      shape(
        "path",
        {
          d: path,
          fill: selected === "Floor0" ? "#a7c6ad" : "#d1ded2",
          "fill-rule": "evenodd",
          stroke: "#a0b5a3",
        },
        "Floor0",
      );
      if (selected === "Ceiling0")
        face(
          rings[0].map(([x, y]) => [x, y, room.ceiling_z]),
          "#cde0e7",
          0.4,
          "#4c7c90",
          2,
          "Ceiling0",
        );
    }
    for (const w of wallFaces)
      face(
        w.points,
        "#fbfffc",
        0.22,
        w.id === selected ? "#11694e" : "#a8bcb0",
        w.id === selected ? 3 : 1,
        w.id,
      );
    for (const op of openFaces)
      face(
        op.points,
        "#82acc3",
        0.18,
        op.id === selected ? "#165f86" : "#6b91a3",
        op.id === selected ? 3 : 1.5,
        op.id,
      );
    const cloudVisible = showCloud && cloud;
    if (cloudVisible) drawCloud([right, down, near, scale, tx, ty]);
    const parent = nodes.get(selected)?.parent_id;
    const polygons = [
      [0, 1, 3, 2],
      [4, 5, 7, 6],
      [0, 1, 5, 4],
      [2, 3, 7, 6],
      [0, 2, 6, 4],
      [1, 3, 7, 5],
    ];
    const ordered = boxes
      .slice()
      .sort(
        (a, b) => camera(a.o.obb.centroid)[2] - camera(b.o.obb.centroid)[2],
      );
    if (selected) {
      const i = ordered.findIndex((b) => b.id === selected);
      if (i >= 0) ordered.push(...ordered.splice(i, 1));
    }
    for (const { id, points, o } of ordered) {
      const chosen = id === selected,
        related = id === parent;
      const color = chosen
        ? "#075943"
        : related
          ? "#d46932"
          : boxColors.get(o.status);
      const faces = polygons
        .map((indices) => indices.map((i) => points[i]))
        .sort(
          (a, b) =>
            a.reduce((n, p) => n + camera(p)[2], 0) -
            b.reduce((n, p) => n + camera(p)[2], 0),
        );
      for (const pts of faces.slice(-3))
        face(
          pts,
          color,
          chosen ? 0.27 : cloudVisible ? 0.018 : selected ? 0.05 : 0.115,
          color,
          chosen ? 2.6 : related ? 2 : 1,
          id,
        );
    }
    const o = objects.get(selected);
    if (o?.obb) {
      const [x, y] = screen(o.obb.centroid);
      let p = objects.get(parent);
      if (p?.obb) {
        const [u, v] = screen(p.obb.centroid);
        shape("line", {
          x1: x,
          y1: y,
          x2: u,
          y2: v,
          stroke: "#d46932",
          "stroke-width": 3,
          "stroke-dasharray": "5 4",
          "pointer-events": "none",
        });
      }
      const label = shape("text", {
        x: x + 8,
        y: y - 9,
        fill: "#0a4336",
        stroke: "white",
        "stroke-width": 3,
        "paint-order": "stroke",
        "font-weight": 700,
        "pointer-events": "none",
      });
      label.textContent = o.label + " #" + selected;
    }
  }
  svg.addEventListener("wheel", (event) => {
    if (!event.deltaY) return;
    event.preventDefault();
    const pointer = new DOMPoint(event.clientX, event.clientY)
      .matrixTransform(svg.getScreenCTM().inverse());
    const unit = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16
      : event.deltaMode === WheelEvent.DOM_DELTA_PAGE ? svg.clientHeight : 1;
    const delta = Math.max(-300, Math.min(300, event.deltaY * unit));
    zoomAt(Math.exp(-delta * 0.002), pointer.x, pointer.y);
  }, { passive: false });
  let drag;
  svg.onpointerdown = (e) => {
    drag = { x: e.clientX, y: e.clientY, yaw, pitch, id: e.target.dataset.id };
    svg.setPointerCapture(e.pointerId);
  };
  svg.onpointermove = (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    if (drag.moved) {
      yaw = drag.yaw + dx * 0.009;
      pitch = Math.max(0.12, Math.min(Math.PI / 2, drag.pitch + dy * 0.008));
      draw();
    }
  };
  svg.onpointerup = () => {
    if (drag && !drag.moved) select(drag.id || null);
    drag = null;
  };
  svg.onpointercancel = () => {
    drag = null;
  };
  draw();
  showInfo();
  if (data.point_cloud) {
    fetch(base + data.point_cloud)
      .then((response) => {
        if (!response.ok) throw Error("Unable to load point cloud");
        return response.arrayBuffer();
      })
      .then((buffer) => {
        if (!board.isConnected) return;
        if (!buffer.byteLength || buffer.byteLength % 16) throw Error("Invalid point cloud");
        cloud = { positions: new Float32Array(buffer), colors: new Uint32Array(buffer) };
        draw();
      })
      .catch(() => {
        if (!board.isConnected) return;
        showCloud = false;
        cloudButton.disabled = true;
        cloudButton.textContent = "Point cloud unavailable";
        draw();
      });
  }
}
function evidenceFor(id) {
  return data.objects?.find(obj => String(obj.id) === String(id));
}
function assetName(row) {
  return title(row.category || evidenceFor(row.id)?.label || "object") + " #" + row.id;
}
function routeName(route) {
  return route === "trellis" ? "TRELLIS.2" : route ? title(route) : "Route pending";
}
function assetFor(id) {
  return data.initialization?.assets.find(row => String(row.id) === String(id));
}
function modelPanel(parent, url, cover, room = false, startOpen = false) {
  const host = el("div", parent, undefined, "model-panel");
  function poster() {
    host.replaceChildren();
    if (cover) image(host, cover, room ? "Assembled scene" : "Generated asset", false);
    if (!url) return;
    async function load() {
      host.replaceChildren();
      const loading = el("p", host, "Loading 3D model…", "loading");
      loading.setAttribute("role", "status");
      try {
        const { inspectModel } = await import("/inspect_model.js");
        if (!host.isConnected) return;
        await inspectModel(host, base + url, room, id => {
          const row = assetFor(id);
          if (row) assetDetail(row);
        });
        loading.remove();
      } catch (error) {
        if (!host.isConnected) return;
        loading.textContent = "Could not load model · " + error.message;
        button(host, "Back to preview", poster);
      }
    }
    if (startOpen) { startOpen = false; load(); }
    else button(host, room ? "Explore scene in 3D" : "Open 3D model", load, "action launch");
  }
  poster();
}
function assetDetail(row) {
  const obj = evidenceFor(row.id);
  openDetail(assetName(row));
  const columns = el("div", detail, undefined, "asset-detail");
  const reference = el("section", columns);
  el("h3", reference, "Modeling reference");
  if (obj?.reference) image(reference, obj.reference, "Modeling reference for " + assetName(row), false);
  else el("p", reference, "Reference unavailable.", "empty");

  const decision = row.decision || {};
  const heading = el("div", reference, undefined, "route-heading");
  el("h3", heading, "Modeling route");
  el("span", heading, routeName(row.route), "route-tag");
  if (decision.forced_by_policy) {
    el("p", reference, "Routing rule · " + decision.forced_by_policy);
    if (decision.reason) {
      const label = decision.route_vlm ? routeName(decision.route_vlm) : "Classifier";
      el("p", reference, label + " assessment · " + decision.reason, "review");
    }
  } else if (decision.reason) el("p", reference, decision.reason);
  else if (row.route) el("p", reference, "No rationale recorded.", "sub");

  const model = el("section", columns);
  el("h3", model, "3D model");
  if (row.model) modelPanel(model, row.model, row.preview, false, true);
  else el("p", model, row.error || "Model unavailable.", "empty");
}
function assetsView(rows) {
  const tools = el("div", main, undefined, "row");
  const count = el("strong", tools);
  const filters = el("div", tools, undefined, "gallery-filters");
  const search = el("input", filters, undefined, "search");
  search.type = "search";
  search.placeholder = "Find object by name or ID";
  search.setAttribute("aria-label", search.placeholder);
  const route = el("select", filters);
  route.setAttribute("aria-label", "Modeling route");
  el("option", route, "All routes").value = "";
  for (const value of new Set(rows.map(r => r.route).filter(Boolean))) {
    el("option", route, routeName(value)).value = value;
  }
  const grid = el("div", main, undefined, "asset-grid");
  const pager = el("div", main, undefined, "object-pages");
  let page = 0;
  function draw() {
    const query = search.value.trim().toLowerCase();
    const filtered = rows.filter(row => (!route.value || row.route === route.value) && assetName(row).toLowerCase().includes(query));
    grid.replaceChildren();
    pager.replaceChildren();
    count.textContent = filtered.length + " assets";
    for (const row of filtered.slice(page * 8, page * 8 + 8)) {
      const obj = evidenceFor(row.id);
      const orientation = data.initialization.orientations.find(o => String(o.id) === row.id);
      const card = button(grid, "", () => assetDetail(row), "card asset-card");
      const images = el("div", card, undefined, "media object");
      mediaTile(images, "Observations", obj?.grid, true);
      const generated = row.preview || orientation?.adopted;
      mediaTile(images, generated ? "Model render" : "Modeling reference", generated || obj?.reference, true);
      const caption = el("div", card, undefined, "caption");
      el("strong", caption, assetName(row));
      el("span", caption, row.status === "failed" ? "Modeling failed" : routeName(row.route), "route-tag");
    }
    if (!filtered.length) el("p", grid, "No matching assets.", "empty");
    pager.hidden = filtered.length <= 8;
    button(pager, "Previous", () => { page--; draw(); }).disabled = page === 0;
    el("span", pager, (page + 1) + " / " + Math.ceil(filtered.length / 8));
    button(pager, "Next", () => { page++; draw(); }).disabled = (page + 1) * 8 >= filtered.length;
  }
  search.oninput = route.onchange = () => { page = 0; draw(); };
  draw();
}
function alignmentView(rows) {
  const shell = el("div", main, undefined, "alignment-workbench");
  const side = el("div", shell, undefined, "object-picker panel");
  const filter = el("select", side);
  filter.setAttribute("aria-label", "Alignment outcome");
  for (const [label, value] of [["All orientations", ""], ["Applied", "applied"], ["Retained", "retained"]]) {
    el("option", filter, label).value = value;
  }
  const list = el("div", side, undefined, "object-list");
  const panel = el("article", shell, undefined, "alignment-detail panel");
  function select(row, selected) {
    for (const item of list.children) item.setAttribute("aria-pressed", item === selected);
    panel.replaceChildren();
    const head = el("div", panel, undefined, "panel-line");
    el("h2", head, assetName(row));
    el("span", head, row.accepted ? "Applied" : "Retained", "route-tag");
    const degrees = value => value == null ? "—" : Number(value).toFixed(1) + "°";
    const facts = el("div", panel, undefined, "metrics");
    for (const [label, value] of [["Proposed rotation", degrees(row.recommended_degrees)], ["Adopted rotation", degrees(row.yaw_degrees)]]) {
      const cell = el("div", facts);
      el("small", cell, label);
      el("strong", cell, value);
    }
    if (row.observation || row.initial || row.adopted) {
      const tools = el("div", panel, undefined, "actions compare-tools");
      const comparison = el("div", panel, undefined, "compare-pair");
      mediaTile(comparison, "Observed view", row.observation, false);
      if (row.initial && row.adopted) {
        mediaTile(comparison, "Initial orientation", row.initial, false);
        mediaTile(comparison, "Adopted orientation", row.adopted, false);
        const fig = el("figure", comparison);
        comparisonWipe(fig, row.initial, row.adopted, "Initial orientation", "Adopted orientation", false);
        el("figcaption", fig, "Initial  /  Adopted");
        function mode(overlay) {
          comparison.classList.toggle("triptych", !overlay);
          fig.hidden = !overlay;
          for (const tile of [comparison.children[1], comparison.children[2]]) tile.hidden = overlay;
          sideBySide.setAttribute("aria-pressed", !overlay);
          compare.setAttribute("aria-pressed", overlay);
        }
        const sideBySide = button(tools, "Side by side", () => mode(false));
        const compare = button(tools, "Swipe comparison", () => mode(true));
        mode(false);
      } else mediaTile(comparison, row.adopted ? "Adopted" : "Initial", row.adopted || row.initial, false);
    } else el("p", panel, "No paired render was recorded for this object.", "empty");
    if (row.reason) el("p", panel, title(row.reason), "review");
    if (row.preview_view) el("small", panel, "Preview · " + row.preview_view);
    const asset = assetFor(row.id);
    if (asset) button(el("div", panel, undefined, "actions"), "Inspect object", () => assetDetail(asset));
  }
  function draw() {
    list.replaceChildren();
    const visible = rows.filter(row => !filter.value || row.accepted === (filter.value === "applied"));
    let first, preferred;
    for (const row of visible) {
      const b = button(list, assetName(row), () => select(row, b));
      el("small", b, row.accepted ? "Applied" : "Retained");
      first ||= b;
      if (!preferred && row.initial && row.adopted) preferred = b;
    }
    if (first) (preferred || first).click();
    else { panel.replaceChildren(); el("p", panel, "No matching orientations.", "empty"); }
  }
  filter.onchange = draw;
  draw();
}
function assemblyView(stage) {
  const shell = el("div", main, undefined, "scene-workbench");
  const scene = el("article", shell, undefined, "panel");
  const head = el("div", scene, undefined, "panel-line");
  el("h2", head, "Assembled room");
  if (stage.blend) link(head, "Download .blend", base + stage.blend);
  modelPanel(scene, stage.model, stage.preview, true);
  const side = el("aside", shell, undefined, "panel inventory");
  const objects = stage.objects || [];
  el("h3", side, "Scene inventory");
  el("small", side, objects.length + " assembled objects");
  const list = el("div", side, undefined, "object-list");
  const byParent = new Map();
  const ids = new Set(objects.map(obj => String(obj.id)));
  for (const obj of objects) {
    const parent = obj.parent_id == null ? "" : String(obj.parent_id);
    if (!byParent.has(parent)) byParent.set(parent, []);
    byParent.get(parent).push(obj);
  }
  const shown = new Set();
  function branch(host, obj) {
    if (shown.has(obj.id)) return;
    shown.add(obj.id);
    const asset = assetFor(obj.id);
    if (asset) button(host, assetName(obj), () => assetDetail(asset));
    else el("p", host, assetName(obj));
    const children = byParent.get(String(obj.id));
    if (children?.length) {
      const nested = el("div", host, undefined, "inventory-children");
      children.forEach(child => branch(nested, child));
    }
  }
  for (const [parent, children] of byParent) {
    if (ids.has(parent)) continue;
    const group = el("details", list);
    group.open = true;
    el("summary", group, parent ? title(parent.replace(/(\D)(\d+)$/, "$1 $2")) : "Unresolved parent");
    children.forEach(obj => branch(group, obj));
  }
  for (const obj of objects) if (!shown.has(obj.id)) branch(list, obj);
  const checks = el("section", main, undefined, "panel contact-panel");
  el("h3", checks, "Contact checks");
  el("p", checks, stage.contacts_passed ? "Passed" : "Requires review", "review");
  const names = {collisions: "Collisions", support_errors: "Support errors", wall_attachment_errors: "Attachment errors", outside_floor_ids: "Outside floor"};
  const metrics = el("div", checks, undefined, "metrics");
  for (const [kind, n] of Object.entries(stage.residuals || {})) {
    const item = el("div", metrics);
    el("small", item, names[kind] || title(kind));
    el("strong", item, String(n));
  }
}
function initializationView(active) {
  const stage = data.initialization || {};
  if (active === "assets" && stage.assets?.length) assetsView(stage.assets);
  else if (active === "alignment" && stage.orientations?.length) alignmentView(stage.orientations);
  else if (active === "assembly" && (stage.model || stage.preview)) assemblyView(stage);
  else el("p", main, "Waiting for " + sections[active].toLowerCase() + ".", "empty");
}
function renderRefinedObjects(state) {
  const reports = new Map((state?.objects || []).map(o => [String(o.id), o]));
  const targets = new Set([...(state?.scheduled_ids || []), ...reports.keys(),
    ...(state?.active_objects || []), ...Object.keys(state?.failed_objects || {})].map(String));
  if (state?.error) el("p", main, state.error, "empty");
  if (!targets.size) {
    el("p", main, "No object refinement results yet.", "empty");
    return;
  }
  const graph = new Map((data.graph?.nodes || []).map(o => [String(o.id), o]));
  const active = new Set((state.active_objects || []).map(String));
  const nodes = new Map(), children = new Map();
  function include(id) {
    if (nodes.has(id)) return;
    const node = {...graph.get(id), ...reports.get(id), id};
    nodes.set(id, node);
    if (node.parent_id != null) include(String(node.parent_id));
  }
  targets.forEach(include);
  for (const node of nodes.values()) {
    const parent = node.parent_id == null ? null : String(node.parent_id);
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent).push(node);
  }
  const label = node => !/^\d+$/.test(node.id) ? title(node.id.replace(/(\D)(\d+)$/, "$1 $2")) :
    assetName({...node, category: node.category || node.name?.replace(/_\d+$/, "")});
  function outcome(node) {
    if (Object.hasOwn(state.failed_objects || {}, node.id)) return "Failed";
    const status = reports.get(node.id)?.status;
    if (status === "completed") return "Refined";
    if (status === "excluded_sparse_scan") return "Original retained";
    return title(status || (active.has(node.id) ? "running" : "pending"));
  }
  const summary = el("div", main, undefined, "refine-summary");
  const refined = [...reports.values()].filter(node => outcome(node) === "Refined").length;
  el("strong", summary, refined + "/" + targets.size + " objects refined");
  const retained = [...reports.values()].filter(node => outcome(node) === "Original retained").length;
  if (retained) el("span", summary, retained + " original retained");
  if (state.published) el("span", summary, "Room export verified");
  else if (state.active === "room_export") el("span", summary, "Exporting room");
  const layout = el("div", main, undefined, "refine-workbench");
  const nav = el("nav", layout, undefined, "panel refine-nav");
  nav.setAttribute("aria-label", "Object hierarchy");
  el("h2", nav, "Object hierarchy");
  const tree = el("ul", nav, undefined, "refine-tree");
  const detail = el("article", layout, undefined, "panel refine-detail");
  const buttons = new Map();
  function select(node) {
    for (const [id, item] of buttons) item.setAttribute("aria-pressed", String(id === node.id));
    detail.replaceChildren();
    const path = [];
    for (let n = node; n && !path.includes(n); n = nodes.get(String(n.parent_id))) path.unshift(n);
    const names = path.map(label);
    if (path[0].parent_id == null && targets.has(path[0].id)) names.unshift("Unresolved parent");
    el("p", detail, names.join(" › "), "refine-path");
    el("h2", detail, label(node));
    el("p", detail, [node.relation && title(node.relation), node.route && routeName(node.route),
      outcome(node)].filter(Boolean).join(" · "), "sub");
    if (node.rounds) renderRefinementReport(detail, node);
    else el("p", detail, node.reason || state.failed_objects?.[node.id] ||
      (active.has(node.id) ? "Refinement in progress." : "Awaiting refinement."), "sub");
  }
  function branch(host, node) {
    const item = el("li", host);
    const row = el("div", item, undefined, "refine-row");
    const descendants = children.get(node.id) || [];
    let toggle;
    if (descendants.length) {
      toggle = button(row, "▾", () => {
        list.hidden = !list.hidden;
        toggle.textContent = list.hidden ? "▸" : "▾";
        toggle.setAttribute("aria-expanded", String(!list.hidden));
      }, "refine-toggle");
      toggle.setAttribute("aria-label", "Toggle children of " + label(node));
      toggle.setAttribute("aria-expanded", "true");
    }
    if (targets.has(node.id)) {
      const b = button(row, label(node), () => select(node), "refine-pick");
      buttons.set(node.id, b);
      const status = outcome(node);
      const badge = el("small", b, status);
      if (status === "Failed") badge.className = "refine-failed";
    } else el("strong", row, label(node));
    const list = descendants.length ? el("ul", item) : null;
    descendants.forEach(child => branch(list, child));
  }
  const roots = children.get(null) || [];
  roots.filter(n => !targets.has(n.id)).forEach(n => branch(tree, n));
  const unresolved = roots.filter(n => targets.has(n.id));
  if (unresolved.length) {
    const group = el("li", tree);
    el("strong", group, "Unresolved parent", "refine-group");
    const list = el("ul", group);
    unresolved.forEach(n => branch(list, n));
  }
  const initial = [...buttons.keys()].find(id => reports.get(id)?.rounds && children.has(id))
    || [...buttons.keys()].find(id => reports.has(id)) || buttons.keys().next().value;
  if (initial != null) select(nodes.get(initial));
}

function renderRefinementReport(panel, object) {
  function notes(parent, title, value) {
    if (!value) return;
    const panel = el("details", parent);
    el("summary", panel, title);
    el("pre", panel, typeof value === "string" ? value : JSON.stringify(value, null, 2), "refine-notes");
  }
  const checks = [];
  if (object.independent_geometry_check === "passed") checks.push("Geometry verified");
  const review = object.independent_review;
  const decision = {accept: "Visual review accepted", reject: "Visual review flagged",
    uncertain: "Visual review inconclusive"}[review?.decision];
  if (decision) checks.push(decision);
  else if (object.route === "procedural") checks.push("No independent visual score");
  else if (review) checks.push("Visual review not completed");
  if (checks.length) el("p", panel, checks.join(" · "));
  if (object.adopted && object.reviewed && object.adopted !== object.reviewed) {
    el("p", panel, "Adopted " + object.adopted + " · Visual review covers " + object.reviewed, "sub");
  }
  if (review?.reason && ["reject", "uncertain"].includes(review.decision)) {
    el("p", panel, review.reason);
  }
  const adopted = object.rounds.find(round => round.label === object.adopted);
  if (adopted?.check?.projection?.passed === false) {
    el("p", panel, "Projection checks flagged in the adopted trial.", "sub");
  }
  for (const round of object.rounds) {
    const inspection = el("details", panel);
    inspection.open = round.label === "after" || round.label === object.adopted;
    el("summary", inspection, round.label + (round.label === object.adopted ? " · adopted" : ""));
    if (round.overview) image(inspection, round.overview, round.label + " comparison");
    if (round.cage) image(inspection, round.cage, "Indexed control lattice");
    for (const frame of round.frames || []) {
      const group = el("div", inspection, undefined, "refine-pair");
      image(group, frame.observation, "Observation " + frame.frame);
      image(group, frame.image, "Target and parent " + frame.frame);
      const a = link(inspection, "Inspect depth · frame " + frame.frame, base + frame.depth);
      a.target = "_blank";
    }
    notes(inspection, "Control lattice edit", round.notes);
    notes(inspection, "Assessment", round.assessment);
    notes(inspection, "Evidence and checks", round.check);
  }
  if (object.world_error_m !== undefined) el("p", panel, "Maximum world-space readback error · " + (object.world_error_m * 1000).toPrecision(3) + " mm", "sub");
  notes(panel, "Measurements and decision", object.measurements);
  notes(panel, "Measurement tools", object.tools?.length ? object.tools : null);
  notes(panel, "Recipe changes", object.recipe_diff);
  if (review) {
    if (review.decision === "accept") notes(panel, "Visual review notes", review.reason);
    if (review.quality_note) el("p", panel, review.quality_note, "sub");
    if (review.uncertainties?.length) notes(panel, "Review uncertainties", review.uncertainties.join("\n"));
  }
  notes(panel, "Outcome and residuals", object.summary);
}

function contactInspector(report, name, parent) {
  const views = new Map(report.views.map(view => [view.id, view]));
  const direct = new Set(report.batches.flatMap(batch => batch.roots));
  const moved = report.objects.filter(row => Math.hypot(...row.delta_m) > 0);
  if (!moved.length) return;
  const mm = n => (1000 * n).toFixed(1);
  const workbench = el("div", parent, undefined, "alignment-workbench contact-workbench");
  const list = el("div", workbench, undefined, "object-list");
  list.setAttribute("role", "group");
  list.setAttribute("aria-label", "Moved objects");
  const detail = el("div", workbench);
  const heading = el("h3", detail);
  const measurement = el("p", detail, undefined, "sub");
  const host = el("div", detail);
  const buttons = new Map();
  for (const row of moved) {
    const button = el("button", list, name(row.id));
    button.title = row.id;
    button.type = "button";
    button.onclick = () => show(row);
    buttons.set(row.id, button);
  }
  function show(row) {
    for (const [id, button] of buttons) button.setAttribute("aria-pressed", String(id === row.id));
    heading.textContent = name(row.id);
    const [before, after] = row.support_gap_m;
    measurement.textContent = [
      row.parent && "Parent · " + name(row.parent),
      direct.has(row.id) ? "Moved " + mm(Math.hypot(...row.delta_m)) + " mm" : "Moved with parent",
      Number.isFinite(before) && Number.isFinite(after) && "Signed support gap " + mm(before) + " → " + mm(after) + " mm",
    ].filter(Boolean).join("　·　");
    host.replaceChildren();
    const view = views.get(row.id);
    if (!view) {
      el("p", host, "No calibrated view available.", "sub");
      return;
    }
    const pair = el("div", host, undefined, "contact-pair");
    function panel(container, caption, position) {
      const figure = el("figure", container);
      el("figcaption", figure, caption);
      const tile = el("div", figure, undefined, "contact-tile");
      tile.style.backgroundImage = 'url("' + base + view.image + '")';
      tile.style.backgroundPosition = "center " + position + "%";
      tile.setAttribute("role", "img");
      tile.setAttribute("aria-label", caption + " for " + name(row.id));
    }
    panel(pair, "Before", 50);
    panel(pair, "After", 100);
    const photo = el("details", host, undefined, "contact-photo");
    el("summary", photo, "Observation · frame " + view.frame);
    panel(photo, "Captured image", 0);
  }
  const example = moved.filter(o => views.get(o.id)?.width >= 450 && o.support_gap_m?.[0] > 0)
    .sort((a, b) => b.support_gap_m[0] - a.support_gap_m[0])[0];
  show(example || moved.find(o => views.has(o.id)) || moved[0]);
}

function renderAppearance(report) {
  if (!report) {
    el("p", main, "No appearance run yet.", "empty");
    return;
  }
  const line = el("div", main, undefined, "controls");
  status(line, report.status);
  if (report.round != null) el("span", line, report.round ? "Round " + report.round + "/" + report.round_budget : "Initial pass", "sub");
  if (report.phase) el("span", line, report.phase.replaceAll("_", " "), "sub");
  if (report.planned_batches) el("span", line, report.cursor + " / " + report.planned_batches + " tasks completed", "sub");
  if (report.reason && report.status !== "running") el("p", main, report.reason);
  if (report.source_quality) el("p", main, "Input room · review status " + report.source_quality.replaceAll("_", " "), "sub");
  const rounds = report.rounds || [];
  const options = rounds.map(r => ({
    label: "Round " + r.round + (r.calibration ? " · Calibration" : " · Material & lighting"),
    after: "End of round " + r.round,
    ...r,
  }));
  if (report.views?.length && (report.published || !options.length)) {
    options.push({
      label: report.published ? "Delivered result" : "Latest shared views",
      after: report.published ? "Delivered render" : "Latest available render",
      views: report.views,
      after_db: report.after?.fit?.psnr_db,
    });
  }
  if (options.length) {
    const controls = el("div", main, undefined, "appearance-select");
    const label = el("label", controls, "Compare ");
    const picker = el("select", label);
    options.forEach((option, i) => { el("option", picker, option.label).value = i; });
    const panel = el("section", main);
    const show = () => {
      panel.replaceChildren();
      const r = options[picker.selectedIndex];
      el("h2", panel, "Observation vs. " + r.after.toLowerCase());
      const stats = [r.views.length + " shared camera views"];
      if (r.after_db != null) {
        stats.push("Training-view PSNR " + r.after_db.toFixed(2) + " dB");
      }
      el("p", panel, stats.join(" · "), "sub");
      if (r.outcomes && !r.calibration) {
        const o = r.outcomes;
        const count = o.accepted + o.provisional + o.rejected + o.kept;
        el("p", panel, count + " proposals · " + o.accepted + " accepted · " + o.provisional +
          " retained for review · " + o.rejected + " rejected · " + o.kept + " kept unchanged");
      }
      const gallery = el("div", panel, undefined, "appearance-cameras");
      for (const row of r.views) {
        const section = el("section", gallery, undefined, "appearance-camera");
        el("h3", section, "Frame " + row.frame);
        if (row.observation && row.after) {
          const frameLabel = " · frame " + row.frame;
          const wipe = comparisonWipe(section, row.observation, row.after, "Observation" + frameLabel, r.after + frameLabel);
          wipe.classList.add("appearance-wipe");
          const captions = el("div", section, undefined, "appearance-captions");
          for (const [caption, path] of [["Observation", row.observation], [r.after, row.after]]) {
            const original = link(captions, caption, base + path);
            original.target = "_blank";
            original.rel = "noopener";
          }
        } else el("p", section, "Waiting for a matched observation and render.", "sub");
        const changes = r.changes?.filter(c => c.frames.includes(row.frame));
        if (changes?.length) {
          const details = el("details", section);
          el("summary", details, "Edits using this view (" + changes.length + ")");
          const list = el("ul", details);
          for (const change of changes) {
            const obj = evidenceFor(change.target);
            const target = obj ? title(obj.label) + " #" + obj.id : title(String(change.target));
            const item = el("li", list);
            el("strong", item, target + (change.status === "provisional" ? " · retained for review" : ""));
            el("span", item, " — " + change.description);
          }
        }
      }
    };
    picker.selectedIndex = options.length - 1;
    picker.onchange = show;
    show();
  }
  if (report.blend) link(main, report.status === "complete" ? "Download appearance room (.blend)" : "Download current checkpoint (.blend)", base + report.blend);
  if (report.decisions?.length) {
    const details = el("details", main);
    el("summary", details, "Refinement decisions (" + report.decisions.length + ")");
    details.addEventListener("toggle", () => {
      if (!details.open || details.childElementCount > 1) return;
      for (const batch of report.decisions) {
      const detail = el("details", details);
      el("summary", detail, batch.phase.replaceAll("_"," ") + " · " + batch.status);
      for (const target of batch.review || []) el("p", detail, (target.id === "__scene__" ? "Whole room" : (evidenceFor(target.id)?.label || "") + " " + target.id) + " · " + target.reason);
      }
    });
  }
}

function contactOverviews(report, name) {
  const summaries = [
    ["Support gaps", "no_downward_support_contact"],
    ["Object intersections", "object_clash"],
  ];
  el("p", main, summaries.map(([label, key]) =>
    label + " " + (report.before[key] || 0) + " → " + (report.after[key] || 0)
  ).join("　·　"), "contact-summary");
  for (const view of report.scene_views) {
    const section = el("section", main, undefined, "contact-overview");
    const pair = el("div", section, undefined, "contact-pair");
    for (const phase of ["before", "after"]) {
      const figure = el("figure", pair);
      el("figcaption", figure, title(phase));
      const canvas = el("div", figure, undefined, "contact-frame");
      image(canvas, view[phase], title(phase) + " contact correction, frame " + view.frame);
      for (const [i, target] of view.targets.entries()) {
        const [x, y, right, bottom] = target.box;
        const mark = el("span", canvas, undefined, "contact-mark");
        mark.setAttribute("aria-hidden", "true");
        Object.assign(mark.style, {left: x * 100 + "%", top: y * 100 + "%",
          width: (right - x) * 100 + "%", height: (bottom - y) * 100 + "%"});
        el("b", mark, String(i + 1));
      }
    }
    const caption = el("div", section, undefined, "contact-caption");
    el("span", caption, "Frame " + view.frame, "sub");
    for (const [i, target] of view.targets.entries()) {
      const object = report.objects.find(o => o.id === target.id);
      const item = el("span", caption);
      el("b", item, String(i + 1));
      item.append(document.createTextNode(" " + name(target.id) +
        (object ? " · " + (1000 * Math.hypot(...object.delta_m)).toFixed(1) + " mm" : "")));
    }
  }
}

function renderContacts(report, scene) {
  if (!report) {
    el("p", main, "No contact correction run yet.", "empty");
    return;
  }
  const name = id => {
    const row = report.objects.find(o => o.id === id);
    const added = /^completion_(.+)_(\d+)$/.exec(id);
    if (added) return title(added[1]) + " " + added[2] + " · Added";
    return row && /^\d+$/.test(id) ? title(row.category) + " #" + id : id;
  };
  const source = report.input_step === "completion"
    ? "After object completion" : "Earlier run · before object completion";
  el("p", main, [source, report.preview ? "Preview" : "Published", ...(report.accepted === false ? ["Needs review"] : []), report.checked_objects + " objects checked",
    report.moved + " moved"].join(" · "), "sub");
  if (report.completion_candidate) {
    const candidate = report.completion_candidate;
    const a = link(main, "Completion review", "#/" + encodeURIComponent(scene) + "/steps/completion");
    a.after(document.createTextNode(" · " + candidate.objects_for_review.length
      + " added objects flagged in the input review · " + candidate.geometry_findings + " input geometry findings"));
  }
  const comparable = report.pairs.filter(p => p.kind !== "unsupported_disconnected_member");
  if (report.scene_views?.length) {
    contactOverviews(report, name);
  } else if (report.views?.some(v => v.file.endsWith(".webp"))) {
    const details = el("details", main, undefined, "contact-tree");
    el("summary", details, "Moved objects · " + report.moved);
    contactInspector(report, name, details);
  } else if (report.views?.length) {
    const details = el("details", main, undefined, "contact-tree");
    el("summary", details, "Archived comparisons");
    const gallery = el("div", details, undefined, "contact-gallery");
    for (const v of report.views) {
      const fig = el("figure", gallery);
      const full = link(fig, "", base + v.image);
      full.target = "_blank";
      full.rel = "noopener";
      image(full, v.image, "Observation, before and after for " + name(v.id));
      const row = report.objects.find(o => o.id === v.id);
      const gap = row?.support_gap_m;
      const change = gap?.every(Number.isFinite)
        ? " · support " + gap.map(m => (1000 * m).toFixed(1)).join(" → ") + " mm" : "";
      el("figcaption", fig, name(v.id) + " · frame " + v.frame + change);
    }
  }
  if (report.scene_views && report.moved) {
    const ledger = el("details", main, undefined, "contact-tree");
    el("summary", ledger, "All moved objects · " + report.moved);
    const table = el("table", ledger);
    const headers = el("tr", el("thead", table));
    for (const label of ["Object", "Parent", "Translation"]) el("th", headers, label);
    const body = el("tbody", table);
    for (const object of report.objects.filter(o => Math.hypot(...o.delta_m))) {
      const row = el("tr", body);
      el("td", row, name(object.id));
      el("td", row, object.parent ? name(object.parent) : "—");
      el("td", row, (1000 * Math.hypot(...object.delta_m)).toFixed(1) + " mm");
    }
  }
  const checks = el("details", main, undefined, "contact-tree");
  el("summary", checks, "Contact checks and room download");
  el("p", checks, comparable.filter(p => p.before && !p.after).length + " of " + comparable.length + " contact findings resolved.", "sub");
  if (report.model) link(checks, "Download corrected room (.glb)", base + report.model);
  const groups = new Map();
  for (const row of report.objects) {
    const parent = row.parent || (/^\d+$/.test(row.id) ? "Unresolved" : "Room");
    if (!groups.has(parent)) groups.set(parent, []);
    groups.get(parent).push(row);
  }
  const tree = el("div", checks);
  const draw = (parent, container) => {
    for (const row of groups.get(parent) || []) {
      const entry = el("details", container);
      const dist = Math.hypot(...row.delta_m) * 1000;
      el("summary", entry, name(row.id) + " · " + (dist ? dist.toFixed(1) + " mm" : "Original position"));
      const [before, after] = row.support_gap_m;
      if (Number.isFinite(before) && Number.isFinite(after) && Math.abs(after - before) >= 0.0005) {
        el("p", entry, "Signed support gap: " + (1000 * before).toFixed(1) + " → " + (1000 * after).toFixed(1) + " mm", "sub");
      }
      for (const kind of Object.keys(row.before)) {
        el("p", entry, title(kind) + "   " + row.before[kind] + " → " + (row.after[kind] || 0), "sub");
      }
      for (const p of comparable.filter(p => p.id === row.id && p.after && p.reason)) {
        if (p.reason === "No supported rigid translation.") continue;
        el("p", entry, (p.other ? name(p.other) + " · " : "") + p.reason, "sub");
      }
      draw(row.id, entry);
    }
  };
  const present = new Set(report.objects.map(o => o.id));
  for (const parent of groups.keys()) {
    if (present.has(parent)) continue;
    const group = el("details", tree);
    el("summary", group, name(parent));
    group.open = true;
    draw(parent, group);
  }
}

function renderCompletion(report) {
  if (!report) {
    el("p", main, "No object completion run yet.", "empty");
    return;
  }
  const candidates = report.candidates || [];
  const added = new Map(candidates.filter(o => o.decision === "add").map(o => [o.id, o]));
  const frames = new Map((report.frames || []).map(f => [f.frame_id, f]));
  const reviews = report.object_reviews || {};
  const decisionLabels = {
    add: report.published ? "Added" : "Proposed", existing: "Already present",
    uncertain: "Uncertain", out_of_scope: "Outside scope",
    passed: "Review passed", needs_review: "Needs review"
  };
  const state = report.published ? "Published" : report.preview ? "Isolated preview" : "Candidate";
  el("p", main, [state, report.quality === "needs_review" ? "Needs review" : (!report.published && title(report.status)), added.size + (report.published ? " added" : " proposed")].filter(Boolean).join(" · "), "sub");
  if (report.scope === "local") el("p", main, "Intermediate inspection · affected camera views only", "sub");
  if (report.issue) el("p", main, report.issue, "sub");

  function nameOf(obj) {
    const number = obj.existing_object_id ?? obj.id.match(/_(\d+)$/)?.[1];
    return title(obj.category || obj.id) + (number == null ? "" : " #" + String(Number(number) || number));
  }
  function supportName(id) {
    if (added.has(id)) return nameOf(added.get(id));
    const evidence = evidenceFor(id);
    return evidence ? title(evidence.label) + " #" + id : String(id);
  }
  function supportChain(obj) {
    const chain = [], seen = new Set([obj.id]);
    let id = obj.support_id;
    while (id != null && !seen.has(id)) {
      chain.push(id);
      seen.add(id);
      id = added.get(id)?.support_id;
    }
    return chain.reverse();
  }
  const marksByFrame = new Map();
  for (const obj of added.values()) {
    for (const {frame_id, box} of obj.evidence || []) {
      if (!frames.has(frame_id) || !Array.isArray(box) || box.length !== 4 ||
          !box.every(Number.isFinite) || box[2] <= box[0] || box[3] <= box[1]) continue;
      if (!marksByFrame.has(frame_id)) marksByFrame.set(frame_id, []);
      marksByFrame.get(frame_id).push({obj, box});
    }
  }
  let inspectMarked;
  function comparison(parent, frame, box, full, marks = []) {
    parent.replaceChildren();
    for (const [key, label] of [["observation", "Observation"], ["before", "Before"], ["after", report.published ? "After" : "Candidate"]]) {
      if (!frame[key]) continue;
      const fig = el("figure", parent);
      el("figcaption", fig, label);
      if (!box || full) {
        const wrap = el("div", fig, undefined, "completion-frame");
        const img = image(wrap, frame[key], label + " · frame " + frame.frame_id, false);
        const overlays = [];
        if (box) overlays.push({node: el("span", wrap, undefined, "completion-box"), box});
        if (key === "observation") {
          for (const mark of marks) {
            const node = button(wrap, "", () => inspectMarked(mark.obj, frame.frame_id), "completion-ring");
            node.title = nameOf(mark.obj);
            node.setAttribute("aria-label", "Inspect " + node.title);
            overlays.push({node, box: mark.box});
          }
        }
        if (!overlays.length) continue;
        const place = () => {
          for (const {node, box: [x, y, r, b]} of overlays) {
            Object.assign(node.style, {
              left: 100*x/img.naturalWidth+"%", top: 100*y/img.naturalHeight+"%",
              width: 100*(r-x)/img.naturalWidth+"%", height: 100*(b-y)/img.naturalHeight+"%"
            });
          }
        };
        if (img.complete && img.naturalWidth) place();
        else img.addEventListener("load", place, {once: true});
      } else {
        const canvas = el("canvas", fig);
        canvas.setAttribute("aria-label", label + " evidence crop");
        const img = new Image();
        img.onload = () => {
          const [x, y, r, b] = box;
          const pad = Math.max(12, Math.round(Math.max(r-x, b-y)*0.2));
          const left = Math.max(0, x-pad), top = Math.max(0, y-pad);
          const w = Math.min(img.width, r+pad)-left, h = Math.min(img.height, b+pad)-top;
          if (w <= 0 || h <= 0) return;
          canvas.width = w; canvas.height = h;
          canvas.getContext("2d").drawImage(img, left, top, w, h, 0, 0, w, h);
        };
        img.src = base + frame[key];
      }
    }
  }
  if (frames.size) {
    const overview = el("details", main);
    overview.open = true;
    el("summary", overview, "Scene views (" + frames.size + ")");
    const controls = el("div", overview, undefined, "completion-controls");
    const select = el("select", controls);
    select.setAttribute("aria-label", "Observation frame");
    for (const frame of frames.values()) {
      const count = new Set((marksByFrame.get(frame.frame_id) || []).map(m => m.obj.id)).size;
      el("option", select, "Frame " + frame.frame_id + (count ? " · " + count + " marked" : "")).value = frame.frame_id;
    }
    const first = [...frames.keys()].find(id => marksByFrame.has(id));
    if (first !== undefined) select.value = String(first);
    const strip = el("div", overview, undefined, "completion-gallery completion-scene-gallery");
    if (marksByFrame.size) {
      const label = el("label", controls);
      const toggle = el("input", label);
      toggle.type = "checkbox";
      toggle.checked = true;
      label.append(" Mark missing objects");
      toggle.onchange = () => strip.classList.toggle("hide-marks", !toggle.checked);
    }
    const show = () => {
      const frame = frames.get(Number(select.value));
      comparison(strip, frame, null, true, marksByFrame.get(frame.frame_id));
    };
    select.onchange = show;
    show();
  }
  if (candidates.length) {
    const section = el("section", main);
    el("h2", section, "Object evidence");
    const bench = el("div", section, undefined, "completion-bench");
    const nav = el("div", bench, undefined, "panel completion-nav");
    const filter = el("select", nav);
    filter.setAttribute("aria-label", "Candidate decision");
    function matches(obj, key) {
      if (key === "needs_review") return obj.decision === "add" && reviews[obj.id]?.pass === false;
      if (key === "passed") return obj.decision === "add" && reviews[obj.id]?.pass === true;
      return obj.decision === key;
    }
    for (const key of ["add", "needs_review", "passed", "existing", "uncertain", "out_of_scope"]) {
      const count = candidates.filter(o => matches(o, key)).length;
      if (count) el("option", filter, decisionLabels[key] + " (" + count + ")").value = key;
    }
    const list = el("div", nav, undefined, "completion-list");
    const panel = el("article", bench, undefined, "panel completion-inspector");
    const buttons = new Map();
    let selected;
    function inspect(obj, frameId) {
      selected = obj;
      for (const [id, btn] of buttons) btn.setAttribute("aria-pressed", String(id === obj.id));
      panel.replaceChildren();
      el("h3", panel, nameOf(obj));
      const review = reviews[obj.id];
      el("p", panel, [decisionLabels[obj.decision], review ? decisionLabels[review.pass ? "passed" : "needs_review"] : null].filter(Boolean).join(" · "), "completion-decision");
      const chain = supportChain(obj);
      if (chain.length) {
        const path = el("div", panel, undefined, "completion-support");
        el("strong", path, obj.decision === "uncertain" ? "Suggested support" : obj.relation === "attached_to" ? "Attached to" : "Support");
        const id = chain.at(-1);
        if (added.has(id)) button(path, supportName(id), () => {
          filter.value = "add";
          drawList(added.get(id));
          buttons.get(id)?.scrollIntoView({block:"nearest"});
        });
        else if (evidenceFor(id)) button(path, supportName(id), () => objectDetail(evidenceFor(id)));
        else el("span", path, supportName(id));
        if (chain.length > 1 || obj.support_part) {
          const ancestry = el("details", panel);
          el("summary", ancestry, "Support path");
          el("p", ancestry, chain.map(supportName).join(" → "));
          if (obj.support_part) el("p", ancestry, "Blender part · " + obj.support_part);
        }
      }
      const evidence = (obj.evidence || []).filter(e => frames.has(e.frame_id));
      if (evidence.length) {
        const tools = el("div", panel, undefined, "completion-controls");
        const view = el("select", tools);
        view.setAttribute("aria-label", "Object evidence frame");
        evidence.forEach((e, i) => { el("option", view, "Frame " + e.frame_id).value = i; });
        const match = evidence.findIndex(item => item.frame_id === frameId);
        if (match >= 0) view.value = String(match);
        let full = false;
        const toggle = button(tools, "Locate in full frame", () => {
          full = !full;
          toggle.textContent = full ? "Show evidence crop" : "Locate in full frame";
          redraw();
        });
        const strip = el("div", panel, undefined, "completion-gallery");
        function redraw() {
          const item = evidence[Number(view.value)];
          comparison(strip, frames.get(item.frame_id), item.box, full);
        }
        view.onchange = redraw;
        redraw();
      } else el("p", panel, "No individual observation box was recorded.", "sub");
      el("p", panel, obj.reason);
      if (review?.issues?.length) {
        const issues = el("div", panel, undefined, "completion-findings");
        el("strong", issues, "Review findings");
        for (const finding of review.issues) el("p", issues, finding);
      }
      el("small", panel, obj.id, "sub");
      if (obj.model) modelPanel(panel, obj.model, null);
    }
    function drawList(preferred, frameId) {
      list.replaceChildren();
      buttons.clear();
      const rows = candidates.filter(o => matches(o, filter.value));
      const current = rows.includes(preferred) ? preferred : rows[0];
      function row(parent, obj, depth) {
        const btn = button(parent, nameOf(obj), () => inspect(obj), "completion-pick");
        btn.style.paddingLeft = (10 + 8*Math.min(depth, 4)) + "px";
        if (reviews[obj.id]?.pass === false) el("small", btn, "Needs review");
        buttons.set(obj.id, btn);
        btn.title = [...supportChain(obj).map(supportName), nameOf(obj)].join(" → ");
      }
      if (current?.decision === "add") {
        // Group nested additions with the existing asset at the head of their support chain.
        const groups = new Map();
        for (const obj of rows) {
          const chain = supportChain(obj);
          const anchor = chain[0] ?? null;
          if (!groups.has(anchor)) groups.set(anchor, []);
          groups.get(anchor).push({obj, chain});
        }
        for (const [anchor, items] of groups) {
          const group = el("details", list);
          group.open = items.some(i => i.obj === current);
          el("summary", group, (anchor == null ? "Unassigned" : supportName(anchor)) + " · " + items.length);
          const order = i => [...i.chain.slice(1), i.obj.id].join("/");
          items.sort((a,b) => order(a).localeCompare(order(b), "en", {numeric:true}));
          for (const item of items) row(group, item.obj, Math.max(0, item.chain.length - 1));
        }
      } else {
        for (const obj of rows) row(list, obj, 0);
      }
      if (current) inspect(current, frameId);
    }
    inspectMarked = (obj, frameId) => {
      filter.value = "add";
      drawList(obj, frameId);
      panel.scrollIntoView({block: "start"});
    };
    filter.onchange = () => drawList(selected);
    drawList(null);
  }
  if (report.coverage) {
    const panel=el("details",main);
    el("summary",panel,"View coverage");
    const pct=n => (100*n).toFixed(1)+"%";
    el("p",panel,"Furniture views "+pct(report.coverage.furniture_fraction)+" · Selected views "+
      pct(report.coverage.selected_fraction)+" · All training views "+pct(report.coverage.all_available_fraction));
    if (report.coverage_map) {
      const map = el("figure",panel,undefined,"completion-coverage");
      image(map,report.coverage_map,"Five horizontal slices of the room, from floor to ceiling.");
      el("figcaption",map,"Low to high · Blue: furniture views · Green: additional coverage · Gray: outside selected views");
    }
    el("p",panel,"Coverage measures sampled room points inside camera frusta. Occlusion is excluded.","sub");
  }
  if (report.issues?.length) {
    const checks = el("details", main);
    el("summary", checks, "Open checks (" + report.issues.length + ")");
    for (const issue of report.issues) {
      const targets = issue.id || (issue.ids || issue.parts || []).join(", ");
      el("p", checks, typeof issue === "string" ? issue : [issue.kind && title(issue.kind), targets, issue.detail, ...(issue.issues || [])].filter(Boolean).join(" · "));
    }
  }
  if (report.regions?.length) {
    const detail = el("details", main);
    el("summary", detail, "Inspected regions");
    for (const region of report.regions) el("p", detail, region.id + " · " + region.status + " · " + region.reason);
  }
}

function renderBackground(background, record) {
  const process = background?.process || {};
  const edits = process.edits || [];
  const views = background?.views || [];
  if (!views.length && !edits.length) {
    el("p", main, record?.error || (record ? title(record.status) : "Waiting for background refinement."), "empty");
    return;
  }
  const statusText = background.geometry_passed ? "Geometry verified · Visual review pending" : title(record.status);
  const rounds = background.rounds;
  el("p", main, rounds ? statusText + " · Edit rounds " + rounds.used + " / " + rounds.limit : statusText, "sub");
  const surfaces = process.evidence || [];
  const openings = process.openings || [];
  let inspectWall;
  if (surfaces.length) {
    const evidence = el("section", main, undefined, "panel background-review");
    el("h2", evidence, "Structural observations");
    const gallery = el("div", evidence, undefined, "wall-gallery");
    for (const surface of surfaces) {
      const types = [...new Set(openings.filter(o => o.final?.wall === surface.wall).map(o => o.final.type))];
      const caption = [surface.wall, ...types].join(" · ");
      const card = figure(gallery, surface.image, caption);
      if (process.walls?.some(w => w.wall === surface.wall)) {
        button(card, "Inspect " + surface.wall, () => inspectWall(surface.wall), "inspect-wall");
      }
    }
    if (process.shell_heights) {
      const metres = z => Number(z).toFixed(3) + " m";
      const heights = el("p", evidence, undefined, "sub");
      heights.textContent = [["floor_z", "Floor"], ["ceiling_z", "Ceiling"]].map(([key, name]) =>
        name + " elevation " + process.shell_heights[key].map(metres).join(" → ")).join("   ·   ");
    }
  }
  const comparisons = new Map();
  function add(frame, observation, label, path, revision) {
    if (!comparisons.has(frame)) comparisons.set(frame, {observation, steps: []});
    comparisons.get(frame).steps.push({label, path, revision});
  }
  for (const view of views) add(view.frame, view.observation, "Initial", view.before);
  for (const edit of edits) {
    for (const view of edit.views) add(view.frame, view.observation, edit.label || "Edit " + edit.number + " · " + edit.target, view.image, edit.recipe_sha256);
  }
  for (const view of views) if (view.after) add(view.frame, view.observation, "Verified result", view.after);
  const panel = el("section", main, undefined, "panel background-review");
  const header = el("div", panel, undefined, "review-controls");
  el("h2", header, "Same-camera edit sequence");
  const label = el("label", header, "Capture ");
  const picker = el("select", label);
  const sorted = [...comparisons.keys()].sort((a, b) => comparisons.get(b).steps.length - comparisons.get(a).steps.length || a - b);
  for (const i of sorted) el("option", picker, String(i)).value = i;
  const buttons = el("div", panel, undefined, "edit-buttons");
  const liftLabel = el("label", buttons.parentNode, undefined, "render-exposure");
  const lift = el("input", liftLabel);
  lift.type = "checkbox";
  lift.checked = true;
  liftLabel.append(" Brighten render shadows for inspection");
  const images = el("div", panel, undefined, "background-pair lift-render");
  lift.onchange = () => images.classList.toggle("lift-render", lift.checked);
  function figure(container, path, caption) {
    const f = el("figure", container);
    const anchor = el("a", f);
    anchor.href = base + path;
    anchor.target = "_blank";
    anchor.rel = "noopener";
    image(anchor, path, caption, false);
    el("figcaption", f, caption);
    return f;
  }
  function showCapture() {
    const camera = comparisons.get(Number(picker.value));
    buttons.replaceChildren();
    function select(step) {
      [...buttons.children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === step)));
      images.replaceChildren();
      figure(images, camera.observation, "Training observation");
      const selected = camera.steps[step];
      const result = figure(images, selected.path, selected.label);
      const review = selected.revision && background.checks?.find(c => c.recipe_sha256 === selected.revision);
      if (review?.findings.length) {
        const issues = [...new Set(review.findings.map(f => f.object + " · " + f.code.replaceAll("_", " ")))];
        el("p", result, "Revision requested: " + issues.join(", "), "sub");
      }
    }
    camera.steps.forEach((s, i) => button(buttons, s.label, () => select(i)));
    select(camera.steps.length > 2 ? 1 : camera.steps.length - 1);
  }
  picker.onchange = showCapture;
  showCapture();

  const walls = process.walls || [];
  if (walls.length) {
    const check = el("section", main, undefined, "panel background-review");
    const heading = el("div", check, undefined, "review-controls");
    el("h2", heading, "Verify walls and openings");
    const control = el("label", heading, "Wall ");
    const choose = el("select", control);
    const evidence = new Map((process.evidence || []).map(s => [s.wall, s.image]));
    const ordered = [...walls].sort((a,b) => Number(evidence.has(b.wall))-Number(evidence.has(a.wall)));
    for (const wall of ordered) el("option", choose, wall.wall).value = wall.wall;
    const content = el("div", check, undefined, "background-pair");
    function showWall() {
      content.replaceChildren();
      const wall = walls.find(w => w.wall === choose.value);
      const wallOpenings = openings.filter(o => o.final?.wall === wall.wall || o.initial?.wall === wall.wall);
      const measurements = el("div", content, undefined, "wall-measures");
      el("h3", measurements, wall.wall);
      if (wallOpenings.length) {
        const matrix = el("table", measurements);
        const head = el("tr", el("thead", matrix));
        for (const h of ["Opening", "Initial W × H", "Refined W × H"]) el("th", head, h);
        const body = el("tbody", matrix);
        for (const op of wallOpenings) {
          const row = el("tr", body);
          el("th", row, op.id);
          for (const spec of [op.initial, op.final]) {
            const present = spec?.wall === wall.wall;
            el("td", row, present ? spec.width.toFixed(2) + " × " + spec.height.toFixed(2) + " m" : "—");
          }
        }
      }
      const names = (process.added_groups || []).filter(g => g.wall === wall.wall).map(g => g.id);
      if (names.length) {
        el("h4", measurements, "New attachments");
        const list = el("ul", measurements);
        names.forEach(n => el("li", list, n));
      }
      if (!names.length && !wallOpenings.length) el("p", measurements, "Solid-wall samples", "sub");
      const plot = el("figure", content);
      const canvas = el("canvas", plot);
      canvas.width = 800; canvas.height = 360;
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", wall.wall + " wall elevation with " + wall.samples.length + " measured ray checks");
      const ctx = canvas.getContext("2d");
      const scale = Math.min(754 / wall.width, 314 / wall.height);
      const w = scale * wall.width, h = scale * wall.height, x = (800-w)/2, y = (360-h)/2;
      ctx.fillStyle = "#f3f6f4"; ctx.fillRect(0,0,800,360);
      ctx.fillStyle = "#e0e9e5"; ctx.fillRect(x,y,w,h);
      ctx.strokeStyle = "#70847c"; ctx.strokeRect(x,y,w,h);
      for (const op of wallOpenings) {
        const spec = op.final;
        if (spec?.wall !== wall.wall) continue;
        ctx.strokeStyle = "#995a16";
        ctx.strokeRect(x + (spec.offset-spec.width/2)*scale, y+h-(spec.sill+spec.height)*scale,
          spec.width*scale, spec.height*scale);
      }
      for (const [u,z,solid,hit] of wall.samples) {
        ctx.fillStyle = solid !== hit ? "#b73721" : solid ? "#18705d" : "#bf7724";
        ctx.beginPath(); ctx.arc(x+u*scale, y+h-z*scale, 3.6, 0, 2*Math.PI); ctx.fill();
      }
      el("figcaption", plot, wall.samples.length + " rays · " + wall.width.toFixed(2) + " × " + wall.height.toFixed(2) + " m");
      const legend = el("p", plot, undefined, "ray-legend");
      el("span", legend, "● Solid wall"); el("span", legend, "● Clear opening");
    }
    inspectWall = wall => {
      choose.value = wall;
      showWall();
      check.scrollIntoView({block: "start"});
      choose.focus({preventScroll: true});
    };
    choose.onchange = showWall; showWall();
    if (background.checks?.length) {
      el("h3", check, "Validation history");
      const history = el("ul", check, undefined, "validation-history");
      for (const entry of background.checks) {
        const line = el("li", history);
        el("strong", line, entry.initial ? "Initial room check" : entry.passed ? "Passed" : "Revision requested");
        const issues = [...new Set(entry.findings.map(f => f.object + " · " + f.code.replaceAll("_", " ")))];
        line.append(" — " + (issues.length ? issues.join(", ") : entry.wall_rays + " wall rays"));
      }
      el("li", history, "Independent rebuild passed");
    }
    el("p", check, background.wall_rays + " wall rays verified · " + process.protected_assets +
      " assets preserved · " + process.cameras + " calibrated cameras", "sub");

  }
  if (background.summary) {
    const details = el("details", main, undefined, "panel");
    el("summary", details, "Editing notes and limitations");
    el("p", details, background.summary, "edit-notes");
  }
}

async function render() {
  const seq = ++navigation;
  main = root;
  if (dialog.open) dialog.close();
  const [id, stage, section = "observations"] = location.hash
    .slice(1)
    .split("/")
    .filter(Boolean)
    .map(decodeURIComponent);
  picker.closest("label").hidden = !id;
  const overview = document.querySelector("a.workspace");
  if (!id) {
    overview.setAttribute("aria-current", "page");
    main.replaceChildren();
    loadedScene = undefined;
    sceneOverview();
    return;
  }
  overview.removeAttribute("aria-current");
  if (!sceneIds.includes(id)) {
    main.replaceChildren();
    el("h1", main, "Scene workspace", "heading");
    el(
      "p",
      main,
      sceneIds.length
        ? "Unknown scene. Choose a scene above."
        : "No processed scenes found.",
    );
    return;
  }
  picker.value = id;
  if (loadedScene !== id) {
    main.replaceChildren();
    el("p", main, "Loading scene…", "empty");
    const nextBase = "/scenes/" + encodeURIComponent(id);
    const next = await json(nextBase + "/data");
    if (seq !== navigation) return;
    data = next;
    base = nextBase;
    loadedScene = id;
  }
  main.replaceChildren();
  const active = stage === "scene_initialization" && section === "observations" ? "assets" :
                 Object.hasOwn(sections, section) ? section : "observations";
  const stageKey = Object.keys(stages).find(key => stages[key].includes(active));
  const record = data.stages[stageKey];
  workspaceNavigation(stageKey, active);
  main = el("section", main, undefined, "step-content");
  el("h1", main, sections[active], "heading");
  runtimePanel(stageKey, active, record);
  if (stageKey === "scene_refinement") {
    if (active === "refinement_objects") renderRefinedObjects(data.refined_objects);
    else if (active === "appearance") renderAppearance(data.appearance);
    else if (active === "contacts") renderContacts(data.contacts, data.scene);
    else if (active === "completion") renderCompletion(data.completion);
    else renderBackground(data.background, record);
    return;
  }
  if (stageKey === "scene_initialization") {
    initializationView(active);
    return;
  }
  if (!record || !data.frames) { el("p",main,"Waiting for scene parsing.","empty"); return; }
  if (record.status === "running") {
    const reviewed = data.objects.filter(o => ["ready", "deferred", "structure"].includes(o.status)).length;
    const progress = data.objects.length ? ` · ${reviewed}/${data.objects.length} classified` : "";
    el("p", main, "Running" + progress + " · Refresh for the latest results.", "sub");
    const waiting = {
      observations: !data.frames.length && "Waiting for the first depth checkpoint.",
      evidence: !data.objects.length && "Waiting for the instance inventory.",
      layout: !data.room && !data.objects.some(o => o.status === "ready" || o.status === "structure")
        && "Waiting for room structure or reviewed instances.",
    };
    if (waiting[active]) {
      el("p", main, waiting[active], "empty");
      return;
    }
  }
  if (active === "layout") layout();
  else gallery(active);
}
function refresh() {
  render().catch((err) => {
    main.replaceChildren();
    el("p", main, err.message, "empty");
  });
}
picker.onchange = () => {
  const active = location.hash.split("/").at(-1);
  location.hash = Object.hasOwn(sections, active) ? href(picker.value, "steps", active) : href(picker.value);
};
window.addEventListener("hashchange", refresh);
try {
  sceneIds = await json("/scenes");
  for (const id of sceneIds) {
    const opt = el("option", picker, id);
    opt.value = id;
  }
  refresh();
} catch (err) {
  el("p", main, err.message, "empty");
}
