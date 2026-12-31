import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ---------------------------------------------------------------------------
// State (strictly click/tap-driven for Tree & Inspector)
// ---------------------------------------------------------------------------
const state = {
  sceneData: null,
  displayMode: "shaded_edges", // shaded_edges | shaded | wireframe | xray
  showNormals: false,
  colorByConvexity: false,
  colorByDihedrals: false,

  // 3D-only subtle hover cue (never mutates Tree or Inspector)
  hover3DFaceKey: null,

  // Explicit click/tap selections
  selectedFaceKeys: new Set(),
  selectedNodeId: null,       // selected ASM or PART node in tree
  selectedPartIds: new Set(), // parts belonging to selected ASM or PART
  activeFaceKey: null,        // face shown in Feature Inspector
  hiddenPartIds: new Set(),

  // 3D & DOM lookups
  faceMeshes: new Map(),      // faceKey -> THREE.Mesh
  partGroups: new Map(),      // part_id -> THREE.Group
  partEdgeLines: new Map(),   // part_id -> { convex, concave, smooth, boundary }
  descriptorMap: new Map(),   // faceKey -> FaceDescriptor
  nodeMap: new Map(),         // node_id -> serialized tree node
  treeRowByFace: new Map(),   // faceKey -> HTMLElement
  treeRowByNode: new Map(),   // node_id -> HTMLElement
  treeRowByPart: new Map(),   // part_id -> HTMLElement
  partIdsUnderNode: new Map(),// node_id -> string[]
};

const DEFAULT_STEEL = new THREE.Color(0.72, 0.76, 0.81);
const FACE_SELECT_COLOR = new THREE.Color(0xff9900); // high-contrast amber-orange
const PART_SELECT_COLOR = new THREE.Color(0x00d4ff); // high-contrast electric cyan
const CONVEXITY_COLORS = {
  convex: new THREE.Color(0xf59e0b),
  concave: new THREE.Color(0x06b6d4),
  flat: new THREE.Color(0x64748b),
  unknown: new THREE.Color(0xd946ef),
};
const DIHEDRAL_COLORS = {
  convex: 0x34d399,
  concave: 0xf87171,
  smooth: 0x38bdf8,
  boundary: 0x94a3b8,
};
const DEFAULT_EDGE_COLOR = 0x161b22;

// ---------------------------------------------------------------------------
// Main Three.js Viewport Setup
// ---------------------------------------------------------------------------
const viewportEl = document.getElementById("viewport");
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
viewportEl.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 1e6);
camera.up.set(0, 0, 1); // CAD standard Z-up
camera.position.set(120, -140, 100);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

// Studio CAD 3-point lighting
scene.add(new THREE.HemisphereLight(0xeef6ff, 0x334155, 1.05));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
keyLight.position.set(150, -120, 220);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xcbd5e1, 0.65);
fillLight.position.set(-180, 140, 90);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.45);
rimLight.position.set(0, 180, -120);
scene.add(rimLight);

const modelRoot = new THREE.Group();
scene.add(modelRoot);

// See-through (depthTest: false) highlight overlay + selection bounding box
const highlightOverlayRoot = new THREE.Group();
highlightOverlayRoot.renderOrder = 999;
scene.add(highlightOverlayRoot);

const normalsRoot = new THREE.Group();
normalsRoot.visible = false;
scene.add(normalsRoot);

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let isDragging = false;
let pointerDownPos = { x: 0, y: 0 };

// ---------------------------------------------------------------------------
// Bottom-Left 3D Reference Triad (X Red, Y Green, Z Blue)
// ---------------------------------------------------------------------------
const triadCanvas = document.getElementById("triad-canvas");
const triadRenderer = new THREE.WebGLRenderer({
  canvas: triadCanvas,
  antialias: true,
  alpha: true,
});
triadRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
triadRenderer.setSize(116, 116, false);

const triadScene = new THREE.Scene();
const triadCamera = new THREE.PerspectiveCamera(38, 1, 0.1, 50);
triadCamera.up.set(0, 0, 1);

function makeAxisLabelSprite(text, colorHex) {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext("2d");
  ctx.font = "bold 44px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = colorHex;
  ctx.fillText(text, 32, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(0.42, 0.42, 1);
  return sprite;
}

function buildReferenceTriad() {
  // Origin sphere
  const originMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.11, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0xe2e8f0 })
  );
  triadScene.add(originMesh);

  const axes = [
    { dir: new THREE.Vector3(1, 0, 0), hex: 0xf87171, css: "#f87171", label: "X" },
    { dir: new THREE.Vector3(0, 1, 0), hex: 0x34d399, css: "#34d399", label: "Y" },
    { dir: new THREE.Vector3(0, 0, 1), hex: 0x38bdf8, css: "#38bdf8", label: "Z" },
  ];

  for (const ax of axes) {
    // Positive arrow
    const arrow = new THREE.ArrowHelper(ax.dir, new THREE.Vector3(0, 0, 0), 1.05, ax.hex, 0.28, 0.16);
    triadScene.add(arrow);

    // Subtle negative stub
    const stubGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      ax.dir.clone().multiplyScalar(-0.28),
    ]);
    const stub = new THREE.Line(
      stubGeom,
      new THREE.LineBasicMaterial({ color: ax.hex, transparent: true, opacity: 0.3 })
    );
    triadScene.add(stub);

    // Crisp axis label
    const lbl = makeAxisLabelSprite(ax.label, ax.css);
    lbl.position.copy(ax.dir).multiplyScalar(1.32);
    triadScene.add(lbl);
  }
}
buildReferenceTriad();

function resize() {
  const w = viewportEl.clientWidth;
  const h = viewportEl.clientHeight;
  if (w === 0 || h === 0) return;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
window.addEventListener("resize", resize);
resize();

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);

  // Sync triad orientation to main camera
  const dir = new THREE.Vector3();
  camera.getWorldDirection(dir);
  triadCamera.position.copy(dir).multiplyScalar(-4.2);
  triadCamera.up.copy(camera.up);
  triadCamera.lookAt(0, 0, 0);
  triadRenderer.render(triadScene, triadCamera);
}
animate();

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function faceKeyOf(partId, faceId) {
  return `${partId}::${faceId}`;
}

function fmtVec(v, digits = 3) {
  if (!v) return "-";
  return `(${v.map((x) => Number(x).toFixed(digits)).join(", ")})`;
}

function showLoading(msg) {
  document.getElementById("loading-text").textContent = msg;
  document.getElementById("loading-overlay").classList.remove("hidden");
}

function hideLoading() {
  document.getElementById("loading-overlay").classList.add("hidden");
}

function clearHighlightOverlay() {
  while (highlightOverlayRoot.children.length > 0) {
    const child = highlightOverlayRoot.children.pop();
    if (child.geometry && child.userData.ownsGeometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }
  }
}

function clearScene() {
  clearHighlightOverlay();
  while (modelRoot.children.length > 0) {
    const child = modelRoot.children.pop();
    child.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
  }
  while (normalsRoot.children.length > 0) {
    const child = normalsRoot.children.pop();
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  }
  state.faceMeshes.clear();
  state.partGroups.clear();
  state.partEdgeLines.clear();
  state.descriptorMap.clear();
  state.nodeMap.clear();
  state.treeRowByFace.clear();
  state.treeRowByNode.clear();
  state.treeRowByPart.clear();
  state.partIdsUnderNode.clear();
  state.hover3DFaceKey = null;
  state.selectedFaceKeys.clear();
  state.selectedNodeId = null;
  state.selectedPartIds.clear();
  state.activeFaceKey = null;
  state.hiddenPartIds.clear();
}

// ---------------------------------------------------------------------------
// Build 3D Model from API Payload
// ---------------------------------------------------------------------------
function buildScene(data) {
  clearScene();
  state.sceneData = data;

  for (const [partId, descs] of Object.entries(data.descriptors)) {
    for (const d of descs) {
      state.descriptorMap.set(faceKeyOf(partId, d.face_id), d);
    }
  }

  for (const partMesh of data.meshes) {
    const pGroup = new THREE.Group();
    pGroup.userData.partId = partMesh.part_id;
    modelRoot.add(pGroup);
    state.partGroups.set(partMesh.part_id, pGroup);

    for (const f of partMesh.faces) {
      const key = faceKeyOf(partMesh.part_id, f.face_id);
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.Float32BufferAttribute(f.positions, 3));
      geom.setAttribute("normal", new THREE.Float32BufferAttribute(f.normals, 3));
      geom.setIndex(f.indices);

      const baseColor = f.color
        ? new THREE.Color().setRGB(f.color[0], f.color[1], f.color[2])
        : DEFAULT_STEEL.clone();

      const mat = new THREE.MeshStandardMaterial({
        color: baseColor.clone(),
        metalness: 0.22,
        roughness: 0.44,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });

      const mesh = new THREE.Mesh(geom, mat);
      mesh.userData = {
        partId: partMesh.part_id,
        partName: partMesh.part_name,
        faceId: f.face_id,
        faceKey: key,
        baseColor,
      };
      pGroup.add(mesh);
      state.faceMeshes.set(key, mesh);
    }

    const edgeLines = {};
    for (const [bucket, coords] of Object.entries(partMesh.edges || {})) {
      if (!coords || coords.length === 0) continue;
      const eGeom = new THREE.BufferGeometry();
      eGeom.setAttribute("position", new THREE.Float32BufferAttribute(coords, 3));
      const eMat = new THREE.LineBasicMaterial({
        color: DEFAULT_EDGE_COLOR,
        transparent: true,
        opacity: 0.85,
      });
      const lines = new THREE.LineSegments(eGeom, eMat);
      lines.userData = { edgeBucket: bucket, partId: partMesh.part_id };
      pGroup.add(lines);
      edgeLines[bucket] = lines;
    }
    state.partEdgeLines.set(partMesh.part_id, edgeLines);
  }

  buildNormalArrows();
  applyDisplayStyles();
  renderTree(data.tree, data.descriptors);
  renderWarnings(data.warnings);
  renderSelectionTray();
  renderEmptyInspector();

  const stats = data.stats || {};
  const t = data.timings_s ? ` · ${data.timings_s.total}s` : "";
  document.getElementById("status-pill").textContent =
    `${data.source_names.join(" + ")} · ${stats.part_count || 0} parts · ${stats.face_count || 0} faces${t}`;

  fitCameraToObject(modelRoot);
}

function buildNormalArrows() {
  const box = new THREE.Box3().setFromObject(modelRoot);
  const diag = box.isEmpty() ? 50 : box.getSize(new THREE.Vector3()).length();
  const arrowLen = Math.max(1.5, Math.min(25, diag * 0.045));

  for (const [key, desc] of state.descriptorMap.entries()) {
    const dir = new THREE.Vector3(...desc.direction);
    if (dir.lengthSq() < 1e-6) continue;
    dir.normalize();
    const origin = new THREE.Vector3(...desc.origin);
    const color = desc.surface_type === "plane" ? 0x38bdf8 : 0xfbbf24;
    const arrow = new THREE.ArrowHelper(dir, origin, arrowLen, color, arrowLen * 0.28, arrowLen * 0.16);
    arrow.userData.partId = desc.part_id;
    arrow.userData.faceKey = key;
    normalsRoot.add(arrow);
  }
}

// ---------------------------------------------------------------------------
// High-Contrast Material & See-Through Highlight Overlay
// ---------------------------------------------------------------------------
function updateFaceMaterial(mesh) {
  const { faceKey, partId, baseColor } = mesh.userData;
  const mat = mesh.material;
  const desc = state.descriptorMap.get(faceKey);

  const isSelectedFace = state.selectedFaceKeys.has(faceKey);
  const isSelectedPart = state.selectedPartIds.has(partId);
  const isHover3D = state.hover3DFaceKey === faceKey;

  if (isSelectedFace) {
    mat.color.copy(FACE_SELECT_COLOR);
    mat.emissive.setHex(0xff6600);
    mat.emissiveIntensity = 0.55;
  } else if (isSelectedPart) {
    mat.color.copy(PART_SELECT_COLOR);
    mat.emissive.setHex(0x0284c7);
    mat.emissiveIntensity = 0.45;
  } else {
    if (state.colorByConvexity && desc) {
      mat.color.copy(CONVEXITY_COLORS[desc.convexity] || CONVEXITY_COLORS.unknown);
    } else {
      mat.color.copy(baseColor);
    }
    if (isHover3D) {
      mat.emissive.setHex(0x38bdf8);
      mat.emissiveIntensity = 0.22;
    } else {
      mat.emissive.setHex(0x000000);
      mat.emissiveIntensity = 0.0;
    }
  }

  mat.wireframe = state.displayMode === "wireframe";
  if (state.displayMode === "xray") {
    mat.transparent = true;
    mat.opacity = 0.28;
    mat.depthWrite = false;
  } else {
    mat.transparent = false;
    mat.opacity = 1.0;
    mat.depthWrite = true;
  }
}

function rebuildHighlightOverlay() {
  clearHighlightOverlay();

  // 1) See-through (depthTest: false) amber silhouette for selected faces
  if (state.selectedFaceKeys.size > 0) {
    const faceOverlayMat = new THREE.MeshBasicMaterial({
      color: 0xffaa00,
      transparent: true,
      opacity: 0.34,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const faceEdgeMat = new THREE.LineBasicMaterial({
      color: 0xffdd57,
      transparent: true,
      opacity: 0.9,
      depthTest: false,
    });

    for (const key of state.selectedFaceKeys) {
      const src = state.faceMeshes.get(key);
      if (!src || state.hiddenPartIds.has(src.userData.partId)) continue;
      const ghost = new THREE.Mesh(src.geometry, faceOverlayMat);
      ghost.renderOrder = 1000;
      highlightOverlayRoot.add(ghost);

      const edgesGeom = new THREE.EdgesGeometry(src.geometry, 25);
      const edgeLines = new THREE.LineSegments(edgesGeom, faceEdgeMat);
      edgeLines.userData.ownsGeometry = true;
      edgeLines.renderOrder = 1001;
      highlightOverlayRoot.add(edgeLines);
    }
  }

  // 2) See-through cyan silhouette + bounding box for selected part/assembly
  if (state.selectedPartIds.size > 0) {
    const partOverlayMat = new THREE.MeshBasicMaterial({
      color: 0x00e5ff,
      transparent: true,
      opacity: 0.22,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const selBox = new THREE.Box3();
    for (const pid of state.selectedPartIds) {
      if (state.hiddenPartIds.has(pid)) continue;
      const grp = state.partGroups.get(pid);
      if (grp) selBox.expandByObject(grp);
      for (const mesh of state.faceMeshes.values()) {
        if (mesh.userData.partId !== pid) continue;
        const ghost = new THREE.Mesh(mesh.geometry, partOverlayMat);
        ghost.renderOrder = 998;
        highlightOverlayRoot.add(ghost);
      }
    }
    if (!selBox.isEmpty()) {
      const boxHelper = new THREE.Box3Helper(selBox, 0x00e5ff);
      boxHelper.material.depthTest = false;
      boxHelper.material.transparent = true;
      boxHelper.material.opacity = 0.85;
      boxHelper.userData.ownsGeometry = true;
      boxHelper.renderOrder = 1002;
      highlightOverlayRoot.add(boxHelper);
    }
  }
}

function applyDisplayStyles() {
  for (const mesh of state.faceMeshes.values()) {
    updateFaceMaterial(mesh);
  }
  const showEdges = state.displayMode !== "shaded";
  for (const [pid, edgeMap] of state.partEdgeLines.entries()) {
    const isSelPart = state.selectedPartIds.has(pid);
    for (const [bucket, lines] of Object.entries(edgeMap)) {
      lines.visible = showEdges || state.colorByDihedrals || isSelPart;
      if (isSelPart && !state.colorByDihedrals) {
        lines.material.color.setHex(0x7dd3fc);
        lines.material.opacity = 1.0;
      } else {
        lines.material.color.setHex(
          state.colorByDihedrals ? (DIHEDRAL_COLORS[bucket] ?? DEFAULT_EDGE_COLOR) : DEFAULT_EDGE_COLOR
        );
        lines.material.opacity = state.colorByDihedrals ? 1.0 : 0.78;
      }
    }
  }
  normalsRoot.visible = state.showNormals;
  for (const arrow of normalsRoot.children) {
    arrow.visible = !state.hiddenPartIds.has(arrow.userData.partId);
  }
  updateLegend();
}

function updateLegend() {
  const box = document.getElementById("legend-box");
  const items = [];
  if (state.colorByConvexity) {
    items.push(["#f59e0b", "Convex"], ["#06b6d4", "Concave"], ["#64748b", "Flat"], ["#d946ef", "Other"]);
  }
  if (state.colorByDihedrals) {
    items.push(["#34d399", "Convex Edge"], ["#f87171", "Concave Edge"], ["#38bdf8", "Smooth Edge"]);
  }
  if (state.showNormals) {
    items.push(["#38bdf8", "Plane Normal"], ["#fbbf24", "Axis Direction"]);
  }
  if (items.length === 0) {
    box.classList.add("hidden");
    return;
  }
  box.innerHTML = items
    .map(([c, lbl]) => `<span class="legend-item"><span class="legend-swatch" style="background:${c}"></span>${lbl}</span>`)
    .join("");
  box.classList.remove("hidden");
}

function refreshSelectionVisuals() {
  applyDisplayStyles();
  rebuildHighlightOverlay();

  for (const [key, row] of state.treeRowByFace.entries()) {
    row.classList.toggle("selected", state.selectedFaceKeys.has(key));
  }
  for (const [nid, row] of state.treeRowByNode.entries()) {
    row.classList.toggle("selected-part", nid === state.selectedNodeId);
  }
}

function revealTreeRow(row) {
  let parent = row.parentElement;
  while (parent && parent.id !== "tree-container") {
    if (parent.classList.contains("tree-children") && parent.classList.contains("collapsed")) {
      parent.classList.remove("collapsed");
      const toggle = parent.previousElementSibling?.querySelector(".tree-toggle");
      if (toggle) toggle.textContent = "▾";
    }
    parent = parent.parentElement;
  }
  row.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

// ---------------------------------------------------------------------------
// Assembly & Feature Tree Rendering (Click-Only Selection)
// ---------------------------------------------------------------------------
function collectPartIds(node) {
  state.nodeMap.set(node.node_id, node);
  if (node.node_type === "part" && node.part_id) {
    state.partIdsUnderNode.set(node.node_id, [node.part_id]);
    return [node.part_id];
  }
  const acc = [];
  for (const ch of node.children || []) {
    acc.push(...collectPartIds(ch));
  }
  state.partIdsUnderNode.set(node.node_id, acc);
  return acc;
}

function featureSummary(d) {
  const parts = [`F#${d.face_id}`, d.surface_type];
  if (d.radius != null) parts.push(`R=${d.radius.toFixed(2)}`);
  if (d.half_angle_deg != null) parts.push(`${d.half_angle_deg.toFixed(1)}°`);
  if (d.convexity && d.convexity !== "flat" && d.convexity !== "unknown") {
    parts.push(d.convexity);
  }
  return parts.join(" · ");
}

function renderTree(roots, descriptorsByPart) {
  const container = document.getElementById("tree-container");
  container.innerHTML = "";

  for (const root of roots) {
    collectPartIds(root);
    container.appendChild(buildTreeNodeEl(root, descriptorsByPart));
  }
}

function buildTreeNodeEl(node, descriptorsByPart) {
  const wrap = document.createElement("div");
  wrap.className = "tree-node";

  const row = document.createElement("div");
  row.className = "tree-row";
  row.dataset.searchText = `${node.name} ${node.node_type}`.toLowerCase();

  const isAsm = node.node_type === "assembly";
  const hasChildren = isAsm ? (node.children?.length > 0) : (node.face_count > 0);
  const startCollapsed = !isAsm;

  const toggle = document.createElement("span");
  toggle.className = "tree-toggle";
  toggle.textContent = hasChildren ? (startCollapsed ? "▸" : "▾") : "";
  toggle.title = "Expand / collapse";

  const eye = document.createElement("span");
  eye.className = "tree-eye";
  eye.textContent = "👁";
  eye.title = "Toggle visibility";

  const badge = document.createElement("span");
  badge.className = `node-badge ${isAsm ? "badge-asm" : "badge-part"}`;
  badge.textContent = isAsm ? "ASM" : "PART";

  const label = document.createElement("span");
  label.className = "node-label";
  label.textContent = node.name;
  label.title = `${node.name} (${node.node_id})`;

  const meta = document.createElement("span");
  meta.className = "node-meta";
  meta.textContent = isAsm ? `${node.children.length}` : `${node.face_count}F`;

  row.append(toggle, eye, badge, label, meta);
  wrap.appendChild(row);

  state.treeRowByNode.set(node.node_id, row);
  if (!isAsm && node.part_id) {
    state.treeRowByPart.set(node.part_id, row);
  }

  const childrenEl = document.createElement("div");
  childrenEl.className = `tree-children${startCollapsed ? " collapsed" : ""}`;

  if (isAsm) {
    for (const ch of node.children || []) {
      childrenEl.appendChild(buildTreeNodeEl(ch, descriptorsByPart));
    }
  } else if (node.part_id) {
    const descs = descriptorsByPart[node.part_id] || [];
    for (const d of descs) {
      const fKey = faceKeyOf(node.part_id, d.face_id);
      const fRow = document.createElement("div");
      fRow.className = "tree-row";
      fRow.dataset.faceKey = fKey;
      fRow.dataset.searchText =
        `${node.name} f#${d.face_id} ${d.surface_type} ${d.convexity}`.toLowerCase();

      const fBadge = document.createElement("span");
      fBadge.className = `node-badge badge-${d.surface_type}`;
      fBadge.textContent = d.surface_type.slice(0, 3).toUpperCase();

      const fLabel = document.createElement("span");
      fLabel.className = "node-label";
      fLabel.textContent = featureSummary(d);

      const fMeta = document.createElement("span");
      fMeta.className = "node-meta";
      fMeta.textContent = `${d.area.toFixed(1)}`;

      fRow.append(fBadge, fLabel, fMeta);
      childrenEl.appendChild(fRow);
      state.treeRowByFace.set(fKey, fRow);

      // Click-only Tree Face -> 3D Highlight + Inspector
      fRow.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectFace(fKey, ev.ctrlKey || ev.metaKey);
      });
      fRow.addEventListener("dblclick", (ev) => {
        ev.stopPropagation();
        const mesh = state.faceMeshes.get(fKey);
        if (mesh) fitCameraToObject(mesh);
      });
    }
  }

  wrap.appendChild(childrenEl);

  // Chevron toggles expand/collapse only
  toggle.addEventListener("click", (ev) => {
    ev.stopPropagation();
    if (!hasChildren) return;
    const collapsed = childrenEl.classList.toggle("collapsed");
    toggle.textContent = collapsed ? "▸" : "▾";
  });

  // Visibility toggle
  eye.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const pids = state.partIdsUnderNode.get(node.node_id) || [];
    const anyVisible = pids.some((p) => !state.hiddenPartIds.has(p));
    for (const p of pids) {
      if (anyVisible) state.hiddenPartIds.add(p);
      else state.hiddenPartIds.delete(p);
      const grp = state.partGroups.get(p);
      if (grp) grp.visible = !anyVisible;
      const pRow = state.treeRowByPart.get(p);
      if (pRow) pRow.classList.toggle("hidden-node", anyVisible);
    }
    row.classList.toggle("hidden-node", anyVisible);
    refreshSelectionVisuals();
  });

  // Clicking ASM/PART row selects & highlights it in 3D + shows summary in Inspector
  row.addEventListener("click", () => {
    selectTreeNode(node.node_id);
  });

  row.addEventListener("dblclick", (ev) => {
    ev.stopPropagation();
    const pids = state.partIdsUnderNode.get(node.node_id) || [];
    const box = new THREE.Box3();
    for (const p of pids) {
      const grp = state.partGroups.get(p);
      if (grp) box.expandByObject(grp);
    }
    if (!box.isEmpty()) fitCameraToBox(box);
  });

  return wrap;
}

// ---------------------------------------------------------------------------
// Selection Actions (Click-Only)
// ---------------------------------------------------------------------------
function clearAllSelection() {
  state.selectedFaceKeys.clear();
  state.selectedNodeId = null;
  state.selectedPartIds.clear();
  state.activeFaceKey = null;
  refreshSelectionVisuals();
  renderSelectionTray();
  renderEmptyInspector();
}

function selectFace(faceKey, multi) {
  state.selectedNodeId = null;
  state.selectedPartIds.clear();

  if (!multi) {
    state.selectedFaceKeys.clear();
  }
  if (state.selectedFaceKeys.has(faceKey) && multi) {
    state.selectedFaceKeys.delete(faceKey);
    state.activeFaceKey = state.selectedFaceKeys.size > 0
      ? [...state.selectedFaceKeys][state.selectedFaceKeys.size - 1]
      : null;
  } else {
    state.selectedFaceKeys.add(faceKey);
    state.activeFaceKey = faceKey;
  }

  refreshSelectionVisuals();
  renderSelectionTray();

  if (state.activeFaceKey) {
    const desc = state.descriptorMap.get(state.activeFaceKey);
    if (desc) renderFaceInspector(desc);
    const row = state.treeRowByFace.get(state.activeFaceKey);
    if (row) revealTreeRow(row);
  } else {
    renderEmptyInspector();
  }
}

function selectTreeNode(nodeId) {
  state.selectedFaceKeys.clear();
  state.activeFaceKey = null;
  state.selectedNodeId = nodeId;
  state.selectedPartIds = new Set(state.partIdsUnderNode.get(nodeId) || []);

  refreshSelectionVisuals();
  renderSelectionTray();

  const node = state.nodeMap.get(nodeId);
  if (node) renderNodeInspector(node);
}

// ---------------------------------------------------------------------------
// 3D Pointer Interaction (Subtle 3D-only hover; Click selects)
// ---------------------------------------------------------------------------
function pickFaceAtEvent(ev) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointer, camera);
  const visibleMeshes = [];
  for (const mesh of state.faceMeshes.values()) {
    if (!state.hiddenPartIds.has(mesh.userData.partId)) {
      visibleMeshes.push(mesh);
    }
  }
  const hits = raycaster.intersectObjects(visibleMeshes, false);
  return hits.length > 0 ? hits[0].object : null;
}

renderer.domElement.addEventListener("pointerdown", (ev) => {
  isDragging = false;
  pointerDownPos = { x: ev.clientX, y: ev.clientY };
});

renderer.domElement.addEventListener("pointermove", (ev) => {
  if (Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y) > 4) {
    isDragging = true;
  }
  if (ev.buttons !== 0 || !state.sceneData) return;

  // 3D-only subtle cursor/face pre-highlight; never touches Tree or Inspector
  const hit = pickFaceAtEvent(ev);
  const nextKey = hit ? hit.userData.faceKey : null;
  if (nextKey !== state.hover3DFaceKey) {
    const prevKey = state.hover3DFaceKey;
    state.hover3DFaceKey = nextKey;
    renderer.domElement.style.cursor = nextKey ? "pointer" : "grab";
    if (prevKey && state.faceMeshes.has(prevKey)) {
      updateFaceMaterial(state.faceMeshes.get(prevKey));
    }
    if (nextKey && state.faceMeshes.has(nextKey)) {
      updateFaceMaterial(state.faceMeshes.get(nextKey));
    }
  }
});

renderer.domElement.addEventListener("pointerleave", () => {
  if (state.hover3DFaceKey) {
    const prevKey = state.hover3DFaceKey;
    state.hover3DFaceKey = null;
    if (state.faceMeshes.has(prevKey)) {
      updateFaceMaterial(state.faceMeshes.get(prevKey));
    }
  }
});

renderer.domElement.addEventListener("pointerup", (ev) => {
  if (isDragging || ev.button !== 0 || !state.sceneData) return;
  const hit = pickFaceAtEvent(ev);
  if (hit) {
    selectFace(hit.userData.faceKey, ev.ctrlKey || ev.metaKey);
  } else {
    clearAllSelection();
  }
});

// ---------------------------------------------------------------------------
// Right Panel: Feature / Part / Assembly Inspector
// ---------------------------------------------------------------------------
function renderEmptyInspector() {
  document.getElementById("inspector-body").innerHTML = `
    <div class="empty-hint">
      Click any face in the 3D model, or click any assembly, part, or feature in the Assembly Tree to highlight and inspect it.
      <br/><br/>
      Tip: <code>Ctrl+Click</code> faces to build a multi-face query group. Double-click any tree item to zoom to it.
    </div>
  `;
}

function renderNodeInspector(node) {
  const body = document.getElementById("inspector-body");
  const pids = state.partIdsUnderNode.get(node.node_id) || [];
  const typeCounts = {};
  let totalArea = 0;
  let totalFaces = 0;

  for (const pid of pids) {
    const descs = state.sceneData?.descriptors?.[pid] || [];
    for (const d of descs) {
      typeCounts[d.surface_type] = (typeCounts[d.surface_type] || 0) + 1;
      totalArea += d.area || 0;
      totalFaces += 1;
    }
  }

  const rows = [
    ["Name", node.name],
    ["Kind", node.node_type.toUpperCase()],
    ["Node ID", node.node_id],
    ["Parts", String(pids.length)],
    ["Total Faces", String(totalFaces)],
    ["Total Area", `${totalArea.toFixed(2)} mm²`],
  ];
  if (node.prototype_id) rows.push(["Prototype", node.prototype_id]);

  const breakdownHtml = Object.entries(typeCounts)
    .sort((a, b) => b[1] - a[1])
    .map(([t, c]) => `<span class="node-badge badge-${t}">${t}: ${c}</span>`)
    .join(" ");

  body.innerHTML = `
    <div class="prop-card">
      <div class="prop-title">
        <span>${node.name}</span>
        <span class="node-badge ${node.node_type === "assembly" ? "badge-asm" : "badge-part"}">${node.node_type.toUpperCase()}</span>
      </div>
      <div class="prop-grid">
        ${rows.map(([k, v]) => `<div class="prop-key">${k}</div><div class="prop-val">${v}</div>`).join("")}
      </div>
    </div>
    <div class="prop-card">
      <div class="prop-title"><span>Feature Breakdown</span></div>
      <div class="adj-list">${breakdownHtml || '<span class="prop-key">None</span>'}</div>
    </div>
  `;
}

function renderFaceInspector(desc) {
  const body = document.getElementById("inspector-body");
  const dirLabel = desc.surface_type === "plane" ? "Outward Normal" : "Canonical Axis";
  const rows = [
    ["Part Name", desc.part_name],
    ["Part ID", desc.part_id],
    ["Face ID", `#${desc.face_id}`],
    ["Surface", desc.surface_type],
    ["Convexity", desc.convexity],
    ["Area", `${desc.area.toFixed(3)} mm²`],
  ];
  if (desc.radius != null) rows.push(["Radius", `${desc.radius.toFixed(4)} mm`]);
  if (desc.minor_radius != null) rows.push(["Minor R", `${desc.minor_radius.toFixed(4)} mm`]);
  if (desc.half_angle_deg != null) rows.push(["Half Angle", `${desc.half_angle_deg.toFixed(3)}°`]);
  rows.push([dirLabel, fmtVec(desc.direction, 4)]);
  rows.push(["Origin", fmtVec(desc.origin, 3)]);
  rows.push(["BBox Min", fmtVec(desc.bbox_min, 2)]);
  rows.push(["BBox Max", fmtVec(desc.bbox_max, 2)]);
  rows.push(["Samples", `${(desc.sample_points || []).length} pts`]);

  const adjEntries = Object.entries(desc.adjacent || {});
  const adjHtml =
    adjEntries.length === 0
      ? `<span class="prop-key">None</span>`
      : adjEntries
          .map(
            ([nfid, etype]) =>
              `<span class="adj-chip ${etype}" data-adj-key="${faceKeyOf(desc.part_id, nfid)}">F#${nfid} · ${etype}</span>`
          )
          .join("");

  body.innerHTML = `
    <div class="prop-card">
      <div class="prop-title">
        <span>Face #${desc.face_id}</span>
        <span class="node-badge badge-${desc.surface_type}">${desc.surface_type}</span>
      </div>
      <div class="prop-grid">
        ${rows.map(([k, v]) => `<div class="prop-key">${k}</div><div class="prop-val">${v}</div>`).join("")}
      </div>
    </div>
    <div class="prop-card">
      <div class="prop-title"><span>Adjacent Faces (${adjEntries.length})</span></div>
      <div class="adj-list">${adjHtml}</div>
    </div>
  `;

  body.querySelectorAll(".adj-chip").forEach((chip) => {
    chip.addEventListener("click", () => selectFace(chip.dataset.adjKey, false));
  });
}

function renderSelectionTray() {
  document.getElementById("sel-count").textContent = String(state.selectedFaceKeys.size);
  const list = document.getElementById("sel-list");
  list.innerHTML = "";
  for (const key of state.selectedFaceKeys) {
    const d = state.descriptorMap.get(key);
    if (!d) continue;
    const chip = document.createElement("span");
    chip.className = "sel-chip";
    chip.textContent = `${d.part_name}:F#${d.face_id}`;
    chip.title = "Click to remove";
    chip.addEventListener("click", () => {
      state.selectedFaceKeys.delete(key);
      if (state.activeFaceKey === key) state.activeFaceKey = null;
      refreshSelectionVisuals();
      renderSelectionTray();
    });
    list.appendChild(chip);
  }
}

function renderWarnings(warnings) {
  const box = document.getElementById("warnings-box");
  if (!warnings || warnings.length === 0) {
    box.classList.add("hidden");
    return;
  }
  box.innerHTML = `<strong>Warnings (${warnings.length}):</strong><br/>` + warnings.slice(0, 12).join("<br/>");
  box.classList.remove("hidden");
}

// ---------------------------------------------------------------------------
// Camera Presets
// ---------------------------------------------------------------------------
function fitCameraToObject(obj) {
  const box = new THREE.Box3().setFromObject(obj);
  if (!box.isEmpty()) fitCameraToBox(box);
}

function fitCameraToBox(box, viewDir = new THREE.Vector3(1, -1.2, 0.9)) {
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const radius = Math.max(1.0, size.length() * 0.5);
  const dist = (radius / Math.sin(THREE.MathUtils.degToRad(camera.fov * 0.5))) * 1.15;

  camera.near = Math.max(0.01, dist / 2000);
  camera.far = dist * 40;
  camera.updateProjectionMatrix();

  const dir = viewDir.clone().normalize();
  camera.position.copy(center).addScaledVector(dir, dist);
  controls.target.copy(center);
  controls.update();
}

// ---------------------------------------------------------------------------
// Toolbar & UI Events
// ---------------------------------------------------------------------------
document.querySelectorAll(".tb-btn[data-view]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const box = new THREE.Box3().setFromObject(modelRoot);
    if (box.isEmpty()) return;
    const dirs = {
      fit: new THREE.Vector3(1, -1.2, 0.9),
      iso: new THREE.Vector3(1, -1, 0.85),
      front: new THREE.Vector3(0, -1, 0),
      top: new THREE.Vector3(0, -0.001, 1),
      right: new THREE.Vector3(1, 0, 0),
    };
    fitCameraToBox(box, dirs[btn.dataset.view] || dirs.iso);
  });
});

document.querySelectorAll(".tb-btn[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.displayMode = btn.dataset.mode;
    document.querySelectorAll(".tb-btn[data-mode]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    applyDisplayStyles();
  });
});

document.getElementById("btn-toggle-normals").addEventListener("click", (ev) => {
  state.showNormals = !state.showNormals;
  ev.currentTarget.classList.toggle("active", state.showNormals);
  applyDisplayStyles();
});

document.getElementById("btn-toggle-convexity").addEventListener("click", (ev) => {
  state.colorByConvexity = !state.colorByConvexity;
  ev.currentTarget.classList.toggle("active", state.colorByConvexity);
  applyDisplayStyles();
});

document.getElementById("btn-toggle-dihedrals").addEventListener("click", (ev) => {
  state.colorByDihedrals = !state.colorByDihedrals;
  ev.currentTarget.classList.toggle("active", state.colorByDihedrals);
  applyDisplayStyles();
});

document.getElementById("btn-expand-all").addEventListener("click", () => {
  document.querySelectorAll("#tree-container .tree-children").forEach((el) => el.classList.remove("collapsed"));
  document.querySelectorAll("#tree-container .tree-toggle").forEach((el) => {
    if (el.textContent) el.textContent = "▾";
  });
});

document.getElementById("btn-collapse-all").addEventListener("click", () => {
  document.querySelectorAll("#tree-container .tree-children").forEach((el) => el.classList.add("collapsed"));
  document.querySelectorAll("#tree-container .tree-toggle").forEach((el) => {
    if (el.textContent) el.textContent = "▸";
  });
});

document.getElementById("btn-show-all").addEventListener("click", () => {
  state.hiddenPartIds.clear();
  for (const grp of state.partGroups.values()) grp.visible = true;
  document.querySelectorAll("#tree-container .hidden-node").forEach((el) => el.classList.remove("hidden-node"));
  refreshSelectionVisuals();
});

document.getElementById("btn-clear-selection").addEventListener("click", clearAllSelection);

document.getElementById("btn-copy-faces").addEventListener("click", async () => {
  const ids = [...state.selectedFaceKeys]
    .map((k) => state.descriptorMap.get(k)?.face_id)
    .filter((x) => x !== undefined);
  if (ids.length === 0) return;
  await navigator.clipboard.writeText(ids.join(","));
  const btn = document.getElementById("btn-copy-faces");
  btn.textContent = "Copied!";
  setTimeout(() => (btn.textContent = "Copy IDs"), 1200);
});

document.getElementById("tree-search").addEventListener("input", (ev) => {
  const q = ev.target.value.trim().toLowerCase();
  const rows = document.querySelectorAll("#tree-container .tree-row");
  if (!q) {
    rows.forEach((r) => (r.style.display = ""));
    return;
  }
  rows.forEach((r) => {
    const match = (r.dataset.searchText || "").includes(q);
    r.style.display = match ? "" : "none";
    if (match) revealTreeRow(r);
  });
});

// ---------------------------------------------------------------------------
// API Loading (Workspace Picker + File Upload + Drag-and-Drop)
// ---------------------------------------------------------------------------
async function loadWorkspacePath(relOrAbsPath) {
  if (!relOrAbsPath) return;
  showLoading(`Loading ${relOrAbsPath}…`);
  try {
    const unify = document.getElementById("chk-unify").checked;
    const res = await fetch("/api/load-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paths: [relOrAbsPath], unify_faces: unify }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    buildScene(await res.json());
  } catch (err) {
    alert(`Failed to load STEP file:\n${err.message}`);
  } finally {
    hideLoading();
  }
}

async function loadUploadedFiles(fileList) {
  if (!fileList || fileList.length === 0) return;
  showLoading(`Uploading & processing ${fileList.length} STEP file(s)…`);
  try {
    const fd = new FormData();
    for (const f of fileList) fd.append("files", f);
    fd.append("unify_faces", String(document.getElementById("chk-unify").checked));
    const res = await fetch("/api/load-upload", { method: "POST", body: fd });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    buildScene(await res.json());
  } catch (err) {
    alert(`Failed to load uploaded STEP file(s):\n${err.message}`);
  } finally {
    hideLoading();
  }
}

document.getElementById("btn-load-workspace").addEventListener("click", () => {
  const val = document.getElementById("workspace-select").value;
  loadWorkspacePath(val);
});

document.getElementById("file-upload").addEventListener("change", (ev) => {
  loadUploadedFiles(ev.target.files);
  ev.target.value = "";
});

const vpWrap = document.getElementById("viewport-wrap");
const dropOverlay = document.getElementById("drop-overlay");
vpWrap.addEventListener("dragover", (ev) => {
  ev.preventDefault();
  dropOverlay.classList.remove("hidden");
});
vpWrap.addEventListener("dragleave", (ev) => {
  if (ev.target === dropOverlay) dropOverlay.classList.add("hidden");
});
vpWrap.addEventListener("drop", (ev) => {
  ev.preventDefault();
  dropOverlay.classList.add("hidden");
  loadUploadedFiles(ev.dataTransfer.files);
});

window.addEventListener("keydown", (ev) => {
  if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT") return;
  if (ev.key.toLowerCase() === "f") fitCameraToObject(modelRoot);
  if (ev.key === "Escape") clearAllSelection();
});

async function init() {
  try {
    const [cfgRes, filesRes] = await Promise.all([
      fetch("/api/config"),
      fetch("/api/workspace-files"),
    ]);
    const cfg = await cfgRes.json();
    const filesData = await filesRes.json();
    const sel = document.getElementById("workspace-select");
    for (const f of filesData.files || []) {
      const opt = document.createElement("option");
      opt.value = f.abs_path;
      opt.textContent = `${f.rel_path} (${f.size_kb} KB)`;
      sel.appendChild(opt);
    }
    if (cfg.initial_file) {
      sel.value = cfg.initial_file;
      await loadWorkspacePath(cfg.initial_file);
    }
  } catch (err) {
    console.error("Inspector init error:", err);
  }
}

init();
