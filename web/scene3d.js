import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';

// 颜色体系 A — 可信度：表达"模型对预测有多确定"，用于区段发光/标注框
const GRADE_COLOR = {
  green: 0x34d399,
  yellow: 0xfbbf24,
  red: 0xf87171,
  idle: 0x22d3ee,
};

// 颜色体系 B — 故障：红色恒定表示"这里是模型预测的故障点"，与可信度颜色相互独立
const FAULT_COLOR = 0xff3b30;

function makeLabel(text, accent = '#22d3ee') {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 72;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = 'rgba(6, 16, 24, 0.86)';
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  const r = 12;
  ctx.beginPath();
  ctx.moveTo(r, 1);
  ctx.lineTo(canvas.width - r, 1);
  ctx.quadraticCurveTo(canvas.width - 1, 1, canvas.width - 1, r);
  ctx.lineTo(canvas.width - 1, canvas.height - r);
  ctx.quadraticCurveTo(canvas.width - 1, canvas.height - 1, canvas.width - r, canvas.height - 1);
  ctx.lineTo(r, canvas.height - 1);
  ctx.quadraticCurveTo(1, canvas.height - 1, 1, canvas.height - r);
  ctx.lineTo(1, r);
  ctx.quadraticCurveTo(1, 1, r, 1);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = '#d9f2fa';
  ctx.font = 'bold 34px "Microsoft YaHei", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, canvas.width / 2, canvas.height / 2 + 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(2.4, 0.68, 1);
  return sprite;
}

function makeGlow(color) {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, 'rgba(255,255,255,0.95)');
  g.addColorStop(0.35, 'rgba(255,255,255,0.5)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    color,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(1.5, 1.5, 1);
  return sprite;
}

export function createScene(container, opts = {}) {
  const width = container.clientWidth || 900;
  const height = container.clientHeight || 620;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  } catch (e) {
    throw new Error('当前浏览器不支持 WebGL');
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(width, height);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  container.appendChild(renderer.domElement);
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute('aria-label', '三维配电室交互场景，点击设备查看详情');

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x050b11);
  scene.fog = new THREE.Fog(0x050b11, 34, 78);

  const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 240);
  camera.position.set(17, 13, 21);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1.6, -2);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.minDistance = 7;
  controls.maxDistance = 52;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.update();

  scene.add(new THREE.HemisphereLight(0x8fd8ff, 0x0a141c, 0.85));
  scene.add(new THREE.AmbientLight(0x334455, 0.55));
  const key = new THREE.DirectionalLight(0xcdeeff, 1.5);
  key.position.set(12, 20, 10);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0x2dd4bf, 0.5);
  fill.position.set(-14, 8, -10);
  scene.add(fill);

  // ---------------- 地面与墙体 ----------------
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(46, 34),
    new THREE.MeshStandardMaterial({ color: 0x0a1a24, metalness: 0.25, roughness: 0.85 })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = 0;
  scene.add(floor);

  const grid = new THREE.GridHelper(46, 46, 0x1e4b5e, 0x0f2a36);
  grid.position.y = 0.012;
  grid.material.transparent = true;
  grid.material.opacity = 0.55;
  scene.add(grid);

  const wallMat = new THREE.MeshStandardMaterial({
    color: 0x0b1d28,
    metalness: 0.1,
    roughness: 0.9,
    transparent: true,
    opacity: 0.72,
    side: THREE.DoubleSide,
  });
  const backWall = new THREE.Mesh(new THREE.PlaneGeometry(46, 10), wallMat);
  backWall.position.set(0, 5, -13);
  scene.add(backWall);
  const sideWall = new THREE.Mesh(new THREE.PlaneGeometry(34, 10), wallMat);
  sideWall.rotation.y = Math.PI / 2;
  sideWall.position.set(-18, 5, 0);
  scene.add(sideWall);

  const strip = new THREE.Mesh(
    new THREE.BoxGeometry(46, 0.12, 0.12),
    new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.55 })
  );
  strip.position.set(0, 9.6, -12.9);
  scene.add(strip);

  // ---------------- 设备注册 ----------------
  const devices = {};      // id -> { group, indicatorMat, glow, zone, type, position }
  const zoneGrades = { 1: 'idle', 2: 'idle', 3: 'idle', 4: 'idle' };
  const clickable = [];
  const pulseItems = [];

  function register(id, group, zone, type, glowPos) {
    const glow = makeGlow(GRADE_COLOR.idle);
    glow.position.copy(glowPos);
    glow.userData.glow = true;
    group.add(glow);
    group.userData.deviceId = id;
    group.userData.zone = zone;
    group.userData.type = type;
    group.traverse((o) => {
      if (o.isMesh || o.isSprite) {
        o.userData.deviceId = id;
        clickable.push(o);
      }
    });
    devices[id] = { id, group, glow, zone, type, basePos: glowPos.clone() };
    scene.add(group);
    return group;
  }

  function indicator(parent, x, y, z) {
    const geo = new THREE.SphereGeometry(0.1, 12, 12);
    const mat = new THREE.MeshStandardMaterial({
      color: GRADE_COLOR.idle,
      emissive: GRADE_COLOR.idle,
      emissiveIntensity: 2.2,
      roughness: 0.3,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(x, y, z);
    parent.add(mesh);
    pulseItems.push(mat);
    return mat;
  }

  // ---------------- 变压器 ----------------
  function createTransformer(id, x, z, zone) {
    const g = new THREE.Group();
    g.position.set(x, 0, z);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0x23485c,
      metalness: 0.72,
      roughness: 0.36,
      emissive: 0x061c26,
      emissiveIntensity: 0.8,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(2.4, 2.0, 1.8), bodyMat);
    body.position.y = 1.2;
    g.add(body);

    const plinth = new THREE.Mesh(
      new THREE.BoxGeometry(2.9, 0.22, 2.3),
      new THREE.MeshStandardMaterial({ color: 0x14232e, metalness: 0.5, roughness: 0.7 })
    );
    plinth.position.y = 0.11;
    g.add(plinth);

    const cover = new THREE.Mesh(
      new THREE.BoxGeometry(2.56, 0.16, 1.96),
      new THREE.MeshStandardMaterial({ color: 0x2f5b70, metalness: 0.8, roughness: 0.3 })
    );
    cover.position.y = 2.28;
    g.add(cover);

    const finMat = new THREE.MeshStandardMaterial({ color: 0x1d3d4e, metalness: 0.7, roughness: 0.45 });
    for (let i = 0; i < 7; i++) {
      const fin = new THREE.Mesh(new THREE.BoxGeometry(0.06, 1.35, 1.55), finMat);
      fin.position.set(-1.32 - (i % 2) * 0.12, 1.15, -0.6 + i * 0.2);
      g.add(fin);
      const fin2 = fin.clone();
      fin2.position.x = 1.32 + (i % 2) * 0.12;
      g.add(fin2);
    }

    const porcelain = new THREE.MeshStandardMaterial({ color: 0xb9c6cc, metalness: 0.15, roughness: 0.35 });
    [-0.72, 0, 0.72].forEach((bx) => {
      const bush = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.14, 0.95, 10), porcelain);
      bush.position.set(bx, 2.85, 0);
      g.add(bush);
      const top = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.08, 10), porcelain);
      top.position.set(bx, 3.36, 0);
      g.add(top);
    });

    const mat = indicator(g, 0, 2.45, 0.72);
    const label = makeLabel(id);
    label.position.set(0, 4.0, 0);
    g.add(label);

    // 状态光环
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(1.7, 1.95, 48),
      new THREE.MeshBasicMaterial({
        color: GRADE_COLOR.idle, transparent: true, opacity: 0.4,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
      })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.03;
    ring.userData.zoneRing = zone;
    g.add(ring);
    zoneRings.push(ring);

    register(id, g, zone, '变压器', new THREE.Vector3(0, 2.45, 0.72));
    devices[id].indicatorMat = mat;
    devices[id].bodyMat = bodyMat;
    return g;
  }

  // ---------------- 开关柜 ----------------
  function createCabinet(id, x, z, zone) {
    const g = new THREE.Group();
    g.position.set(x, 0, z);
    const mat = new THREE.MeshStandardMaterial({
      color: 0x264456,
      metalness: 0.62,
      roughness: 0.42,
      emissive: 0x05161f,
      emissiveIntensity: 0.7,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(1.05, 2.3, 0.82), mat);
    body.position.y = 1.15;
    g.add(body);

    const panel = new THREE.Mesh(
      new THREE.BoxGeometry(0.9, 1.7, 0.04),
      new THREE.MeshStandardMaterial({ color: 0x10222e, metalness: 0.4, roughness: 0.55 })
    );
    panel.position.set(0, 1.25, 0.43);
    g.add(panel);

    for (let i = 0; i < 3; i++) {
      const line = new THREE.Mesh(
        new THREE.BoxGeometry(0.72, 0.03, 0.02),
        new THREE.MeshBasicMaterial({ color: 0x2b6b7f })
      );
      line.position.set(0, 0.7 + i * 0.42, 0.46);
      g.add(line);
    }

    const statusMat = indicator(g, 0, 2.16, 0.44);
    const label = makeLabel(id, '#2dd4bf');
    label.position.set(0, 2.95, 0);
    g.add(label);

    register(id, g, zone, '开关柜', new THREE.Vector3(0, 2.16, 0.44));
    devices[id].indicatorMat = statusMat;
    devices[id].bodyMat = mat;
    return g;
  }

  // ---------------- 出线终端与杆塔 ----------------
  function createFeederBox(id, x, y, z, zone) {
    const g = new THREE.Group();
    g.position.set(x, y, z);
    const box = new THREE.Mesh(
      new THREE.BoxGeometry(0.5, 0.42, 0.36),
      new THREE.MeshStandardMaterial({ color: 0x2b4f60, metalness: 0.7, roughness: 0.35 })
    );
    g.add(box);
    const mat = indicator(g, 0, 0.3, 0);
    const label = makeLabel(id, '#fbbf24');
    label.position.set(0, 0.85, 0);
    g.add(label);
    register(id, g, zone, '出线终端', new THREE.Vector3(0, 0.3, 0));
    devices[id].indicatorMat = mat;
    return g;
  }

  function createTower(id, x, z, zone) {
    const g = new THREE.Group();
    g.position.set(x, 0, z);
    const steel = new THREE.MeshStandardMaterial({ color: 0x3a5464, metalness: 0.8, roughness: 0.35 });
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.22, 6.2, 10), steel);
    pole.position.y = 3.1;
    g.add(pole);
    [4.4, 5.3].forEach((h, i) => {
      const arm = new THREE.Mesh(new THREE.BoxGeometry(2.6 - i * 0.6, 0.1, 0.1), steel);
      arm.position.y = h;
      g.add(arm);
      [-0.9, 0.9].forEach((ox) => {
        const ins = new THREE.Mesh(
          new THREE.CylinderGeometry(0.07, 0.09, 0.28, 8),
          new THREE.MeshStandardMaterial({ color: 0xb9c6cc, roughness: 0.4 })
        );
        ins.position.set(ox * (i ? 0.6 : 1), h + 0.2, 0);
        g.add(ins);
      });
    });
    const label = makeLabel(id, '#94a3b8');
    label.position.set(0, 6.7, 0);
    g.add(label);
    register(id, g, zone, '杆塔', new THREE.Vector3(0, 5.3, 0));
    return g;
  }

  const zoneRings = [];

  createTransformer('TR-01', -9.5, -5.2, 1);
  createTransformer('TR-02', -9.5, 2.2, 2);

  const cabX = [-3, -1, 1, 3, 5, 7];
  const cabIds = ['SW-01', 'SW-02', 'SW-03', 'SW-04', 'SW-05', 'SW-06'];
  const cabZone = [1, 1, 2, 2, 3, 4];
  cabIds.forEach((id, i) => createCabinet(id, cabX[i], -7.2, cabZone[i]));

  createFeederBox('FDR-01', 5, 2.7, -6.6, 3);
  createFeederBox('FDR-02', 7, 2.7, -6.6, 4);
  createFeederBox('FDR-03', 3.2, 2.7, -6.6, 4);

  createTower('TWR-01', 9.5, 7.5, 3);
  createTower('TWR-02', 13, 2, 4);
  createTower('TWR-03', 6.5, 11, 4);

  // 记录设备本体的原始自发光，正常态时还原，避免整屋泛绿
  Object.values(devices).forEach((d) => {
    if (d.bodyMat) {
      d.baseEmissive = d.bodyMat.emissive.getHex();
      d.baseEmissiveIntensity = d.bodyMat.emissiveIntensity;
    }
  });

  // ---------------- 故障电流路径动画 ----------------
  // 从上游电源（变压器）沿设备链流向预测故障点，用流光表示短路电流路径
  const flowGroup = new THREE.Group();
  flowGroup.visible = false;
  scene.add(flowGroup);
  let flowCurve = null;
  const flowDots = [];

  function clearFlow() {
    flowGroup.visible = false;
    while (flowGroup.children.length) {
      const c = flowGroup.children.pop();
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }
    flowDots.length = 0;
    flowCurve = null;
  }

  function buildFlow(zone) {
    clearFlow();
    const z = Number(zone);
    const src = devices[z <= 2 ? `TR-0${z}` : 'TR-02'] || devices['TR-01'];
    const inZone = Object.values(devices).filter((d) => d.zone === z);
    const target = inZone.find((d) => d.id.startsWith('FDR')) || inZone[0];
    if (!src || !target) return;
    const mids = inZone
      .filter((d) => d !== target)
      .sort((a, b) => a.group.position.distanceTo(src.group.position)
        - b.group.position.distanceTo(src.group.position));
    const pts = [src.group.position.clone()];
    mids.forEach((d) => pts.push(d.group.position.clone()));
    pts.push(target.group.position.clone());
    // 抬到设备上部，避免穿模
    pts.forEach((p) => { p.y = 1.5 + Math.max(0, p.y) * 0.1; });

    flowCurve = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.25);
    flowGroup.add(new THREE.Mesh(
      new THREE.TubeGeometry(flowCurve, 96, 0.085, 8, false),
      new THREE.MeshBasicMaterial({
        color: 0xff4d2e, transparent: true, opacity: 0.45,
        blending: THREE.AdditiveBlending, depthWrite: false,
      })
    ));
    for (let i = 0; i < 12; i++) {
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.16, 12, 12),
        new THREE.MeshBasicMaterial({
          color: 0xffc6ad, transparent: true, opacity: 0.95,
          blending: THREE.AdditiveBlending, depthWrite: false,
        })
      );
      dot.userData.t = i / 12;
      flowGroup.add(dot);
      flowDots.push(dot);
    }
    flowGroup.visible = true;
  }

  // ---------------- 区段实时数据看板 ----------------
  // 使用 Sprite 实现：始终正对相机，拖动视角时文字不会被拉斜/翻面
  const ZONE_META = { 1: '城区主干', 2: '工业园区', 3: '沿海支线', 4: '山区末端' };
  const ZONE_ANCHOR = {
    1: [-9.5, 5.8, -5.2],
    2: [-9.5, 5.8, 2.2],
    3: [5.0, 5.2, -7.6],
    4: [13.0, 8.8, 2.0],
  };
  const zoneLabels = {};

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function renderZoneLabel(item) {
    const { ctx, canvas } = item;
    const d = item.data || {};
    const accent = d.fault ? '#f87171' : d.affected ? '#fbbf24' : '#34d399';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    roundRect(ctx, 2, 2, canvas.width - 4, canvas.height - 4, 16);
    ctx.fillStyle = 'rgba(5, 14, 22, 0.9)';
    ctx.fill();
    ctx.strokeStyle = accent;
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.fillStyle = accent;
    ctx.fillRect(16, 14, 6, canvas.height - 28);

    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#d9f2fa';
    ctx.font = 'bold 30px "Microsoft YaHei", sans-serif';
    const title = `区段 ${item.zone} · ${d.name || ZONE_META[item.zone]}${d.meas ? ' ◉量测' : ''}`;
    ctx.fillText(title, 38, 40);

    const m = d.mag || [];
    const v = (x) => (x == null || isNaN(Number(x)) ? '--' : Number(x).toFixed(1));
    const voltY = 92;
    let x = 38;
    [['A', v(m[0]), '#f87171'], ['B', v(m[1]), '#34d399'], ['C', v(m[2]), '#60a5fa']].forEach(([ph, val, col]) => {
      ctx.fillStyle = col;
      ctx.font = 'bold 26px "Microsoft YaHei", sans-serif';
      ctx.fillText(ph, x, voltY);
      x += 24;
      ctx.fillStyle = '#e6f1f6';
      ctx.font = 'bold 30px "Consolas", monospace';
      ctx.fillText(val, x, voltY);
      x += ctx.measureText(val).width + 16;
    });
    ctx.fillStyle = '#64748b';
    ctx.font = '22px "Consolas", monospace';
    ctx.fillText('V', x, voltY);

    const statusY = 148;
    if (d.fault) {
      ctx.fillStyle = '#fca5a5';
      ctx.font = 'bold 26px "Microsoft YaHei", sans-serif';
      ctx.fillText(`⚠ ${d.pred || '故障'} · 故障概率 ${Math.round((d.prob || 0) * 100)}%`, 38, statusY);
    } else if (d.affected) {
      ctx.fillStyle = '#fbbf24';
      ctx.font = 'bold 26px "Microsoft YaHei", sans-serif';
      ctx.fillText(`▲ 受故障影响 · 电压跌落 ${Math.round((d.drop || 0) * 100)}%`, 38, statusY);
    } else {
      ctx.fillStyle = '#6ee7b7';
      ctx.font = 'bold 26px "Microsoft YaHei", sans-serif';
      ctx.fillText('● 运行正常', 38, statusY);
    }
    item.tex.needsUpdate = true;
  }

  function createZoneLabel(zone) {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 184;
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    const mat = new THREE.SpriteMaterial({
      map: tex, transparent: true, depthWrite: false, depthTest: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(5.9, 2.12, 1);
    sprite.position.set(...ZONE_ANCHOR[zone]);
    sprite.renderOrder = 999;
    scene.add(sprite);
    const item = { zone, canvas, ctx: canvas.getContext('2d'), tex, sprite, data: null, key: '' };
    zoneLabels[zone] = item;
    item.data = { name: ZONE_META[zone], mag: [], fault: false, meas: false };
    renderZoneLabel(item);
    return item;
  }
  [1, 2, 3, 4].forEach(createZoneLabel);

  // 每帧/每次轮询刷新：三相电压 + 该区段故障状态
  function updateTelemetry(t) {
    if (!t) return;
    const inf = t.infer || {};
    const measZone = Number(t.measloc) || 0;
    const zones = t.zones || {};
    [1, 2, 3, 4].forEach((z) => {
      const it = zoneLabels[z];
      if (!it) return;
      const zi = zones[z] || zones[String(z)] || {};
      const mag = zi.mag || t.mag || [];
      const isFaultZone = !!inf.is_fault && Number(inf.zone) === z;
      const affected = !isFaultZone && !!zi.affected;
      const data = {
        name: ZONE_META[z],
        mag,
        fault: isFaultZone,
        affected,
        drop: Number(zi.drop) || 0,
        pred: isFaultZone ? (inf.pred || '故障') : '',
        prob: Number(inf.fault_prob) || 0,
        meas: z === measZone,
      };
      const key = `${isFaultZone}|${affected}|${data.pred}|${Math.round(data.prob * 1000)}|` +
        `${Math.round(data.drop * 1000)}|${data.meas}|` +
        mag.map((q) => Math.round(Number(q) * 10)).join(',');
      if (key === it.key) return;
      it.key = key;
      it.data = data;
      renderZoneLabel(it);
    });
  }

  // ---------------- 母线 ----------------
  const metal = new THREE.MeshStandardMaterial({ color: 0x5d7d8c, metalness: 0.9, roughness: 0.25 });
  const busCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-5.2, 3.5, -7.2),
    new THREE.Vector3(-1, 3.5, -7.2),
    new THREE.Vector3(3, 3.5, -7.2),
    new THREE.Vector3(7.4, 3.5, -7.2),
  ]);
  scene.add(new THREE.Mesh(new THREE.TubeGeometry(busCurve, 40, 0.075, 8, false), metal));

  [[-9.5, -5.2], [-9.5, 2.2]].forEach(([tx, tz]) => {
    const arm = new THREE.CatmullRomCurve3([
      new THREE.Vector3(tx, 3.45, tz),
      new THREE.Vector3(tx + 2.6, 3.55, tz),
      new THREE.Vector3(-5.4, 3.5, -7.2),
    ]);
    scene.add(new THREE.Mesh(new THREE.TubeGeometry(arm, 30, 0.065, 8, false), metal));
  });

  // ---------------- 出线电缆 ----------------
  const cableMat = new THREE.MeshStandardMaterial({ color: 0x12222c, metalness: 0.3, roughness: 0.75 });
  const cableDefs = [
    { from: [5, 2.55, -6.6], to: [9.5, 5.1, 7.5] },
    { from: [7, 2.55, -6.6], to: [13, 5.1, 2] },
    { from: [3.2, 2.55, -6.6], to: [6.5, 5.1, 11] },
  ];
  cableDefs.forEach((d) => {
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(...d.from),
      new THREE.Vector3(d.from[0] + 1.2, 1.4, d.from[2] + 3),
      new THREE.Vector3(d.to[0] - 0.8, 2.2, (d.from[2] + d.to[2]) / 2),
      new THREE.Vector3(...d.to),
    ]);
    scene.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 60, 0.055, 6, false), cableMat));
  });

  // ---------------- 故障特效 ----------------
  const faultGroup = new THREE.Group();
  faultGroup.visible = false;
  scene.add(faultGroup);

  const COUNT = 150;
  const pGeo = new THREE.BufferGeometry();
  const pPos = new Float32Array(COUNT * 3);
  const pVel = [];
  for (let i = 0; i < COUNT; i++) {
    pPos[i * 3] = (Math.random() - 0.5) * 0.8;
    pPos[i * 3 + 1] = Math.random() * 1.4;
    pPos[i * 3 + 2] = (Math.random() - 0.5) * 0.8;
    pVel.push(new THREE.Vector3(
      (Math.random() - 0.5) * 0.9,
      0.7 + Math.random() * 1.1,
      (Math.random() - 0.5) * 0.9
    ));
  }
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  const pMat = new THREE.PointsMaterial({
    color: FAULT_COLOR,
    size: 0.19,
    transparent: true,
    opacity: 0.95,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const particles = new THREE.Points(pGeo, pMat);
  faultGroup.add(particles);

  const shockRing = new THREE.Mesh(
    new THREE.RingGeometry(0.6, 0.78, 48),
    new THREE.MeshBasicMaterial({
      color: FAULT_COLOR, transparent: true, opacity: 0.8,
      side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  shockRing.rotation.x = -Math.PI / 2;
  shockRing.position.y = 0.06;
  faultGroup.add(shockRing);

  const coreLight = new THREE.PointLight(FAULT_COLOR, 0, 12, 2);
  coreLight.position.set(0, 1.2, 0);
  faultGroup.add(coreLight);

  // 竖直红色光柱信标：远距离也能一眼定位到故障设备
  const beacon = new THREE.Mesh(
    new THREE.CylinderGeometry(0.05, 0.05, 7.5, 8),
    new THREE.MeshBasicMaterial({
      color: FAULT_COLOR, transparent: true, opacity: 0.3,
      blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  beacon.position.y = 3.6;
  faultGroup.add(beacon);

  // 预测故障点文字标注：始终说明“这里是模型指向的故障位置”，颜色仅代表可信度
  let faultLabel = makeLabel('预测故障点', '#f87171');
  faultLabel.position.set(0, 3.1, 0);
  faultGroup.add(faultLabel);

  function setFaultLabel(text, accent) {
    const canvas = document.createElement('canvas');
    canvas.width = 600;
    canvas.height = 84;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'rgba(6, 16, 24, 0.92)';
    ctx.strokeStyle = accent;
    ctx.lineWidth = 3;
    const r = 14;
    ctx.beginPath();
    ctx.moveTo(r, 1);
    ctx.lineTo(canvas.width - r, 1);
    ctx.quadraticCurveTo(canvas.width - 1, 1, canvas.width - 1, r);
    ctx.lineTo(canvas.width - 1, canvas.height - r);
    ctx.quadraticCurveTo(canvas.width - 1, canvas.height - 1, canvas.width - r, canvas.height - 1);
    ctx.lineTo(r, canvas.height - 1);
    ctx.quadraticCurveTo(1, canvas.height - 1, 1, canvas.height - r);
    ctx.lineTo(1, r);
    ctx.quadraticCurveTo(1, 1, r, 1);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    // 左侧可信度色点（体系 A），与右侧红色火焰标记（体系 B）形成两套独立语义
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(34, canvas.height / 2, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 28px "Microsoft YaHei", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 56, canvas.height / 2 + 2);
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const old = faultLabel.material.map;
    faultLabel.material.map = tex;
    faultLabel.material.needsUpdate = true;
    if (old) old.dispose();
    faultLabel.scale.set(5.2, 0.72, 1);
  }

  // ---------------- 交互 ----------------
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let downX = 0;
  let downY = 0;
  let hoverDirty = false;
  let hoverX = 0;
  let hoverY = 0;

  function toPointer(ev) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  }

  function pick(ev) {
    toPointer(ev);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(clickable, false);
    for (const hit of hits) {
      let obj = hit.object;
      while (obj && !obj.userData.deviceId) obj = obj.parent;
      if (obj && obj.userData.deviceId) return obj.userData;
    }
    return null;
  }

  renderer.domElement.addEventListener('pointerdown', (ev) => {
    downX = ev.clientX;
    downY = ev.clientY;
  });

  renderer.domElement.addEventListener('pointerup', (ev) => {
    if (Math.abs(ev.clientX - downX) > 6 || Math.abs(ev.clientY - downY) > 6) return;
    const info = pick(ev);
    if (info && typeof opts.onSelect === 'function') {
      const dev = devices[info.deviceId];
      opts.onSelect({
        id: dev ? dev.group.userData.deviceId : info.deviceId,
        zone: dev ? dev.zone : info.zone,
        type: dev ? dev.type : info.type,
        zone_name: '',
        online: dev ? dev.glow.visible : true,
      });
    }
  });

  renderer.domElement.addEventListener('pointermove', (ev) => {
    hoverX = ev.clientX;
    hoverY = ev.clientY;
    if (!hoverDirty) {
      hoverDirty = true;
      requestAnimationFrame(() => {
        hoverDirty = false;
        const rect = renderer.domElement.getBoundingClientRect();
        pointer.x = ((hoverX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((hoverY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects(clickable, false);
        renderer.domElement.style.cursor = hits.length ? 'pointer' : 'grab';
      });
    }
  });

  // ---------------- 相机预设 ----------------
  const PRESETS = {
    all: { pos: [17, 13, 21], target: [0, 1.6, -2] },
    transformer: { pos: [-14.5, 6.5, 3], target: [-9.2, 1.8, -1.5] },
    cabinet: { pos: [2, 5.4, 2.5], target: [1.6, 1.5, -7] },
    feeder: { pos: [15.5, 9, 16], target: [8.5, 2.2, 5] },
  };

  let tween = null;
  function tweenTo(pos, target) {
    tween = {
      t: 0,
      fromPos: camera.position.clone(),
      toPos: new THREE.Vector3(...pos),
      fromTarget: controls.target.clone(),
      toTarget: new THREE.Vector3(...target),
    };
  }

  function setPreset(name) {
    const p = PRESETS[name] || PRESETS.all;
    tweenTo(p.pos, p.target);
  }

  function reset() {
    setPreset('all');
    setFault(null, false);
    setAlarm(null, false);
    Object.keys(zoneGrades).forEach((z) => setZoneGrade(Number(z), 'idle'));
  }

  function focusZone(zone) {
    const list = Object.values(devices).filter((d) => d.zone === Number(zone));
    if (!list.length) return;
    const c = new THREE.Vector3();
    list.forEach((d) => c.add(d.group.position.clone().add(d.glow.position)));
    c.multiplyScalar(1 / list.length);
    tweenTo([c.x + 8, 7, c.z + 10], [c.x, 1.6, c.z]);
  }

  // ---------------- 状态 ----------------
  // 单一着色入口：颜色只代表“模型对该区段预测的可信度”，不代表故障是否发生
  function paintZone(zone, color) {
    Object.values(devices).forEach((d) => {
      if (d.zone !== zone) return;
      if (d.indicatorMat) {
        d.indicatorMat.color.setHex(color);
        d.indicatorMat.emissive.setHex(color);
      }
      if (d.glow) d.glow.material.color.setHex(color);
      if (d.bodyMat) d.bodyMat.emissive.setHex(color);
    });
    zoneRings.forEach((r) => {
      if (r.userData.zoneRing === zone) r.material.color.setHex(color);
    });
  }

  function setZoneGrade(zone, grade) {
    zone = Number(zone);
    if (!zoneGrades[zone]) return;
    zoneGrades[zone] = grade;
    // 先把所有区段回退到待机色，只点亮当前预测的故障区段，避免旧结果残留
    const idle = GRADE_COLOR.idle;
    Object.keys(zoneGrades).forEach((z) => paintZone(Number(z), idle));
    paintZone(zone, GRADE_COLOR[grade] || idle);
  }

  // 实时仿真：所有区段统一着色（正常态全部绿灯），不触发相机复位
  // 单区段轻度着色入口：只改指示灯/光晕/光环，本体还原原始自发光
  function paintZoneLight(zid, color) {
    Object.values(devices).forEach((d) => {
      if (d.zone !== zid || d.alarm) return;
      if (d.indicatorMat) {
        d.indicatorMat.color.setHex(color);
        d.indicatorMat.emissive.setHex(color);
        d.indicatorMat.emissiveIntensity = 2.2;
      }
      if (d.glow) d.glow.material.color.setHex(color);
      if (d.bodyMat) {
        d.bodyMat.emissive.setHex(d.baseEmissive ?? 0x000000);
        d.bodyMat.emissiveIntensity = d.baseEmissiveIntensity ?? 0.8;
      }
    });
    zoneRings.forEach((r) => {
      if (r.userData.zoneRing === zid) r.material.color.setHex(color);
    });
  }

  // 实时仿真：所有区段统一着色（正常态全部绿灯），不触发相机复位
  function setAllGrade(grade) {
    const color = GRADE_COLOR[grade] || GRADE_COLOR.idle;
    Object.keys(zoneGrades).forEach((z) => {
      zoneGrades[Number(z)] = grade;
    });
    Object.keys(zoneGrades).forEach((z) => paintZoneLight(Number(z), color));
  }

  // 按区段分级批量着色：{1:'red', 2:'yellow', 3:'green', 4:'green'}
  function applyZoneGrades(map) {
    Object.keys(zoneGrades).forEach((z) => {
      const zid = Number(z);
      const g = map[zid] || map[z] || 'green';
      zoneGrades[zid] = g;
      paintZoneLight(zid, GRADE_COLOR[g] || GRADE_COLOR.idle);
    });
  }

  // 设备本体的红色“损坏”描边盒，随报警闪烁
  function makeDamageBox(d) {
    const bb = new THREE.Box3();
    d.group.updateMatrixWorld(true);
    d.group.traverse((o) => { if (o.isMesh) bb.expandByObject(o); });
    if (bb.isEmpty()) return null;
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    bb.getSize(size);
    bb.getCenter(center);
    d.group.worldToLocal(center);
    const geo = new THREE.BoxGeometry(size.x * 1.16, size.y * 1.1, size.z * 1.16);
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: FAULT_COLOR, transparent: true, opacity: 0.9 })
    );
    edges.position.copy(center);
    d.group.add(edges);
    return edges;
  }

  // 故障报警：给该区段每台设备挂红色点光源 + 损坏描边，并在渲染循环里做红灯脉冲；
  // 关闭时移除光源/描边并把设备恢复给 paintZone 管理
  function setAlarm(zone, on) {
    const z = Number(zone);
    Object.values(devices).forEach((d) => {
      const should = !!on && d.zone === z;
      d.alarm = should;
      if (should) {
        if (!d.alarmLight) {
          const l = new THREE.PointLight(FAULT_COLOR, 0, 7.5, 2);
          l.position.copy(d.glow.position).add(new THREE.Vector3(0, 0.5, 0));
          d.group.add(l);
          d.alarmLight = l;
        }
        if (!d.damageBox) d.damageBox = makeDamageBox(d);
      } else if (d.alarmLight || d.damageBox) {
        if (d.alarmLight) {
          d.group.remove(d.alarmLight);
          d.alarmLight.dispose();
          d.alarmLight = null;
        }
        if (d.damageBox) {
          d.group.remove(d.damageBox);
          d.damageBox.geometry.dispose();
          d.damageBox.material.dispose();
          d.damageBox = null;
        }
        if (d.glow) { d.glow.scale.set(1.5, 1.5, 1); d.glow.material.color.setHex(GRADE_COLOR.idle); }
        if (d.bodyMat) {
          d.bodyMat.emissive.setHex(d.baseEmissive ?? 0x000000);
          d.bodyMat.emissiveIntensity = d.baseEmissiveIntensity ?? 0.8;
        }
        if (d.indicatorMat) d.indicatorMat.emissiveIntensity = 2.2;
      }
    });
  }

  // 在“模型预测的故障点”显示标记：
  //   体系 B（故障）：火焰/冲击波/点光源恒为红色，语义“故障在此”，不随可信度变化
  //   体系 A（可信度）：标注框描边 + 左侧色点 + 文字，语义“该预测有多可信”
  //   标记定位到该区段代表设备（优先出线 FDR），并在标签中标出设备名，避免歧义
  function setFault(zone, on, grade, detail) {
    if (!on) {
      faultGroup.visible = false;
      coreLight.intensity = 0;
      clearFlow();
      return;
    }
    zone = Number(zone);
    if (!zoneGrades[zone]) return;
    pMat.color.setHex(FAULT_COLOR);
    shockRing.material.color.setHex(FAULT_COLOR);
    coreLight.color.setHex(FAULT_COLOR);
    beacon.material.color.setHex(FAULT_COLOR);
    const d = Object.values(devices).find((x) => x.zone === zone && x.id.startsWith('FDR'))
      || Object.values(devices).find((x) => x.zone === zone);
    const accent = grade === 'green' ? '#34d399' : grade === 'yellow' ? '#fbbf24' : grade === 'red' ? '#f87171' : '#22d3ee';
    const confText = grade === 'green'
      ? '可信度高，可采用'
      : grade === 'yellow'
        ? '可信度中，须人工复核'
        : '可信度低，拦截，勿据此操作';
    const label = detail && detail.pred
      ? `${d ? d.id : '预测故障点'} · ${detail.pred} 故障 · 概率 ${Math.round((detail.prob || 0) * 100)}%`
      : `${d ? d.id : '预测故障点'} · ${confText}`;
    setFaultLabel(label, accent);
    if (d) {
      faultGroup.position.set(d.group.position.x, 0, d.group.position.z);
      // 故障点高度对齐设备本体，让火焰/光柱从设备处升起
      faultGroup.position.y = d.type === '变压器' ? 0.4 : d.type === '开关柜' ? 0.1 : 0;
    }
    faultGroup.visible = true;
    coreLight.intensity = 6;
    buildFlow(zone);
  }

  // ---------------- 渲染循环 ----------------
  const clock = new THREE.Clock();
  let elapsed = 0;

  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.05);
    elapsed += dt;

    if (tween) {
      tween.t = Math.min(1, tween.t + dt * 2.2);
      const e = 1 - Math.pow(1 - tween.t, 3);
      camera.position.lerpVectors(tween.fromPos, tween.toPos, e);
      controls.target.lerpVectors(tween.fromTarget, tween.toTarget, e);
      if (tween.t >= 1) tween = null;
    }

    Object.keys(zoneGrades).forEach((z, idx) => {
      const g = zoneGrades[z];
      if (g === 'yellow') {
        const k = 0.75 + 0.35 * Math.sin(elapsed * 2.4 + idx);
        Object.values(devices).forEach((d) => {
          if (d.zone === Number(z) && d.indicatorMat) d.indicatorMat.emissiveIntensity = 1.2 + k;
        });
      } else if (g === 'red') {
        const k = 0.9 + 0.7 * Math.abs(Math.sin(elapsed * 4.5 + idx));
        Object.values(devices).forEach((d) => {
          if (d.zone === Number(z) && d.indicatorMat) d.indicatorMat.emissiveIntensity = 1.2 + k;
        });
      }
    });

    // 故障设备：强制红色 + 脉冲；强度控制在不易被 ACES 压成白色的区间
    Object.values(devices).forEach((d) => {
      if (!d.alarm) return;
      const k = 0.5 + 0.5 * Math.sin(elapsed * 9 + d.zone * 1.7);
      if (d.indicatorMat) {
        d.indicatorMat.color.setHex(FAULT_COLOR);
        d.indicatorMat.emissive.setHex(FAULT_COLOR);
        d.indicatorMat.emissiveIntensity = 1.4 + 1.1 * k;
      }
      if (d.bodyMat) {
        d.bodyMat.emissive.setHex(FAULT_COLOR);
        d.bodyMat.emissiveIntensity = 0.35 + 0.55 * k;
      }
      if (d.glow) {
        d.glow.material.color.setHex(FAULT_COLOR);
        d.glow.scale.setScalar(1.7 + 0.7 * k);
      }
      if (d.alarmLight) d.alarmLight.intensity = 1.8 + 3.2 * k;
      if (d.damageBox) d.damageBox.material.opacity = 0.4 + 0.6 * k;
    });

    zoneRings.forEach((r) => {
      const g = zoneGrades[r.userData.zoneRing];
      r.material.opacity = g && g !== 'idle' ? 0.28 + 0.16 * Math.sin(elapsed * 2 + r.userData.zoneRing) : 0.16;
    });

    // 故障电流路径：流光沿折线从电源流向故障点
    if (flowGroup.visible && flowCurve) {
      flowDots.forEach((dot) => {
        dot.userData.t = (dot.userData.t + dt * 0.4) % 1;
        dot.position.copy(flowCurve.getPointAt(dot.userData.t));
        dot.material.opacity = 0.4 + 0.6 * Math.sin(dot.userData.t * Math.PI);
      });
    }

    if (faultGroup.visible) {
      const pos = pGeo.attributes.position;
      for (let i = 0; i < COUNT; i++) {
        pVel[i].y -= dt * 0.4;
        pos.array[i * 3] += pVel[i].x * dt;
        pos.array[i * 3 + 1] += pVel[i].y * dt * 1.4;
        pos.array[i * 3 + 2] += pVel[i].z * dt;
        if (pos.array[i * 3 + 1] > 3.2 || pos.array[i * 3 + 1] < 0) {
          pos.array[i * 3] = (Math.random() - 0.5) * 0.9;
          pos.array[i * 3 + 1] = 0.1;
          pos.array[i * 3 + 2] = (Math.random() - 0.5) * 0.9;
          pVel[i].y = 0.6 + Math.random() * 1.0;
        }
      }
      pos.needsUpdate = true;
      const s = 1 + ((elapsed * 1.4) % 1) * 2.2;
      shockRing.scale.set(s, s, s);
      shockRing.material.opacity = Math.max(0, 0.85 - ((elapsed * 1.4) % 1) * 0.85);
      coreLight.intensity = 4 + Math.sin(elapsed * 12) * 1.8;
      pMat.opacity = 0.65 + Math.sin(elapsed * 9) * 0.25;
      beacon.material.opacity = 0.16 + 0.24 * Math.abs(Math.sin(elapsed * 2.6));
    }

    controls.update();
    // 三维视图不可见时不渲染，避免后台空转占 CPU
    if (container.offsetParent !== null) renderer.render(scene, camera);
  }
  animate();

  // ---------------- 尺寸自适应 ----------------
  const ro = new ResizeObserver(() => {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  });
  ro.observe(container);

  setPreset('all');

  return {
    setZoneGrade,
    setAllGrade,
    applyZoneGrades,
    setFault,
    setAlarm,
    updateTelemetry,
    focusZone,
    setPreset,
    reset,
    dispose() {
      ro.disconnect();
      renderer.dispose();
      if (renderer.domElement.parentNode) {
        renderer.domElement.parentNode.removeChild(renderer.domElement);
      }
    },
  };
}
