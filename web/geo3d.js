import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';

// 世界尺寸（与卫星图 16:9 比例一致）
const W = 160;
const H = 90;
const SEA_LEVEL = 0.05;
const CROP_V = 0.08; // 裁掉底图底部 8%（去除水印）

const GRADE = {
  green: 0x34d399,
  yellow: 0xf59e0b,
  red: 0xef4444,
  idle: 0x22d3ee,
};

const ZONE_META = {
  1: { name: '城区主干', node: [-50, 8] },
  2: { name: '工业园区', node: [-22, 5] },
  3: { name: '沿海支线', node: [10, -1] },
  4: { name: '山区末端', node: [38, 24] },
};
const SUBSTATION = [-62, 12];

function lerp(a, b, t) { return a + (b - a) * t; }

function makeSprite() {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 208;
  const ctx = canvas.getContext('2d');
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(17, 6.9, 1);
  sprite.renderOrder = 20;
  return { sprite, canvas, ctx, tex, key: '' };
}

function drawCard(ui, data) {
  const { ctx, canvas } = ui;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const accent = data.fault ? '#ef4444' : data.affected ? '#f59e0b' : '#34d399';
  const r = 18;
  ctx.beginPath();
  ctx.moveTo(r, 0);
  ctx.lineTo(w - r, 0);
  ctx.quadraticCurveTo(w, 0, w, r);
  ctx.lineTo(w, h - r);
  ctx.quadraticCurveTo(w, h, w - r, h);
  ctx.lineTo(r, h);
  ctx.quadraticCurveTo(0, h, 0, h - r);
  ctx.lineTo(0, r);
  ctx.quadraticCurveTo(0, 0, r, 0);
  ctx.closePath();
  ctx.fillStyle = 'rgba(8,14,19,0.84)';
  ctx.fill();
  ctx.strokeStyle = accent;
  ctx.lineWidth = 3;
  ctx.stroke();

  ctx.fillStyle = accent;
  ctx.fillRect(14, 20, 7, 44);

  ctx.font = '600 30px system-ui, "Microsoft YaHei", sans-serif';
  ctx.fillStyle = '#e7eef2';
  ctx.fillText(`${data.id} 号 · ${data.name}`, 34, 44);

  ctx.font = '500 25px ui-monospace, Consolas, monospace';
  ctx.fillStyle = '#a9c3cf';
  const v = data.mag || [];
  const txt = v.length >= 3
    ? `A ${v[0].toFixed(1)}  B ${v[1].toFixed(1)}  C ${v[2].toFixed(1)} V`
    : 'A —    B —    C —';
  ctx.fillText(txt, 34, 84);

  ctx.font = '500 23px system-ui, "Microsoft YaHei", sans-serif';
  ctx.fillStyle = accent;
  ctx.fillText(data.status, 34, 124);

  if (data.fault && data.pred) {
    ctx.font = '500 22px ui-monospace, Consolas, monospace';
    ctx.fillStyle = '#fca5a5';
    ctx.fillText(`${data.pred} · ${Math.round((data.prob || 0) * 100)}%`, 34, 160);
  } else if (data.affected) {
    ctx.font = '500 22px ui-monospace, Consolas, monospace';
    ctx.fillStyle = '#fbbf24';
    ctx.fillText(`电压跌落 ${Math.round((Number(data.drop) || 0) * 100)}%`, 34, 160);
  } else if (data.meas) {
    ctx.font = '500 22px system-ui, "Microsoft YaHei", sans-serif';
    ctx.fillStyle = '#5eead4';
    ctx.fillText('量测点', 34, 160);
  }
  ui.tex.needsUpdate = true;
}

export function createGeoScene(container) {
  const width = container.clientWidth || 1000;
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
  renderer.toneMappingExposure = 1.1;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x05090d);
  scene.fog = new THREE.Fog(0x05090d, 150, 300);

  const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 600);
  camera.position.set(0, 104, 104);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 2, 0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 40;
  controls.maxDistance = 210;
  controls.maxPolarAngle = Math.PI * 0.47;
  controls.update();

  scene.add(new THREE.HemisphereLight(0x9fd8ff, 0x0a1418, 0.95));
  scene.add(new THREE.AmbientLight(0x2c4150, 0.62));
  const sun = new THREE.DirectionalLight(0xe8f0fa, 1.6);
  sun.position.set(-60, 90, 40);
  scene.add(sun);
  const rim = new THREE.DirectionalLight(0x2dd4bf, 0.45);
  rim.position.set(70, 40, -60);
  scene.add(rim);

  // ---------------- 地形与卫星底图 ----------------
  const terrainGroup = new THREE.Group();
  scene.add(terrainGroup);

  let heightMap = null;
  let hmW = 0;
  let hmH = 0;

  // 与纹理裁剪保持一致的采样：v' = CROP_V + v*(1-CROP_V)
  function sampleHeight(u, v) {
    if (!heightMap) return 0.4;
    const vt = CROP_V + v * (1 - CROP_V);
    const fx = Math.min(hmW - 1.001, Math.max(0, u * (hmW - 1)));
    const fy = Math.min(hmH - 1.001, Math.max(0, (1 - vt) * (hmH - 1)));
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const tx = fx - x0;
    const ty = fy - y0;
    const i = y0 * hmW + x0;
    const a = heightMap[i];
    const b = heightMap[i + 1] || a;
    const c = heightMap[i + hmW] || a;
    const d = heightMap[i + hmW + 1] || c;
    return lerp(lerp(a, b, tx), lerp(c, d, tx), ty);
  }

  function groundY(x, z) {
    return sampleHeight(x / W + 0.5, 0.5 - z / H);
  }

  function buildHeightMap(img) {
    hmW = 256;
    hmH = 144;
    const cv = document.createElement('canvas');
    cv.width = hmW;
    cv.height = hmH;
    const cx = cv.getContext('2d', { willReadFrequently: true });
    cx.drawImage(img, 0, 0, hmW, hmH);
    const px = cx.getImageData(0, 0, hmW, hmH).data;
    let hm = new Float32Array(hmW * hmH);
    for (let i = 0; i < hmW * hmH; i++) {
      const r = px[i * 4] / 255;
      const g = px[i * 4 + 1] / 255;
      const b = px[i * 4 + 2] / 255;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const green = g - (r + b) / 2;
      if (b > r + 0.06 && b > g + 0.03) {
        hm[i] = -1.4; // 海面
      } else {
        hm[i] = Math.max(0, 0.58 - lum) * 17 * (0.3 + Math.max(0, green) * 3.4) + 0.35;
      }
    }
    // 两次盒式模糊，避免阶梯感
    for (let pass = 0; pass < 2; pass++) {
      const out = new Float32Array(hmW * hmH);
      for (let y = 0; y < hmH; y++) {
        for (let x = 0; x < hmW; x++) {
          let s = 0;
          let n = 0;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx;
              const yy = y + dy;
              if (xx < 0 || yy < 0 || xx >= hmW || yy >= hmH) continue;
              s += hm[yy * hmW + xx];
              n++;
            }
          }
          out[y * hmW + x] = s / n;
        }
      }
      hm = out;
    }
    heightMap = hm;
  }

  function buildTerrain(tex) {
    const segX = 200;
    const segZ = 112;
    const geo = new THREE.PlaneGeometry(W, H, segX, segZ);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      pos.setY(i, groundY(x, z));
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();

    const mat = new THREE.MeshStandardMaterial({
      map: tex || null,
      color: tex ? 0xffffff : 0x2f4a3c,
      roughness: 0.94,
      metalness: 0.03,
    });
    const mesh = new THREE.Mesh(geo, mat);
    terrainGroup.add(mesh);
  }

  // 海平面（只在水面以下露出来）
  const water = new THREE.Mesh(
    new THREE.PlaneGeometry(W, H),
    new THREE.MeshStandardMaterial({
      color: 0x0a2f42,
      roughness: 0.22,
      metalness: 0.35,
      transparent: true,
      opacity: 0.9,
    })
  );
  water.rotation.x = -Math.PI / 2;
  water.position.y = SEA_LEVEL;
  scene.add(water);

  // ---------------- 雷暴天气叠加层 ----------------
  // 只做雷暴：细雨、偶发落雷、区段落雷风险环。整体透明度很低，不遮挡区段看板。
  const weatherGroup = new THREE.Group();
  scene.add(weatherGroup);
  const stormRings = [];
  const thunderDays = {};

  function riskTone(days) {
    return days >= 48 ? 0x60a5fa : days >= 40 ? 0x38bdf8 : 0x22d3ee;
  }

  // 雨丝：细线段，透明度很低，只在视觉上“润”一层
  const RAIN_N = 420;
  const rainGeo = new THREE.BufferGeometry();
  const rainPos = new Float32Array(RAIN_N * 6);
  const rainVel = new Float32Array(RAIN_N);
  const rainLen = new Float32Array(RAIN_N);
  for (let i = 0; i < RAIN_N; i++) {
    const x = (Math.random() - 0.5) * W;
    const z = (Math.random() - 0.5) * H;
    const y = Math.random() * 70;
    const len = 1.1 + Math.random() * 1.4;
    rainLen[i] = len;
    rainVel[i] = 40 + Math.random() * 26;
    rainPos[i * 6] = x;
    rainPos[i * 6 + 1] = y;
    rainPos[i * 6 + 2] = z;
    rainPos[i * 6 + 3] = x + 0.3;
    rainPos[i * 6 + 4] = y - len;
    rainPos[i * 6 + 5] = z;
  }
  rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPos, 3));
  const rain = new THREE.LineSegments(
    rainGeo,
    new THREE.LineBasicMaterial({
      color: 0x9fd8ff, transparent: true, opacity: 0.13,
      blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  rain.frustumCulled = false;
  scene.add(rain);

  let bolt = null;
  let boltLife = 0;
  let nextStrike = 5;
  const boltLight = new THREE.PointLight(0xcfeaff, 0, 140, 2);
  scene.add(boltLight);

  function strikeBolt() {
    const ids = Object.keys(nodes);
    if (!ids.length) return;
    // 按年雷暴日加权，雷暴多的区段更容易落雷
    const weights = ids.map((k) => thunderDays[k] || 40);
    const total = weights.reduce((a, b) => a + b, 0);
    let r = Math.random() * total;
    let pick = ids[0];
    for (let i = 0; i < ids.length; i++) {
      r -= weights[i];
      if (r <= 0) { pick = ids[i]; break; }
    }
    const node = nodes[pick];
    if (!node) return;
    const bx = node.pos.x + (Math.random() - 0.5) * 12;
    const bz = node.pos.z + (Math.random() - 0.5) * 12;
    const yb = groundY(bx, bz) + 3;
    const yt = groundY(bx, bz) + 58;
    const pts = [];
    for (let i = 0; i <= 9; i++) {
      const t = i / 9;
      pts.push(new THREE.Vector3(
        bx + (Math.random() - 0.5) * 3.4 * (1 - t),
        yb + (yt - yb) * t,
        bz + (Math.random() - 0.5) * 3.4 * (1 - t)
      ));
    }
    if (bolt) {
      scene.remove(bolt);
      bolt.geometry.dispose();
      bolt.material.dispose();
    }
    bolt = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({
        color: 0xd9f1ff, transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      })
    );
    bolt.renderOrder = 12;
    scene.add(bolt);
    boltLight.position.set(bx, yb + 26, bz);
    boltLife = 0.36;
  }

  // 区段落雷风险环：半径与亮度随年雷暴日缓慢变化，叠在设备环外侧
  function buildStormRings() {
    while (weatherGroup.children.length) {
      const c = weatherGroup.children.pop();
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }
    stormRings.length = 0;
    [1, 2, 3, 4].forEach((z) => {
      const node = nodes[z];
      if (!node) return;
      const days = thunderDays[z] || 40;
      const k = Math.min(1, Math.max(0, (days - 30) / 24));
      const inner = 7.5 + k * 3.5;
      const base = 0.09 + k * 0.07;
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(inner, inner + 1.1, 56),
        new THREE.MeshBasicMaterial({
          color: riskTone(days), transparent: true, opacity: base,
          side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
        })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(node.pos.x, groundY(node.pos.x, node.pos.z) + 0.45, node.pos.z);
      weatherGroup.add(ring);
      stormRings.push({ ring, base, phase: Math.random() * Math.PI * 2 });
    });
  }

  // 场景左上角小角标，说明当前叠加的是雷暴层
  const weatherBadge = document.createElement('div');
  weatherBadge.className = 'geo-weather';
  weatherBadge.textContent = '雷暴天气 · 落雷风险叠加';
  container.appendChild(weatherBadge);

  function updateWeatherBadge(zones) {
    let top = null;
    (zones || []).forEach((z) => {
      const d = Number(z.env && z.env.thunder_days) || 0;
      if (!top || d > top.days) top = { days: d, name: z.name };
    });
    weatherBadge.textContent = top
      ? `雷暴天气 · 年雷暴日 ${top.days} 天 · ${top.name}风险最高`
      : '雷暴天气 · 落雷风险叠加';
  }

  fetch('/api/topology', { cache: 'no-store' })
    .then((r) => r.json())
    .then((d) => {
      (d.zones || []).forEach((z) => { thunderDays[z.id] = Number(z.env && z.env.thunder_days) || 40; });
      buildStormRings();
      updateWeatherBadge(d.zones);
    })
    .catch(() => { /* 拿不到环境数据就保持默认权重 */ });

  // ---------------- 电网设备与线路 ----------------
  const gridGroup = new THREE.Group();
  scene.add(gridGroup);

  const nodes = {};
  const labels = {};
  const ringMats = {};

  const lineMat = new THREE.MeshStandardMaterial({
    color: 0x2dd4bf,
    emissive: 0x0d6b63,
    emissiveIntensity: 0.9,
    metalness: 0.4,
    roughness: 0.5,
  });

  function addPylon(id, x, z, zone) {
    const y = groundY(x, z);
    const g = new THREE.Group();
    g.position.set(x, y, z);
    const steel = new THREE.MeshStandardMaterial({ color: 0x8aa3b0, metalness: 0.85, roughness: 0.35 });
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.62, 9, 8), steel);
    pole.position.y = 4.5;
    g.add(pole);
    [6.2, 7.6].forEach((h, i) => {
      const arm = new THREE.Mesh(new THREE.BoxGeometry(7 - i * 1.6, 0.24, 0.24), steel);
      arm.position.y = h;
      g.add(arm);
    });
    const lamp = new THREE.Mesh(
      new THREE.SphereGeometry(0.5, 12, 12),
      new THREE.MeshStandardMaterial({ color: GRADE.green, emissive: GRADE.green, emissiveIntensity: 2 }),
    );
    lamp.position.y = 9.2;
    g.add(lamp);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(5.0, 6.0, 48),
      new THREE.MeshBasicMaterial({
        color: GRADE.green, transparent: true, opacity: 0.5,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
      })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.35;
    g.add(ring);

    gridGroup.add(g);
    nodes[zone] = { id, group: g, lamp, ring, pos: new THREE.Vector3(x, y, z) };
    ringMats[zone] = ring.material;

    const ui = makeSprite();
    ui.sprite.position.set(x, y + 13.5, z);
    gridGroup.add(ui.sprite);
    labels[zone] = ui;
  }

  // 变电站
  function addSubstation() {
    const [x, z] = SUBSTATION;
    const y = groundY(x, z);
    const g = new THREE.Group();
    g.position.set(x, y, z);
    const base = new THREE.Mesh(
      new THREE.BoxGeometry(11, 2.2, 8),
      new THREE.MeshStandardMaterial({ color: 0x2a3b45, metalness: 0.5, roughness: 0.7 })
    );
    base.position.y = 1.1;
    g.add(base);
    const hall = new THREE.Mesh(
      new THREE.BoxGeometry(7, 3.4, 5),
      new THREE.MeshStandardMaterial({ color: 0x3d5560, metalness: 0.6, roughness: 0.5 })
    );
    hall.position.y = 3.9;
    g.add(hall);
    const bus = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.16, 9, 8),
      new THREE.MeshStandardMaterial({ color: 0xb9c6cc, metalness: 0.8, roughness: 0.3 })
    );
    bus.rotation.z = Math.PI / 2;
    bus.position.y = 6.4;
    g.add(bus);
    gridGroup.add(g);
    return new THREE.Vector3(x, y + 2, z);
  }

  const subPoint = addSubstation();
  const chain = [subPoint];
  [1, 2, 3, 4].forEach((z) => {
    const [x, zz] = ZONE_META[z].node;
    addPylon(z, x, zz, z);
    chain.push(nodes[z].pos.clone());
  });

  // 主干线路：沿地形起伏的管状导线
  function addLine(a, b) {
    const pts = [];
    const n = 26;
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      const x = lerp(a.x, b.x, t);
      const z = lerp(a.z, b.z, t);
      pts.push(new THREE.Vector3(x, groundY(x, z) + 1.6, z));
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    gridGroup.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 40, 0.28, 6, false), lineMat));
  }
  for (let i = 0; i < chain.length - 1; i++) addLine(chain[i], chain[i + 1]);

  // ---------------- 故障标记与电流路径 ----------------
  const faultGroup = new THREE.Group();
  faultGroup.visible = false;
  scene.add(faultGroup);

  const faultCore = new THREE.Mesh(
    new THREE.SphereGeometry(1.3, 18, 18),
    new THREE.MeshStandardMaterial({ color: GRADE.red, emissive: GRADE.red, emissiveIntensity: 3 })
  );
  faultGroup.add(faultCore);

  const faultHalo = new THREE.Mesh(
    new THREE.RingGeometry(3.4, 4.2, 48),
    new THREE.MeshBasicMaterial({
      color: GRADE.red, transparent: true, opacity: 0.85,
      side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  faultHalo.rotation.x = -Math.PI / 2;
  faultGroup.add(faultHalo);

  const faultLight = new THREE.PointLight(GRADE.red, 0, 60, 2);
  faultGroup.add(faultLight);

  const flowGroup = new THREE.Group();
  flowGroup.visible = false;
  // 路径点已是世界坐标，必须挂在 scene 上；若挂在 faultGroup 下会被故障点偏移再次位移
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
    const route = chain.slice(0, zone + 1);
    if (route.length < 2) return;
    // 沿每段采样地形高程，让电流路径与静态线路一样贴地，避免穿山、入海
    const pts = [];
    const perSeg = 12;
    for (let s = 0; s < route.length - 1; s++) {
      const a = route[s];
      const b = route[s + 1];
      for (let i = 0; i < perSeg; i++) {
        const t = i / perSeg;
        const x = lerp(a.x, b.x, t);
        const z = lerp(a.z, b.z, t);
        pts.push(new THREE.Vector3(x, groundY(x, z) + 2.4, z));
      }
    }
    const end = route[route.length - 1];
    pts.push(new THREE.Vector3(end.x, groundY(end.x, end.z) + 2.4, end.z));
    flowCurve = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.2);
    flowGroup.add(new THREE.Mesh(
      new THREE.TubeGeometry(flowCurve, 160, 0.34, 8, false),
      new THREE.MeshBasicMaterial({
        color: 0xff5a3c, transparent: true, opacity: 0.5,
        blending: THREE.AdditiveBlending, depthWrite: false,
      })
    ));
    for (let i = 0; i < 14; i++) {
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.62, 10, 10),
        new THREE.MeshBasicMaterial({
          color: 0xffd0b8, transparent: true, opacity: 1,
          blending: THREE.AdditiveBlending, depthWrite: false,
        })
      );
      dot.userData.t = i / 14;
      dot.position.copy(flowCurve.getPointAt(dot.userData.t));
      flowGroup.add(dot);
      flowDots.push(dot);
    }
    flowGroup.visible = true;
  }

  // ---------------- 状态同步 ----------------
  let state = { alarm: false, infer: {}, zones: {}, mag: [], measloc: 0 };
  let lastFaultZone = null;

  function setState(payload) {
    state = {
      alarm: !!payload.alarm,
      infer: payload.infer || {},
      zones: payload.zones || {},
      mag: payload.mag || [],
      measloc: Number(payload.measloc) || 0,
    };
    const inf = state.infer;
    const faultZone = state.alarm && inf.is_fault ? Number(inf.zone) : null;

    [1, 2, 3, 4].forEach((z) => {
      const node = nodes[z];
      const ui = labels[z];
      if (!node || !ui) return;
      const zi = state.zones[z] || state.zones[String(z)] || {};
      const mag = zi.mag || state.mag || [];
      const isFault = faultZone === z;
      const affected = !isFault && !!zi.affected;
      const color = isFault ? GRADE.red : affected ? GRADE.yellow : GRADE.green;
      node.lamp.material.color.setHex(color);
      node.lamp.material.emissive.setHex(color);
      node.lamp.material.emissiveIntensity = isFault ? 3.2 : affected ? 2.4 : 1.8;
      ringMats[z].color.setHex(color);
      ringMats[z].opacity = isFault ? 0.85 : affected ? 0.7 : 0.42;

      const data = {
        id: z,
        name: ZONE_META[z].name,
        mag,
        fault: isFault,
        affected,
        drop: Number(zi.drop) || 0,
        pred: isFault ? (inf.pred || '故障') : '',
        prob: Number(inf.fault_prob) || 0,
        meas: z === state.measloc,
        status: isFault ? '故障区段' : affected ? '受故障影响' : '运行正常',
      };
      const key = `${data.fault}|${data.affected}|${Math.round(data.drop * 100)}|${data.meas}|` +
        mag.map((q) => Math.round(Number(q) * 10)).join(',');
      if (key !== ui.key) {
        ui.key = key;
        drawCard(ui, data);
      }
    });

    if (faultZone) {
      const node = nodes[faultZone];
      faultGroup.visible = true;
      faultGroup.position.set(node.pos.x, node.pos.y, node.pos.z);
      faultHalo.position.y = 0.5;
      faultLight.intensity = 8;
      if (lastFaultZone !== faultZone) buildFlow(faultZone);
      lastFaultZone = faultZone;
    } else {
      faultGroup.visible = false;
      lastFaultZone = null;
      clearFlow();
    }
  }

  function focusZone(zone) {
    const node = nodes[Number(zone)];
    if (!node) return;
    controls.target.set(node.pos.x, node.pos.y + 2, node.pos.z);
  }

  // ---------------- 渲染循环 ----------------
  const clock = new THREE.Clock();
  let elapsed = 0;
  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.05);
    elapsed += dt;

    if (faultGroup.visible) {
      const s = 1 + ((elapsed * 1.1) % 1) * 2.6;
      faultHalo.scale.set(s, s, s);
      faultHalo.material.opacity = Math.max(0, 0.9 - ((elapsed * 1.1) % 1) * 0.9);
      faultCore.scale.setScalar(0.9 + 0.16 * Math.sin(elapsed * 7));
      faultLight.intensity = 7 + Math.sin(elapsed * 10) * 3;
      if (flowCurve) {
        flowDots.forEach((dot) => {
          dot.userData.t = (dot.userData.t + dt * 0.34) % 1;
          dot.position.copy(flowCurve.getPointAt(dot.userData.t));
          dot.material.opacity = 0.35 + 0.65 * Math.sin(dot.userData.t * Math.PI);
        });
      }
    }

    [1, 2, 3, 4].forEach((z) => {
      if (ringMats[z]) ringMats[z].opacity = 0.34 + 0.12 * Math.sin(elapsed * 1.8 + z);
    });

    // 雷暴：雨丝下落（循环）、落雷短促闪烁、风险环缓慢呼吸
    const rp = rainGeo.attributes.position;
    for (let i = 0; i < RAIN_N; i++) {
      let y = rp.getY(i * 2) - rainVel[i] * dt;
      if (y < -1) y = 66 + Math.random() * 10;
      rp.setY(i * 2, y);
      rp.setY(i * 2 + 1, y - rainLen[i]);
    }
    rp.needsUpdate = true;

    nextStrike -= dt;
    if (nextStrike <= 0) {
      strikeBolt();
      nextStrike = 6 + Math.random() * 7;
    }
    if (boltLife > 0) {
      boltLife -= dt;
      const k = Math.max(0, boltLife / 0.36);
      const flick = Math.sin(elapsed * 78) > 0 ? 1 : 0.3;
      if (bolt) bolt.material.opacity = 0.8 * k * flick;
      boltLight.intensity = 16 * k * flick;
      if (boltLife <= 0) {
        if (bolt) {
          scene.remove(bolt);
          bolt.geometry.dispose();
          bolt.material.dispose();
          bolt = null;
        }
        boltLight.intensity = 0;
      }
    }

    stormRings.forEach((s, i) => {
      s.ring.material.opacity = s.base * (0.75 + 0.25 * Math.sin(elapsed * 1.2 + s.phase));
      const sc = 1 + 0.02 * Math.sin(elapsed * 0.9 + i);
      s.ring.scale.set(sc, sc, sc);
    });

    controls.update();
    if (container.offsetParent !== null) renderer.render(scene, camera);
  }
  animate();

  // ---------------- 加载卫星底图 ----------------
  const loading = container.querySelector('.scene-loading');
  const loader = new THREE.TextureLoader();
  loader.load(
    './assets/terrain_satellite.jpg',
    (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.repeat.set(1, 1 - CROP_V);
      tex.offset.set(0, CROP_V);
      tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
      buildHeightMap(tex.image);
      buildTerrain(tex);
      // 地形高度确定后重新摆放设备
      scene.remove(gridGroup);
      if (loading) loading.remove();
      rebuildGrid();
    },
    undefined,
    () => {
      buildTerrain(null);
      if (loading) loading.remove();
      rebuildGrid();
    }
  );

  // 地形异步生成完成后，按真实高程重建一次电网
  function rebuildGrid() {
    gridGroup.clear();
    Object.keys(nodes).forEach((k) => delete nodes[k]);
    Object.keys(labels).forEach((k) => delete labels[k]);
    chain.length = 0;
    const sub = addSubstation();
    chain.push(sub);
    [1, 2, 3, 4].forEach((z) => {
      const [x, zz] = ZONE_META[z].node;
      addPylon(z, x, zz, z);
      chain.push(nodes[z].pos.clone());
    });
    for (let i = 0; i < chain.length - 1; i++) addLine(chain[i], chain[i + 1]);
    scene.add(gridGroup);
    lastFaultZone = null;
    buildStormRings();
    setState(state);
  }

  const ro = new ResizeObserver(() => {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  });
  ro.observe(container);

  return {
    setState,
    focusZone,
    reset() {
      faultGroup.visible = false;
      clearFlow();
      lastFaultZone = null;
    },
    dispose() {
      ro.disconnect();
      if (weatherBadge.parentNode) weatherBadge.parentNode.removeChild(weatherBadge);
      renderer.dispose();
      if (renderer.domElement.parentNode) renderer.domElement.parentNode.removeChild(renderer.domElement);
    },
  };
}
