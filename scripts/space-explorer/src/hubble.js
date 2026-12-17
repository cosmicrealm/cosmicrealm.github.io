import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import glb from '../media/hubble.glb';

export const HUBBLE_PARTS = {
  door: {title: '镜头盖', color: '#dbe6ef', text: '盖板关闭时保护镜筒内的光学表面。哈勃展开工作时，光线从盖板后方的入光口进入。'},
  tube: {title: '前镜筒', color: '#9cbbd5', text: '前镜筒支撑和保护光学组件。铝化保温层稳定温度，筒内遮光结构减少杂散光。'},
  secondary: {title: '次镜与支架', color: '#c2c6ea', internal: true, text: '约 0.3 米宽的凸面次镜把主镜汇聚的光反射回中央开孔，送往仪器。支架和内部构造按 NASA 剖面图重建。'},
  primary: {title: '2.4 米主镜', color: '#83d1ef', internal: true, text: '凹面主镜收集微弱星光并将其反射到次镜。返回的光束从中央开孔通过。镜面和支座为教学模型。'},
  science: {title: '科学仪器舱', color: '#f0bf83', internal: true, text: '主镜后方的仪器接收光束，相机拍摄影像，光谱仪分析光的波长组成。设备布局为教学示意。'},
  aft: {title: '后舱外壳', color: '#b5bcd7', text: '后舱包围仪器和部分支持设备。太空维修任务曾打开外壳舱门，更换相机和其他模块。'},
  frame: {title: '支撑与服务舱', color: '#adb5bd', text: '支撑结构维持镜面对准，服务系统提供电源、姿态控制和热管理。拆开外壳可看到示意支架。'},
  solar: {title: '两片太阳翼', color: '#e6be67', text: '两侧太阳翼为哈勃供电，也给电池充电。进入地球阴影时，望远镜便使用电池供电。'},
  antenna: {title: '高增益天线', color: '#84d5ce', text: '高增益天线借助跟踪和数据中继卫星向地面传回观测数据。拆解展示前部收拢的圆形天线和支臂。'},
};

const offsets = {
  door: [-.15, 1.65, .5], tube: [2.9, .7, -1.65],
  secondary: [-1.05, .65, .3], primary: [-2.25, .85, 1.1],
  science: [-2.3, -1.6, .9], aft: [2.9, -1.25, -1.65], frame: [0, 0, 0],
  solarLeft: [-2.25, -.7, .15], solarRight: [2.25, -.7, .15],
  antenna: [-.55, .45, 2.4],
};
const partId = (key) => key.replace(/Left$|Right$/, '');

function sectionFor({min, max}) {
  if (min.y > 258.4) return 'door';
  if (min.y > -33 && max.y < -21 && (min.x < -150 || max.x > 150)) {
    return min.x < -150 ? 'solarLeft' : 'solarRight';
  }
  const frontDish = min.y > 119 && max.y < 174 && min.z > 62 && max.z < 75 && min.x > -27 && max.x < 28;
  const frontBoom = min.y < -32 && max.y > 145 && max.y < 149 && min.z > 60 && max.z < 64;
  if (frontDish || frontBoom) return 'antenna';
  if (max.y < -95.3) return 'aft';
  if (min.y >= -46) return 'tube';
  return 'frame';
}

// The DigitalSpace mesh is partitioned into connected components across UV and
// material seams. Section thresholds refer to the author's unscaled coordinates.
function partitionExterior(scene) {
  const sources = [];
  const parents = [];
  const welded = new Map();
  const verts = new T.Vector3();
  const bounds = new T.Box3().setFromObject(scene);
  const scale = 13.2 / bounds.getSize(new T.Vector3()).y;
  const center = bounds.getCenter(new T.Vector3());
  const normalizing = new T.Matrix4().makeTranslation(...center.negate().toArray());
  normalizing.premultiply(new T.Matrix4().makeScale(scale, scale, scale));

  function find(id) {
    while (parents[id] !== id) {
      parents[id] = parents[parents[id]];
      id = parents[id];
    }
    return id;
  }

  function join(a, b) {
    parents[find(a)] = find(b);
  }

  scene.traverse((mesh) => {
    if (!mesh.isMesh) return;
    const geometry = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
    const position = geometry.getAttribute('position');
    const indices = geometry.index?.array ?? Array.from({length: position.count}, (_, i) => i);
    const base = parents.length;
    for (let i = 0; i < position.count; i++) {
      const id = base + i;
      parents.push(id);
      verts.fromBufferAttribute(position, i);
      const key = [verts.x, verts.y, verts.z].map((n) => Math.round(n / .03)).join('/');
      if (welded.has(key)) join(id, welded.get(key));
      else welded.set(key, id);
    }
    for (let i = 0; i < indices.length; i += 3) {
      join(base + indices[i], base + indices[i + 1]);
      join(base + indices[i], base + indices[i + 2]);
    }
    sources.push({geometry, indices, base, material: mesh.material});
  });

  const connected = new Map();
  for (const {geometry, base} of sources) {
    const position = geometry.getAttribute('position');
    for (let i = 0; i < position.count; i++) {
      const id = find(base + i);
      if (!connected.has(id)) connected.set(id, new T.Box3());
      connected.get(id).expandByPoint(verts.fromBufferAttribute(position, i));
    }
  }

  return sources.flatMap(({geometry, base, material, indices}) => {
    geometry.applyMatrix4(normalizing);
    const position = geometry.getAttribute('position');
    const sections = new Map();
    for (let i = 0; i < indices.length; i += 3) {
      const key = sectionFor(connected.get(find(base + indices[i])));
      if (!sections.has(key)) sections.set(key, {key, indices: [], box: new T.Box3()});
      const section = sections.get(key);
      for (let j = i; j < i + 3; j++) {
        const index = indices[j];
        section.indices.push(index);
        section.box.expandByPoint(verts.fromBufferAttribute(position, index));
      }
    }
    return Array.from(sections.values(), ({key, indices: sectionIndices, box}) => {
      const part = new T.BufferGeometry();
      for (const [name, attribute] of Object.entries(geometry.attributes)) part.setAttribute(name, attribute);
      part.setIndex(sectionIndices);
      part.boundingBox = box;
      part.boundingSphere = box.getBoundingSphere(new T.Sphere());
      const surface = material.clone();
      const solarArray = material.name === 'hbltel_3';
      surface.metalness = solarArray ? .27 : .63;
      surface.roughness = solarArray ? .39 : .31;
      return [key, new T.Mesh(part, surface)];
    });
  });
}

const metal = (color, roughness = .37, metalness = .68) =>
  new T.MeshStandardMaterial({color, roughness, metalness});
const charcoal = () => metal('#212b38', .67, .22);

function mount(group, geometry, material, x = 0, y = 0, z = 0) {
  const mesh = new T.Mesh(geometry, material);
  mesh.position.set(x, y, z);
  group.add(mesh);
  return mesh;
}

function ring(group, radius, wire, material, y) {
  const mesh = mount(group, new T.TorusGeometry(radius, wire, 10, 64), material, 0, y);
  mesh.rotation.x = Math.PI / 2;
}

function brace(group, from, to, width, material) {
  const start = new T.Vector3(...from);
  const end = new T.Vector3(...to);
  const axis = end.clone().sub(start);
  const mesh = mount(group, new T.BoxGeometry(width, axis.length(), width), material);
  mesh.position.copy(start).lerp(end, .5);
  mesh.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), axis.normalize());
}

function innerOptics(model) {
  const mirror = metal('#d2ebf5', .175, .98);
  mirror.side = T.DoubleSide;
  const backing = metal('#637d98');
  const carbon = charcoal();
  const fixtures = metal('#c9a570');
  const primary = model('primary');
  const primaryY = -1.84;
  const profile = Array.from({length: 14}, (_, i) => {
    const radius = .302 + .898 * i / 13;
    return new T.Vector2(radius, .125 + radius ** 2 / 21.7);
  });
  mount(primary, new T.LatheGeometry(profile, 96), mirror, 0, primaryY);
  mount(primary, new T.LatheGeometry([
    new T.Vector2(.302, -.115), new T.Vector2(1.215, -.115), new T.Vector2(1.215, .184),
    new T.Vector2(1.201, .184), new T.Vector2(1.201, -.093), new T.Vector2(.302, -.093),
    new T.Vector2(.302, -.115),
  ], 96), backing, 0, primaryY);
  ring(primary, 1.231, .051, carbon, primaryY + .055);
  ring(primary, .326, .027, carbon, primaryY + .105);
  for (let i = 0; i < 12; i++) {
    const angle = i * Math.PI / 6;
    const x = Math.cos(angle), z = Math.sin(angle);
    mount(primary, new T.CylinderGeometry(.036, .036, .046, 8), fixtures, 1.232 * x, primaryY + .128, 1.232 * z);
    brace(primary, [.38 * x, primaryY - .12, .38 * z], [1.12 * x, primaryY - .12, 1.12 * z], .03, carbon);
  }

  const secondary = model('secondary');
  const secondaryY = 5.02;
  const convex = Array.from({length: 10}, (_, i) => {
    const radius = .15 * i / 9;
    return new T.Vector2(radius, .047 + radius ** 2 / .88);
  });
  mount(secondary, new T.LatheGeometry(convex, 64), mirror, 0, secondaryY);
  mount(secondary, new T.CylinderGeometry(.176, .16, .3, 40), backing, 0, secondaryY + .22);
  mount(secondary, new T.CylinderGeometry(.161, .18, .05, 40), carbon, 0, secondaryY + .071);
  const spider = metal('#3c4959', .63, .34);
  for (let i = 0; i < 3; i++) {
    const angle = i * Math.PI * 2 / 3 + .48;
    const x = Math.cos(angle), z = Math.sin(angle);
    brace(secondary, [.15 * x, secondaryY + .23, .15 * z], [1.34 * x, secondaryY + .48, 1.34 * z], .09, spider);
    mount(secondary, new T.CylinderGeometry(.095, .095, .11, 12), backing, 1.34 * x, secondaryY + .47, 1.34 * z);
  }
}

function instrumentRack(group) {
  const casework = metal('#5a6e84');
  const plate = metal('#94a3b3', .48, .47);
  const foil = metal('#b18a52', .44, .61);
  const ports = charcoal();
  const fasteners = metal('#c0c9d3', .27, .76);
  const wiring = metal('#c47548', .69, .34);
  for (const y of [-5.56, -2.67]) ring(group, 1.34, .066, casework, y);
  mount(group, new T.CylinderGeometry(1.34, 1.34, .074, 64), plate, 0, -5.56);
  mount(group, new T.CylinderGeometry(.304, .19, .48, 32), ports, 0, -2.76);
  for (let i = 0; i < 4; i++) {
    const module = new T.Group();
    module.rotation.y = (i + .5) * Math.PI / 2;
    group.add(module);
    mount(module, new T.BoxGeometry(.62, 2.17, .65), i % 2 === 0 ? casework : foil, 0, -4.1, .83);
    const lensPort = mount(module, new T.CylinderGeometry(.132, .132, .08, 24), ports, 0, -3.12, 1.169);
    lensPort.rotation.x = Math.PI / 2;
    for (const x of [-.245, .245]) {
      mount(module, new T.BoxGeometry(.037, 2.34, .72), plate, x, -4.09, .834);
      for (const y of [-5.04, -3.11]) {
        const bolt = mount(module, new T.CylinderGeometry(.026, .026, .031, 8), fasteners, x, y, 1.218);
        bolt.rotation.x = Math.PI / 2;
      }
    }
    for (let fin = 0; fin < 8; fin++) {
      mount(module, new T.BoxGeometry(.46, .016, .052), ports, 0, -4.17 + fin * .062, 1.172);
    }
    for (const x of [-.1, .1]) {
      const route = new T.CatmullRomCurve3([
        [x, -5.09, 1.18], [x, -5.26, 1.23], [x, -5.39, 1.12], [x, -5.53, .958],
      ].map((point) => new T.Vector3(...point)));
      mount(module, new T.TubeGeometry(route, 12, .015, 7, false), wiring);
    }
  }
}

function opticalFrame(group) {
  const structure = metal('#596b85', .47, .52);
  const baffle = charcoal();
  for (const y of [-2.37, -1.04, 4.98]) ring(group, 1.35, .053, structure, y);
  for (let i = 0; i < 6; i++) {
    const angle = i * Math.PI / 3;
    const next = angle + Math.PI / 3;
    const x = Math.cos(angle), z = Math.sin(angle);
    brace(group, [1.35 * x, -2.37, 1.35 * z], [1.35 * x, -1.04, 1.35 * z], .085, structure);
    brace(group, [1.35 * x, -2.37, 1.35 * z], [1.35 * Math.cos(next), -1.04, 1.35 * Math.sin(next)], .062, structure);
    if (i % 2 === 0) brace(group, [1.35 * x, -1.04, 1.35 * z], [1.35 * x, 4.98, 1.35 * z], .066, structure);
  }
  mount(group, new T.CylinderGeometry(.205, .277, 1.36, 48, 1, true), baffle, 0, -1.36);
  for (const y of [-1.98, -1.53, -1.08, -.72]) ring(group, .248, .016, structure, y);
}

export async function loadHubble({signal} = {}) {
  const response = await fetch(glb, {signal});
  if (!response.ok) throw new Error('哈勃模型加载失败，请刷新重试。');
  const bytes = await response.arrayBuffer();
  signal?.throwIfAborted();
  const {scene} = await new GLTFLoader().parseAsync(bytes, new URL('.', glb).href);
  signal?.throwIfAborted();
  const root = new T.Group();
  root.rotation.set(.06, -.16, -.59);
  const sections = new Map();
  const createSection = (key) => {
    if (!sections.has(key)) {
      const group = new T.Group();
      group.userData.part = partId(key);
      root.add(group);
      sections.set(key, {group, offset: new T.Vector3(...offsets[key]), bounds: new T.Box3()});
    }
    return sections.get(key).group;
  };
  for (const [key, mesh] of partitionExterior(scene)) createSection(key).add(mesh);

  // Internal elements follow the NASA optical cutaway as an educational reconstruction.
  const interiors = [];
  const interior = (key) => {
    const group = new T.Group();
    group.userData.part = key;
    createSection(key).add(group);
    interiors.push(group);
    return group;
  };
  innerOptics(interior);
  instrumentRack(interior('science'));
  opticalFrame(interior('frame'));

  root.updateMatrixWorld(true);
  for (const {group, bounds} of sections.values()) {
    const inverse = new T.Matrix4().copy(group.matrixWorld).invert();
    const selectionMaterials = new Map();
    group.traverse((mesh) => {
      if (!mesh.isMesh) return;
      mesh.userData.part = group.userData.part;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      if (!selectionMaterials.has(mesh.material)) selectionMaterials.set(mesh.material, mesh.material.clone());
      mesh.material = selectionMaterials.get(mesh.material);
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      const local = new T.Matrix4().multiplyMatrices(inverse, mesh.matrixWorld);
      bounds.union(mesh.geometry.boundingBox.clone().applyMatrix4(local));
    });
    group.userData.materials = Array.from(selectionMaterials.values());
  }
  const displaced = new T.Box3();
  const delta = new T.Vector3();
  const pose = (amount, selected, isolate) => {
    for (const {group, offset} of sections.values()) {
      const id = group.userData.part;
      const matches = id === selected;
      group.position.copy(offset).multiplyScalar(amount);
      group.visible = !isolate || !selected || matches;
      for (const material of group.userData.materials) {
        material.emissive.set(matches ? HUBBLE_PARTS[id].color : 0x000000);
        material.emissiveIntensity = matches ? .075 : 0;
      }
    }
    for (const group of interiors) group.visible = amount > .025 || (isolate && group.userData.part === selected);
  };
  pose(0);
  return {
    root,
    pose,
    anchor(part, target) {
      const section = sections.get(part) ?? sections.get(part + 'Right');
      if (!section?.group.visible || !section.group.children.some((child) => child.visible)) return false;
      section.bounds.getCenter(target);
      section.group.localToWorld(target);
      return true;
    },
    focusBounds(part, amount) {
      const result = new T.Box3();
      root.updateWorldMatrix(true, false);
      for (const {group, offset, bounds} of sections.values()) {
        if (part && group.userData.part !== part) continue;
        displaced.copy(bounds).translate(delta.copy(offset).multiplyScalar(amount)).applyMatrix4(root.matrixWorld);
        result.union(displaced);
      }
      return result;
    },
  };
}
