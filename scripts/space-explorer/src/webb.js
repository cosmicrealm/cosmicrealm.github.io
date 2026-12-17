import * as T from 'three';
import {meshData, meshDescription} from './webb-mesh.js';

export const PARTS = {
  primary: {
    title: '18 片金色主镜', color: '#efbc64',
    text: '直径 6.5 米。镀金铍镜收集红外光，分别安装在可以微调的支座上，协同组成一面主镜。',
  },
  secondary: {
    title: '次镜与三脚支架', color: '#e5dfe4',
    text: '三条支臂把凸面次镜精确固定在主镜前方。次镜把来光反射回主镜中央开口，送进后方光学系统。',
  },
  optics: {
    title: '中央光路', color: '#ccbd8e',
    text: '中央开口里的遮光结构抑制杂散光。后方的第三镜和精细转向镜把光束送入科学仪器。',
  },
  instruments: {
    title: '冷端仪器与冷却', color: '#8bcbd8',
    text: '主镜后方是科学仪器和相关电子设备。NIRCam、NIRSpec、MIRI、FGS/NIRISS 都在遮阳罩保护的冷端。模型展示舱体、冷却结构与支撑件。',
  },
  structure: {
    title: '背板与分离塔', color: '#9cafd9',
    text: '碳纤维背板支撑主镜。分离塔把精密冷端抬离温暖的航天器平台，降低热量传入。',
  },
  shield: {
    title: '五层遮阳罩', color: '#dda9cb',
    text: '最大的一层展开约 21.197 × 14.162 米。反光涂层把辐射引向侧面，五层薄膜互不接触，隔开望远镜和太阳、地球、月球。',
  },
  booms: {
    title: '展臂与遮阳罩托架', color: '#bac5d0',
    text: '前后托架和两侧伸展臂在部署时拉开、张紧薄膜。尾部还有用于平衡太阳辐射压力的配平板。',
  },
  panels: {
    title: '热端外舱与散热器', color: '#d7a0b1',
    text: '外舱包围电子设备和连接组件，金属隔热层与散热器负责管理内部不同区域的温度。',
  },
  bus: {
    title: '平台内部与电子设备', color: '#a3d4b9',
    text: '拆开热端外舱，可以查看原模型中的安装环、支架、星敏感器和接口。平台支持指令处理、数据传输和姿态控制。',
  },
  electric: {
    title: '太阳翼与电池', color: '#83a8fa',
    text: '单侧太阳翼位于向阳的热端，提供持续电力；内部电池与电源管理组件保障供电。',
  },
  antenna: {
    title: '通信天线', color: '#f1e4c3',
    text: '热端的高增益天线通过深空网络把观测数据传回地球，并接收地面发来的指令。',
  },
  propulsion: {
    title: '推进与轨道维持', color: '#ec9b73',
    text: '推进组件位于平台附近。韦布需要周期性进行小幅修正，维持围绕 L2 的轨道。',
  },
};

const offsets = {
  primary: [0, 2.2, -2.0], secondary: [0, 2.5, -4.3], optics: [3.8, 2.1, -.62],
  instruments: [-4.2, 1.3, 1.5], structure: [0, .75, 1.25],
  shield1: [0, -3.0, 0], shield2: [0, -1.8, 0], shield3: [0, -.6, 0],
  shield4: [0, .6, 0], shield5: [0, 1.9, 0],
  booms: [0, -1.8, 2], panels: [3.6, -3.2, .4], bus: [0, -3.4, .4],
  electric: [0, -4.6, 2.7], antenna: [3.0, -2.1, -3.0], propulsion: [-3.6, -3.4, -2.8],
};
const shieldPattern = /^shield[1-5]$/;
const physicalPart = (name) => shieldPattern.test(name) ? 'shield' : name;

function foilRelief() {
  const side = 384;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = side;
  const context = canvas.getContext('2d');
  const pixels = context.createImageData(side, side);
  for (let row = 0; row < side; row++) {
    for (let column = 0; column < side; column++) {
      const x = column / side, y = row / side;
      const fold = Math.sin(99 * x + 29 * y + 4.1 * Math.sin(17 * y) + 1.2 * Math.sin(39 * x + 31 * y));
      const thin = Math.sin(204 * (x + .56 * y) + 2.1 * Math.sin(33 * x - 20 * y));
      const overlap = Math.sin(137 * y - 57 * x + 4.0 * Math.cos(13 * (x - y)));
      const scale = .47 + .43 * Math.sin(12.7 * x + 7.9 * y) ** 2;
      const value = 128 + scale * (27 * fold + 8 * thin + 12 * overlap);
      const index = 4 * (row * side + column);
      pixels.data[index] = pixels.data[index + 1] = pixels.data[index + 2] = value;
      pixels.data[index + 3] = 255;
    }
  }
  context.putImageData(pixels, 0, 0);
  const bump = new T.CanvasTexture(canvas);
  bump.anisotropy = 4;
  return bump;
}

function surface(part, name, rgb, foil) {
  const color = new T.Color().setRGB(rgb[0], rgb[1], rgb[2]);
  let roughness = .48;
  let metalness = .21;
  const coating = /mli|alum|smli|silver|pink/.test(name);
  if (name === 'mirror_blinn') {
    color.set('#ffcf70'); roughness = .185; metalness = 1;
  } else if (name === 'omnimirror_blinn') {
    color.set('#d9e5e8'); roughness = .16; metalness = .96;
  } else if (shieldPattern.test(part)) {
    const tint = name.includes('pink') ? '#ca9ab9' : '#a4b1c2';
    color.set(tint); roughness = .235; metalness = .94;
  } else if (name.includes('sacells')) {
    color.set('#26377f'); roughness = .24; metalness = .49;
  } else if (name.includes('carbon') || name.includes('blk') || name.includes('black')) {
    color.lerp(new T.Color('#242833'), .51);
    roughness = .49; metalness = .34;
  } else if (coating) {
    color.lerp(new T.Color(name.includes('pink') || name.includes('pmli') ? '#bd7f90' : '#c3cfe2'), .45);
    roughness = .31; metalness = .77;
  }
  const membrane = shieldPattern.test(part);
  return new T.MeshStandardMaterial({
    color, metalness, roughness, side: membrane ? T.DoubleSide : T.FrontSide,
    bumpMap: membrane ? foil : null, bumpScale: membrane ? .082 : 0,
  });
}

export async function loadWebb({signal} = {}) {
  const response = await fetch(meshData, {signal});
  if (!response.ok) throw new Error('韦伯模型加载失败，请刷新重试。');
  const zipped = await response.arrayBuffer();
  const stream = new Blob([zipped]).stream().pipeThrough(new DecompressionStream('gzip'));
  const bytes = await new Response(stream).arrayBuffer();
  signal?.throwIfAborted();
  const root = new T.Group();
  const parts = new Map();
  const foil = foilRelief();
  const baseMidpoint = new T.Vector3(0, 4, .26);
  let offset = 0;
  for (const [part, name, color, vertices, faces] of meshDescription) {
    let group = parts.get(part);
    if (!group) {
      group = new T.Group();
      group.userData.part = physicalPart(part);
      group.position.copy(baseMidpoint).negate();
      root.add(group);
      parts.set(part, group);
    }
    const count = vertices * 3;
    const xyz = new Int16Array(bytes, offset, count);
    offset += Math.ceil(count / 2) * 4;
    const norm = new Int8Array(bytes, offset, count);
    offset += Math.ceil(count / 4) * 4;
    const indices = new Uint32Array(bytes, offset, faces);
    offset += faces * 4;
    const p = new Float32Array(count);
    const n = new Float32Array(count);
    for (let i = 0; i < count; i += 3) {
      p[i] = xyz[i] * .000989;
      p[i + 1] = xyz[i + 1] * .001;
      p[i + 2] = xyz[i + 2] * .001077;
      n[i] = norm[i] / .989;
      n[i + 1] = norm[i + 1];
      n[i + 2] = norm[i + 2] / 1.077;
      const inv = 1 / (Math.hypot(n[i], n[i + 1], n[i + 2]) || 1);
      n[i] *= inv;
      n[i + 1] *= inv;
      n[i + 2] *= inv;
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.BufferAttribute(p, 3));
    geometry.setAttribute('normal', new T.BufferAttribute(n, 3));
    if (shieldPattern.test(part)) {
      const uv = new Float32Array(vertices * 2);
      for (let i = 0; i < vertices; i++) {
        uv[i * 2] = .5 + p[i * 3] / 15.5;
        uv[i * 2 + 1] = .5 + p[i * 3 + 2] / 23;
      }
      geometry.setAttribute('uv', new T.BufferAttribute(uv, 2));
    }
    geometry.setIndex(new T.BufferAttribute(indices, 1));
    geometry.computeBoundingBox();
    const mesh = new T.Mesh(geometry, surface(part, name, color, foil));
    mesh.castShadow = true;
    mesh.receiveShadow = !shieldPattern.test(part);
    if (part === 'primary' && name === 'mirror_blinn') {
      const seams = new T.LineSegments(new T.EdgesGeometry(geometry, 36),
        new T.LineBasicMaterial({color: '#795020', transparent: true, opacity: .45, depthWrite: false}));
      mesh.add(seams);
    }
    group.add(mesh);
  }

  const partBounds = new Map();
  for (const [part, group] of parts) {
    const bounds = new T.Box3();
    for (const mesh of group.children) bounds.union(mesh.geometry.boundingBox);
    partBounds.set(part, bounds);
  }

  return {
    root,
    pose(explosion, selected, isolate, layer) {
      for (const [part, group] of parts) {
        group.position.set(...offsets[part]).multiplyScalar(explosion).sub(baseMidpoint);
        const matches = physicalPart(part) === selected;
        const activeLayer = layer === 'all' || part === 'shield' + layer;
        group.visible = (!isolate || !selected || matches) && (!shieldPattern.test(part) || activeLayer);
        for (const {material} of group.children) {
          material.emissive.set(matches ? PARTS[selected].color : 0x000000);
          material.emissiveIntensity = matches ? .067 : 0;
        }
      }
    },
    focusBounds(part, layer, amount) {
      const bounds = new T.Box3();
      const positioned = new T.Box3();
      for (const [name, local] of partBounds) {
        if (physicalPart(name) !== part) continue;
        if (part === 'shield' && layer !== 'all' && name !== 'shield' + layer) continue;
        positioned.copy(local).translate(new T.Vector3(...offsets[name]).multiplyScalar(amount).sub(baseMidpoint));
        bounds.union(positioned);
      }
      return bounds;
    },
    anchor(part, layer, target) {
      const key = part === 'shield' ? 'shield' + (layer === 'all' ? '5' : layer) : part;
      const group = parts.get(key);
      if (!group?.visible) return false;
      partBounds.get(key).getCenter(target);
      group.localToWorld(target);
      return true;
    },
  };
}
