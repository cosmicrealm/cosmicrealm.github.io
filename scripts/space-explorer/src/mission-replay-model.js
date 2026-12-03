import {EARTH_RADIUS, SUN_DISTANCE, TAU} from './dynamics.js';
import {MISSION_EPHEMERIS} from './mission-replay-data.js';
import {MISSION_EVIDENCE} from './mission-replay-evidence.js';

const dayMs = 86_400_000;
const unixJulianDay = 2440587.5;
const voy = 'https://science.nasa.gov/mission/voyager/';
const explorer = 'https://www.jpl.nasa.gov/missions/explorer-1/';
const newHorizons = 'https://science.nasa.gov/mission/new-horizons/';
const explorerPeriod = 114.8;
const explorerPeriapsis = EARTH_RADIUS + 358;
const explorerApoapsis = EARTH_RADIUS + 2550;
const explorerA = (explorerPeriapsis + explorerApoapsis) / 2;
const explorerE = (explorerApoapsis - explorerPeriapsis) / (2 * explorerA);

export const MISSION_TARGETS = [
  {id: 'voyager-1', name: '旅行者 1 号', description: '1977 年从地球出发，飞掠木星与土星，于 2012 年穿过日球层顶进入星际空间。飞船位置来自 JPL Horizons 的历史与预测星历抽样。', source: voy + 'interstellar-mission/'},
  {id: 'new-horizons', name: '新视野号', description: '借助木星引力加速，飞掠冥王星和柯伊伯带天体阿罗科思。飞船位置来自 JPL Horizons 的历史与预测星历抽样。', source: newHorizons},
  {id: 'explorer-1', name: '探索者 1 号', description: '它在绕地运行时记录的粒子数据帮助发现了范艾伦辐射带。画布播放一圈按初始轨道参数计算的地心椭圆轨道。', source: explorer},
];

export const MISSION_SOURCES = [
  {title: 'JPL Horizons 星历', href: 'https://ssd.jpl.nasa.gov/horizons/'},
  {title: 'NASA 旅行者号行星之旅', href: voy + 'planetary-voyage/'},
  {title: 'NASA 日球层顶与星际任务', href: voy + 'interstellar-mission/'},
  {title: 'NASA 新视野号', href: newHorizons},
  {title: 'NASA 柯伊伯带', href: 'https://science.nasa.gov/solar-system/kuiper-belt/facts/'},
  {title: 'NASA 奥尔特云', href: 'https://science.nasa.gov/solar-system/oort-cloud/facts/'},
  {title: 'JPL 探索者 1 号', href: explorer},
  {title: 'NASA 探索者 1 号初始轨道', href: 'https://ntrs.nasa.gov/citations/19720016327'},
];

export const MISSION_MARKERS = [
  {id: 'mission-probe', name: '航天器', color: '#94f3ff'},
  {id: 'mission-sun', name: '太阳', color: '#ffd29b'},
  {id: 'mission-earth', name: '地球', color: '#84cdff'},
  {id: 'mission-jupiter', name: '木星', color: '#ffcb9a'},
  {id: 'mission-saturn', name: '土星', color: '#ebd69c'},
  {id: 'mission-neptune', name: '海王星轨道', color: '#8eb6ea'},
  {id: 'mission-pluto', name: '冥王星', color: '#edc1b1'},
  {id: 'mission-arrokoth', name: '阿罗科思', color: '#f9a88c'},
  {id: 'mission-kuiper', name: '柯伊伯带主体', color: '#bda9ff'},
  {id: 'mission-heliopause', name: '日球层顶穿越点 · 约 122 AU', color: '#6eeed3'},
  {id: 'mission-oort', name: '奥尔特云 · 推测范围', color: '#92baff'},
  {id: 'mission-inner-belt', name: '内辐射带（示意）', color: '#ffbb77'},
  {id: 'mission-outer-belt', name: '外辐射带（示意）', color: '#bfa9ff'},
];

const juncture = (id, name, progress, stamp, description, focus) => ({
  id, name, progress, date: stamp.slice(0, 10), julianDay: Date.parse(stamp) / dayMs + unixJulianDay, description, focus, evidence: MISSION_EVIDENCE[id],
});

const voyagerEvents = [
  juncture('launch', '从地球出发', 0, '1977-09-05T14:00:00Z', '旅行者 1 号从佛罗里达发射，先飞向木星。播放会加速跨过没有关键事件的长时间航段。', 'earth'),
  juncture('jupiter', '飞掠木星', .24, '1979-03-05T12:05:00Z', '旅行者 1 号近距离观察木星云带和伽利略卫星。影像中发现了木卫一的活火山。', 'jupiter'),
  juncture('saturn', '飞掠土星和泰坦', .43, '1980-11-12T23:46:00Z', '探测器越过土星并靠近泰坦。此后轨迹向北偏离黄道面，逐渐离开行星所在的盘面。', 'saturn'),
  juncture('pale-dot', '回望暗淡蓝点', .57, '1990-02-14T04:48:00Z', '探测器回转相机拍摄太阳系全家福。地球在其中几乎只是一个像素。', 'cruise'),
  juncture('shock', '穿过终止激波', .7, '2004-12-16T12:00:00Z', '沿旅行者 1 号的方向，超声速太阳风在约 94 AU 处显著减速。此后进入日球鞘。', 'edge'),
  juncture('heliopause', '进入星际空间', .86, '2012-08-25T12:00:00Z', '在距太阳约 122 AU 处穿过日球层顶。粒子与等离子体测量提供了证据。青色圆环是这次穿越的参考距离，实际边界随方位和太阳活动改变。', 'edge'),
  juncture('archive', '星历回放终点', 1, '2026-11-30T00:00:00Z', '探测器持续向外飞行。奥尔特云内缘估计在约 2,000–5,000 AU，远在这里之外。', 'edge'),
];

const newHorizonsEvents = [
  juncture('launch', '从地球出发', 0, '2006-01-19T20:00:00Z', '新视野号从地球出发，随后在木星进行引力助推。', 'earth'),
  juncture('jupiter', '木星引力助推', .27, '2007-02-28T05:43:00Z', '飞船掠过木星，调整轨迹并缩短抵达冥王星的时间。', 'jupiter'),
  juncture('pluto', '冥王星飞掠', .53, '2015-07-14T11:50:00Z', '近距离影像中的亮色心形区域展示了更复杂的冥王星地质。', 'pluto'),
  juncture('arrokoth', '飞越阿罗科思', .77, '2019-01-01T05:33:00Z', '这是迄今飞掠过的最遥远的太阳系天体之一。它的两个圆叶连在一起，是柯伊伯带的原始冰质天体。', 'arrokoth'),
  juncture('archive', '星历回放终点', 1, '2026-11-30T00:00:00Z', '探测器继续飞向太阳系外缘。柯伊伯带的主区位于约 30–50 AU，其散射盘向外延伸得更远。', 'edge'),
];

const explorerJd = Date.parse('1958-02-01T03:48:00Z') / dayMs + unixJulianDay;
const explorerEvents = [
  {id: 'launch', name: '轨道近地点', progress: 0, date: '1958-01-31', julianDay: explorerJd, description: '探索者 1 号于佛州当地 1958 年 1 月 31 日发射。从参考椭圆的低点开始看一圈绕地运动。', focus: 'earth'},
  {id: 'radiation', name: '接近内辐射带', progress: .33, date: '1958-01-31', julianDay: explorerJd, description: '它的粒子探测器曾因辐射太强而饱和。后续飞行记录进一步确认了被地磁场俘获的高能粒子。', focus: 'earth'},
  {id: 'apogee', name: '轨道远地点', progress: .5, date: '1958-01-31', julianDay: explorerJd, description: '参考轨迹距离地表约 2,550 km。带状粒子是地球辐射带的结构示意，分布会随地磁活动变化。', focus: 'earth'},
  {id: 'lap', name: '完成一圈', progress: 1, date: '1958-01-31', julianDay: explorerJd, description: '初始轨道约 115 分钟一圈。远地点和近地点的高度差来自椭圆轨道。', focus: 'earth'},
];

const missionIndex = new Map(MISSION_TARGETS.map(item => [item.id, item]));
const eventsByMission = {
  'voyager-1': voyagerEvents, 'new-horizons': newHorizonsEvents, 'explorer-1': explorerEvents,
};
export const missionEvents = target => eventsByMission[target] ?? voyagerEvents;

export function sample(table, time) {
  let lo = 0;
  let hi = table.length - 1;
  while (hi - lo > 1) {
    const mid = (hi + lo) >> 1;
    if (time < table[mid][0]) hi = mid;
    else lo = mid;
  }
  const from = table[lo], to = table[hi];
  const dt = to[0] - from[0];
  const p = Math.max(0, Math.min(1, (time - from[0]) / dt));
  const p2 = p * p, p3 = p2 * p;
  const h00 = 2 * p3 - 3 * p2 + 1, h10 = p3 - 2 * p2 + p;
  const h01 = -2 * p3 + 3 * p2, h11 = p3 - p2;
  const position = [1, 2, 3].map(i => h00 * from[i] + h10 * dt * from[i + 3] + h01 * to[i] + h11 * dt * to[i + 3]);
  return [position[0], position[2], -position[1]];
}

function explorerPosition(progress) {
  const mean = TAU * progress;
  let anomaly = mean;
  for (let count = 0; count < 6; count += 1) {
    anomaly -= (anomaly - explorerE * Math.sin(anomaly) - mean) / (1 - explorerE * Math.cos(anomaly));
  }
  const inclination = 33.24 * Math.PI / 180;
  const sideways = explorerA * Math.sqrt(1 - explorerE ** 2) * Math.sin(anomaly);
  return [explorerA * (Math.cos(anomaly) - explorerE), sideways * Math.sin(inclination), -sideways * Math.cos(inclination)];
}

export function missionAt(id, value = 0) {
  const target = missionIndex.get(id) ?? MISSION_TARGETS[0];
  const events = missionEvents(target.id);
  const progress = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
  const index = events.findLastIndex(event => event.progress <= progress);
  const event = events[index];
  const next = events[index + 1] ?? event;
  const amount = next === event ? 0 : (progress - event.progress) / (next.progress - event.progress);
  const nearestEvent = amount > .5 ? next : event;
  if (target.id === 'explorer-1') {
    const position = explorerPosition(progress);
    const distanceKm = Math.hypot(...position);
    return {
      target, progress, event, nearestEvent, date: event.date, distanceKm, altitudeKm: distanceKm - EARTH_RADIUS,
      elapsedDays: progress * explorerPeriod / 1440, position, distanceAu: null,
      julianDay: explorerJd + progress * explorerPeriod / 1440, scaleFocus: 'earth',
    };
  }
  const julianDay = event.julianDay + (next.julianDay - event.julianDay) * amount;
  const position = sample(MISSION_EPHEMERIS[target.id], julianDay);
  const distanceAu = Math.hypot(...position);
  const earth = sample(MISSION_EPHEMERIS[target.id === 'new-horizons' ? 'earth-new' : 'earth-voyager'], julianDay);
  const signalHours = Math.hypot(...position.map((value, index) => value - earth[index])) * SUN_DISTANCE / 299792.458 / 3600;
  const date = new Date(Math.round((julianDay - unixJulianDay) * dayMs)).toISOString().slice(0, 10);
  return {
    target, progress, event, nearestEvent, date, distanceAu, distanceKm: distanceAu * SUN_DISTANCE,
    elapsedDays: julianDay - events[0].julianDay, position, julianDay, signalHours,
    scaleFocus: distanceAu > 36 ? 'edge' : 'planetary',
  };
}
