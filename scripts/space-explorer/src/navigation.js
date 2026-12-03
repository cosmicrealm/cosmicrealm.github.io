import {SOLAR_OBJECTS} from './solar-system.js';
import {GIANT_MOON_TARGETS} from './giant-moon-data.js';
import {LAGRANGE_POINTS} from './astro-lessons.js';
import {NEIGHBORHOOD_TARGETS} from './neighborhood.js';
import {KUIPER_TARGETS} from './kuiper-belt.js';
import {EXPEDITION_TARGETS} from './planet-mission-data.js';

// Rendering routes include an object's internal views. Only DIRECT_LOCATIONS
// and LOCATION_GROUPS are navigation/search entries, so each object appears once.
const objects = SOLAR_OBJECTS.map(({id, name, kind}) => ({
  id: 'body-' + id, title: name,
  section: id === 'sun' ? '恒星' : kind ? '矮行星与小天体' : '行星',
  searchTerms: `${id} ${name} ${id === 'sun' ? '恒星 光球' : kind === 'comet' ? '小天体 彗星 彗尾' : kind === 'belt' ? '小行星带 太阳系结构' : id === 'ceres' ? '小天体 矮行星' : kind ? '小天体 小行星' : '行星 公转 自转'}`,
  view: {mode: 'orbit', crop: 'solar', solarPlanet: id},
}));
const giantMoons = GIANT_MOON_TARGETS.map(({id, name, parent}) => ({
  id: 'moons-' + id,
  title: id === 'jupiter' ? '木星卫星系统' : id === 'saturn' ? '土星卫星系统' : name,
  section: (parent ?? id) === 'jupiter' ? '木星的卫星' : '土星的卫星',
  searchTerms: `${id} ${name} ${parent ?? id} 卫星 ${id === 'titan' ? '泰坦 土卫六' : ''}`,
  view: {mode: 'orbit', crop: 'giant-moons', giantMoonTarget: id},
}));
const exterior = NEIGHBORHOOD_TARGETS.map(({id, name}) => ({
  id: 'nearby-' + id, title: name,
  searchTerms: id === 'oort' ? '奥尔特云 奥尔特星云 Oort 太阳系结构 外缘 冰质天体'
    : '半人马座 阿尔法 α Alpha Centauri 南门二 A B C 三星 三体 双星 比邻星 Proxima 比邻星b 系外行星',
  view: {mode: 'orbit', crop: 'neighborhood', neighborhoodTarget: id},
}));
const kuiper = KUIPER_TARGETS.map(({id, name}) => ({
  id: 'kuiper-' + id, title: id === 'all' ? '柯伊伯带' : name,
  section: id === 'all' ? undefined : '矮行星与小天体',
  searchTerms: `${name} ${id} ${id === 'all' ? '柯伊伯带 克伊伯带 Kuiper 冰质天体 太阳系结构' : id === 'pluto' ? '冥王星 卡戎 卡龙 Pluto Charon 矮行星 双体' : id === 'arrokoth' ? '阿罗科思 接触双体 小天体' : '海王星 Neptune'}`,
  view: {mode: 'kuiper', kuiperTarget: id},
}));

const core = [
  {id: 'local-sky', title: '我这里的天空', searchTerms: '本地 天空 IP 定位 经纬度 方位 地平线 拍照', view: {mode: 'sky'}},
  {id: 'system', title: '太阳系总览', searchTerms: '太阳系 全景 总览 Solar System', view: {mode: 'orbit', crop: 'solar', solarPlanet: 'all'}},
  {id: 'sun-earth', title: '日地系统', searchTerms: '日地 太阳 地球 距离 八光分', view: {mode: 'orbit', crop: 'full'}},
  {id: 'earth-moon', title: '地月系统', searchTerms: '地月 地球 月球 轨道 潮汐锁定', view: {mode: 'orbit', crop: 'moon'}},
  {id: 'earth-globe', title: '地球', searchTerms: '地球 Earth 地球仪 地图 展开图 地形 行星 观测 天空', view: {mode: 'earth', earthView: 'globe'}},
  {id: 'earth-map', title: '地球 · 展开地图', view: {mode: 'earth', earthView: 'map'}},
  {id: 'earth-observe', title: '从地球观测', view: {mode: 'observe', observer: 'earth', target: 'moon'}},
  {id: 'moon', title: '月球', searchTerms: '月球 Moon 月亮 地球卫星 表面 撞击坑 特写 观测', view: {mode: 'earth', earthView: 'moon'}},
  {id: 'moon-observe', title: '从月球观测', view: {mode: 'observe', observer: 'moon', target: 'earth'}},
  {id: 'hubble', title: '哈勃空间望远镜', section: '空间望远镜', searchTerms: '哈勃 Hubble HST 拆解 结构 零件 低轨 轨道 观测 深场 真实影像 照片', view: {mode: 'hubble'}},
  {id: 'hubble-orbit', title: '哈勃 · 近地轨道', view: {mode: 'orbit', crop: 'hubble'}},
  {id: 'hubble-observe', title: '哈勃 · 太阳系观测', view: {mode: 'observe', observer: 'hubble', target: 'jupiter-system'}},
  {id: 'hubble-deep-space', title: '哈勃 · 真实影像', view: {mode: 'observe', observer: 'hubble', target: 'hubble-hudf'}},
  {id: 'webb', title: '詹姆斯·韦伯望远镜', section: '空间望远镜', searchTerms: '詹姆斯 韦伯 韦布 James Webb JWST 拆解 结构 零件 L2 轨道 观测 深场 真实影像 照片', view: {mode: 'parts'}},
  {id: 'l2', title: '韦伯 · L2 轨道', view: {mode: 'orbit', crop: 'halo'}},
  {id: 'webb-observe', title: '韦伯 · 太阳系观测', view: {mode: 'observe', observer: 'webb', target: 'saturn-system'}},
  {id: 'webb-deep-space', title: '韦伯 · 真实影像', view: {mode: 'observe', observer: 'webb', target: 'webb-smacs0723'}},
  {id: 'observe', title: '从这里观测', view: {mode: 'observe'}},
  {id: 'deep-space', title: '望远镜真实影像', view: {mode: 'deep-space'}},
  {id: 'lagrange', title: '拉格朗日点', searchTerms: '拉格朗日 Lagrange L1 L2 L3 L4 L5 引力 平衡 五个点', view: {mode: 'lesson', lesson: 'lagrange', lessonPoint: 'all'}},
  ...LAGRANGE_POINTS.map(({id, name}) => ({
    id: 'lagrange-' + id, title: '日地 ' + name + ' 近景',
    view: {mode: 'lesson', lesson: 'lagrange', lessonPoint: id},
  })),
  {id: 'eclipse-lab', title: '日食与月食', searchTerms: '日食 月食 本影 半影 天文实验', view: {mode: 'lesson', lesson: 'eclipse'}},
  {id: 'ecliptic', title: '黄道面与轨道倾角', searchTerms: '黄道面 黄道 轨道 倾角 公转 实验', view: {mode: 'orbit', crop: 'solar', solarPlanet: 'all', showEcliptic: true}},
  {id: 'solar-weather', title: '太阳活动', searchTerms: '太阳风 黑子 耀斑 日冕 太阳活动 空间天气 实验', view: {mode: 'orbit', crop: 'solar-weather'}},
  {id: 'escape-speed', title: '宇宙速度', searchTerms: '第一 第二 第三 宇宙速度 逃逸速度 地球 发射 逃离太阳系 实验', view: {mode: 'lesson', lesson: 'speed'}},
  {id: 'solar-escape', title: '第二与第三宇宙速度对比', view: {mode: 'lesson', lesson: 'solar-escape'}},
  {id: 'mission-voyager-1', title: '旅行者 1 号', section: '深空探测器', searchTerms: '旅行者 Voyager 1 星际 探测器 任务 回放', view: {mode: 'mission', missionTarget: 'voyager-1'}},
  {id: 'mission-new-horizons', title: '新视野号', section: '深空探测器', searchTerms: '新视野 New Horizons 冥王星 Arrokoth 探测器 任务 回放', view: {mode: 'mission', missionTarget: 'new-horizons'}},
  {id: 'mission-explorer-1', title: '探索者 1 号', section: '地球探测卫星', searchTerms: '探索者 探险者 Explorer 1 范艾伦 辐射带 人造卫星 任务 回放', view: {mode: 'mission', missionTarget: 'explorer-1'}},
  ...EXPEDITION_TARGETS.map(({id, name}) => ({
    id: 'expedition-' + id, title: name, section: '行星探测器',
    searchTerms: `${name} ${id} 探测器 任务 回放 ${id === 'cassini' ? '土星 惠更斯 Huygens 泰坦' : ['spirit', 'opportunity'].includes(id) ? '火星 火星车' : '木星'}`,
    view: {mode: 'expedition', expeditionTarget: id},
  })),
];

export const locations = new Map([...core, ...objects, ...giantMoons, ...kuiper, ...exterior].map(item => [item.id, item]));
const entries = (...ids) => ids.map(id => locations.get(id));

export const DIRECT_LOCATIONS = entries('local-sky', 'system');
export const LOCATION_GROUPS = [
  {id: 'planets', title: '太阳、行星与小天体', shortTitle: '行星与小天体', items: [
    ...objects.filter(({id}) => !['body-earth', 'body-asteroid-belt'].includes(id)),
    ...entries('kuiper-pluto', 'kuiper-arrokoth'),
  ]},
  {id: 'moons', title: '行星的卫星', shortTitle: '行星卫星', items: giantMoons},
  {id: 'earth', title: '地球与月球', shortTitle: '地球与月球', items: entries('sun-earth', 'earth-moon', 'earth-globe', 'moon')},
  {id: 'structure', title: '太阳系结构', shortTitle: '太阳系结构', items: entries('body-asteroid-belt', 'kuiper-all', 'nearby-oort')},
  {id: 'experiments', title: '天文实验', shortTitle: '天文实验', items: entries('lagrange', 'eclipse-lab', 'ecliptic', 'solar-weather', 'escape-speed')},
  {id: 'spacecraft', title: '航天器与探测任务', shortTitle: '航天器', items: [
    ...entries('hubble', 'webb', 'mission-voyager-1', 'mission-new-horizons', 'mission-explorer-1'),
    ...EXPEDITION_TARGETS.map(({id}) => locations.get('expedition-' + id)),
  ]},
  {id: 'neighbors', title: '邻近恒星与系外行星', shortTitle: '邻星与系外行星', items: entries('nearby-alpha')},
];

// The current object's views stay inside its panel, never in the global menu.
const views = (...items) => items.map(([route, title]) => ({id: route, title, route}));
export const OBJECT_VIEWS = {
  'earth-globe': views(['earth-globe', '地球仪'], ['earth-map', '展开地图'], ['earth-observe', '从地球观测']),
  moon: views(['moon', '月球表面'], ['moon-observe', '从月球观测']),
  hubble: views(['hubble', '结构与拆解'], ['hubble-orbit', '近地轨道'], ['hubble-observe', '观测天体'], ['hubble-deep-space', '真实影像']),
  webb: views(['webb', '结构与拆解'], ['l2', 'L2 轨道'], ['webb-observe', '观测天体'], ['webb-deep-space', '真实影像']),
  lagrange: views(['lagrange', '五点总览']),
  'escape-speed': views(['escape-speed', '地球发射'], ['solar-escape', '第二、第三速度对比']),
  'nearby-alpha': views(['nearby-alpha', '三星系统'], ['nearby-binary', '南门二 A、B'], ['nearby-proxima-b', '比邻星 b']),
};

const owners = new Map(Object.entries(OBJECT_VIEWS).flatMap(([owner, items]) => items.map(({route}) => [route, owner])));
const redirects = new Map([
  ['body-earth', 'earth-globe'],
  ['kuiper-neptune', 'body-neptune'],
  ['nearby-all', 'nearby-alpha'],
]);
for (const {id} of LAGRANGE_POINTS) owners.set('lagrange-' + id, 'lagrange');

/** Resolve legacy entrances without losing valid object-specific views. */
export function resolveLocation(id, state = {}) {
  if (id === 'observe') {
    const observer = ['earth', 'moon', 'hubble', 'webb'].includes(state.observer) ? state.observer : 'earth';
    return locations.get(observer + '-observe');
  }
  if (id === 'deep-space') return locations.get((state.observer === 'hubble' ? 'hubble' : 'webb') + '-deep-space');
  return locations.get(redirects.get(id) ?? id);
}

/** Return the one public object that owns a route, including legacy routes. */
export function canonicalLocation(id, state = {}) {
  const route = resolveLocation(id, state);
  return route ? owners.get(route.id) ?? route.id : undefined;
}

// Kept for callers of older builds; all global navigation now has one home.
export const locationShortcuts = () => [];
