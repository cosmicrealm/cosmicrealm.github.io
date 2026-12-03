import {DEG, TAU, wrap} from './dynamics.js';

const jupiterFacts = 'https://science.nasa.gov/jupiter/jupiter-moons/';
const saturnFacts = 'https://science.nasa.gov/saturn/moons/facts/';

export const GIANT_MOON_SOURCES = [
  {title: '大行星卫星的平均轨道参数 · JPL', href: 'https://ssd.jpl.nasa.gov/sats/elem/'},
  {title: '大行星卫星的半径 · JPL', href: 'https://ssd.jpl.nasa.gov/sats/phys_par/'},
  {title: '木星的卫星 · NASA', href: jupiterFacts},
  {title: '土星的卫星 · NASA', href: saturnFacts},
];

const jupiter = {
  id: 'jupiter', name: '木星与伽利略卫星', label: '木星', color: '#edbc9b',
  radiusKm: 69911, equatorialRadiusKm: 71492, polarRadiusKm: 66854, spinDays: .41354, diagramRadius: 2.05, source: jupiterFacts,
  description: '木卫一至木卫四合称伽利略卫星。木卫三每绕木星一圈，木卫二约绕两圈，木卫一约绕四圈。木星云带上橙红色的椭圆是风暴大红斑。',
};
const saturn = {
  id: 'saturn', name: '土星与主要卫星', label: '土星', color: '#efd0a5',
  radiusKm: 58232, equatorialRadiusKm: 60268, polarRadiusKm: 54364, spinDays: .444, diagramRadius: 1.7, source: saturnFacts,
  description: '土星的光环由冰与碎石组成。画面中的土卫二和土卫六都在主环之外，泰坦离土星更远，公转也更慢。',
};

function satellite(spec) {
  const {phase, periapsis, inclination, node} = spec;
  return {...spec, phase: phase * DEG, periapsis: periapsis * DEG, inclination: inclination * DEG, node: node * DEG};
}

// Axes, periods and low orbital inclinations are JPL means. Initial phases
// spread the moons around the diagram so their starting labels remain readable.
export const GIANT_MOON_TARGETS = [
  jupiter,
  satellite({
    id: 'io', name: '木卫一 · 伊奥', label: '木卫一 · 伊奥', parent: 'jupiter', color: '#f6bb72',
    radiusKm: 1821.49, axisKm: 421800, periodDays: 1.762732, eccentricity: .004,
    phase: 330, periapsis: 49.1, inclination: 0, node: 0, diagramRadius: .275, diagramAxis: 3.48,
    source: 'https://science.nasa.gov/jupiter/jupiter-moons/io/facts/',
    description: '木卫一是太阳系火山活动最强的天体之一。木星及邻近卫星的引力持续拉扯它，潮汐作用使内部升温，表面可见硫化物沉积。',
  }),
  satellite({
    id: 'europa', name: '木卫二 · 欧罗巴', label: '木卫二 · 欧罗巴', parent: 'jupiter', color: '#a9dbfa',
    radiusKm: 1560.8, axisKm: 671100, periodDays: 3.525463, eccentricity: .009,
    phase: 0, periapsis: 45.0, inclination: .5, node: 184, diagramRadius: .25, diagramAxis: 5.25,
    source: 'https://science.nasa.gov/jupiter/jupiter-moons/europa/europa-facts/',
    description: '欧罗巴的水冰表面布满细长裂纹。观测表明，冰壳下很可能有一片全球性的咸水海洋。',
  }),
  satellite({
    id: 'ganymede', name: '木卫三 · 盖尼米得', label: '木卫三 · 盖尼米得', parent: 'jupiter', color: '#c6b6ee',
    radiusKm: 2631.2, axisKm: 1070400, periodDays: 7.155588, eccentricity: .001,
    phase: 38, periapsis: 198.3, inclination: .2, node: 58.5, diagramRadius: .365, diagramAxis: 7,
    source: 'https://science.nasa.gov/jupiter/jupiter-moons/ganymede/facts/',
    description: '盖尼米得是太阳系最大卫星，直径比水星还大，也是目前唯一已知拥有自身内禀磁场的卫星。',
  }),
  satellite({
    id: 'callisto', name: '木卫四 · 卡利斯托', label: '木卫四 · 卡利斯托', parent: 'jupiter', color: '#d7bfac',
    radiusKm: 2410.3, axisKm: 1882700, periodDays: 16.69044, eccentricity: .007,
    phase: 25, periapsis: 43.8, inclination: .3, node: 309.1, diagramRadius: .33, diagramAxis: 9.15,
    source: 'https://science.nasa.gov/jupiter/jupiter-moons/callisto/facts/',
    description: '卡利斯托在四颗伽利略卫星中离木星最远。它的古老表面保存了密集的撞击坑和多环盆地。',
  }),
  saturn,
  satellite({
    id: 'enceladus', name: '土卫二 · 恩克拉多斯', label: '土卫二', parent: 'saturn', color: '#c4e7fb',
    radiusKm: 252.1, axisKm: 238400, periodDays: 1.370218, eccentricity: .005,
    phase: 22, periapsis: 119.5, inclination: 0, node: 0, diagramRadius: .19, diagramAxis: 4.9,
    source: 'https://science.nasa.gov/saturn/moons/enceladus/',
    description: '土卫二南极裂缝喷出水汽和冰粒，为地下咸水海洋提供了观测证据。部分喷出的冰粒形成土星的 E 环。',
  }),
  satellite({
    id: 'titan', name: '土卫六 · 泰坦', label: '泰坦 · 土卫六', parent: 'saturn', color: '#ffc392',
    radiusKm: 2574.76, axisKm: 1221900, periodDays: 15.945448, eccentricity: .029,
    phase: 225, periapsis: 78.3, inclination: .3, node: 78.6, diagramRadius: .38, diagramAxis: 8.85,
    source: 'https://science.nasa.gov/saturn/moons/titan/facts/',
    description: '泰坦是土星最大卫星，浓厚的橙色霾层覆盖着以氮为主的大气。地表有液态甲烷和乙烷湖海。',
  }),
];

export const GIANT_MOON_MARKERS = GIANT_MOON_TARGETS.map(({id, label, color}) => ({id, name: label, color}));

export function moonPositionKm(target, days) {
  const {axisKm, periodDays, eccentricity, phase, periapsis, inclination, node} = target;
  const mean = phase + TAU * wrap(days, periodDays) / periodDays;
  let eccentric = mean;
  for (let step = 0; step < 4; step++) {
    eccentric -= (eccentric - eccentricity * Math.sin(eccentric) - mean) / (1 - eccentricity * Math.cos(eccentric));
  }
  const x = axisKm * (Math.cos(eccentric) - eccentricity);
  const z = axisKm * Math.sqrt(1 - eccentricity ** 2) * Math.sin(eccentric);
  const horizontal = Math.cos(periapsis) * x - Math.sin(periapsis) * z;
  const vertical = Math.sin(periapsis) * x + Math.cos(periapsis) * z;
  const tilted = vertical * Math.cos(inclination);
  return [
    horizontal * Math.cos(node) - tilted * Math.sin(node),
    vertical * Math.sin(inclination),
    -(horizontal * Math.sin(node) + tilted * Math.cos(node)),
  ];
}
