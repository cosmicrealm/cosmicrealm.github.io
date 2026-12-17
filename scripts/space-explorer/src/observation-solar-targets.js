import * as T from 'three';
import {DEG, SUN_DISTANCE, TAU, wrap} from './dynamics.js';
import {SOLAR_OBJECTS} from './solar-system.js';
import {orbitalPlaneRotation} from './ecliptic.js';
import {GIANT_MOON_TARGETS, moonPositionKm} from './giant-moon-data.js';
import {loadPlanetDetail, planetMaterial, planetRings, shapePlanet} from './planet-lighting.js';
import {SOLAR_MINOR_OBJECTS, cometEccentricAnomaly, cometOrbitPoint} from './solar-minor-bodies.js';

const planetIds = ['mars', 'jupiter', 'saturn', 'uranus', 'neptune'];
const moonIds = ['io', 'europa', 'ganymede', 'callisto', 'titan', 'enceladus'];
const phases = {mars: 2.44, jupiter: -.53, saturn: 1.26, uranus: -2.31, neptune: 2.82};
const spin = {mars: 1.02596, jupiter: .4135, saturn: .444, uranus: -.7183, neptune: .6713};
const tilt = {mars: 25.2, jupiter: 3.1, saturn: 26.7, uranus: 97.8, neptune: 28.3};
const planets = new Map(SOLAR_OBJECTS.filter(p => planetIds.includes(p.id)).map(p => [p.id, p]));
const moons = new Map(GIANT_MOON_TARGETS.filter(p => moonIds.includes(p.id)).map(p => [p.id, p]));
const minors = new Map(SOLAR_MINOR_OBJECTS.filter(p => ['ceres', 'vesta'].includes(p.id)).map(p => [p.id, p]));
export const SOLAR_OBSERVATION_TARGETS = {
  ...Object.fromEntries([...planets].map(([id,p]) => [id,{title:p.name,radius:p.radiusKm,group:'行星',source:`https://science.nasa.gov/${id}/facts/`,description:p.description + ' 盘面按真实角径显示，表面纹理为教学重建。'}])),
  'jupiter-system': {title:'木星与伽利略卫星',anchor:'jupiter',radius:1920000,field:true,group:'卫星系统',members:['jupiter','io','europa','ganymede','callisto'],source:'https://science.nasa.gov/jupiter/jupiter-moons/',description:'从望远镜位置追踪木星，四颗伽利略卫星按各自周期绕行。距离与天体直径共用角尺度，名称旁的光点帮助定位；被木星挡住的卫星暂时不可见。'},
  'saturn-system': {title:'土星、泰坦与土卫二',anchor:'saturn',radius:1260000,field:true,group:'卫星系统',members:['saturn','titan','enceladus'],source:'https://science.nasa.gov/saturn/moons/facts/',description:'从望远镜位置观察土星光环、远处的泰坦和较靠近光环的土卫二。播放时比较两颗卫星不同的公转周期；位置与角径保持共同尺度。'},
  ...Object.fromEntries([...moons].map(([id,p]) => [id,{title:p.name,radius:p.radiusKm,parent:p.parent,group:p.parent==='jupiter'?'木星卫星':'土星卫星',source:p.source,description:p.description + ' 适配目标会数字放大，表面细节不代表望远镜实际分辨率。'}])),
  'asteroid-belt': {title:'小行星带 · 谷神星周边',anchor:'ceres',radius:470,field:true,defaultFovDeg:3,group:'小行星带',members:['ceres'],source:'https://science.nasa.gov/mission/dawn/faq/',description:'把视线指向谷神星附近的主带天区。小行星带绝大多数是空旷空间，望远镜不会看到一堵岩石墙。这里仅示意稀疏的运动光点；选择谷神星或灶神星可查看放大的表面。背景恒星和未命名小行星为教学样本。'},
  ...Object.fromEntries([...minors].map(([id,p]) => [id,{title:p.name,radius:p.radiusKm,group:'小行星带',source:p.source,description:p.description + ' 自动适配为数字放大，未模拟仪器的分辨率。'}])),
};
export const SOLAR_OBSERVATION_IDS = Object.keys(SOLAR_OBSERVATION_TARGETS);
export const OBSERVATION_POINTING_SOURCES = {
  webb:'https://jwst-docs.stsci.edu/methods-and-roadmaps/jwst-moving-target-observations/jwst-moving-target-supporting-technical-information/moving-target-field-of-regard',
  hubble:'https://hst-docs.stsci.edu/stisihb/chapter-2-special-considerations-for-cycle-34/2-6-scheduling-efficiency-and-visit-orbit-limits',
};

/** All values are geocentric km in the app's ecliptic coordinate system. */
export function addSolarObservationPositions(state, positions) {
  const days = Number.isFinite(state.days) ? state.days : 0;
  const sun = positions.sun;
  for (const [id,p] of planets) {
    const current = state.ephemeris?.planets[id];
    const point = current ? new T.Vector3(...current).multiplyScalar(SUN_DISTANCE)
      : new T.Vector3(p.meanAu*Math.cos(phases[id]+TAU*wrap(days,p.periodDays)/p.periodDays),0,-p.meanAu*Math.sin(phases[id]+TAU*wrap(days,p.periodDays)/p.periodDays)).applyQuaternion(orbitalPlaneRotation(id)).multiplyScalar(SUN_DISTANCE);
    positions[id] = point.add(sun);
  }
  for (const [id,p] of moons) {
    // Same teaching phases/plane as the shared solar-system companion layer.
    positions[id] = new T.Vector3(...moonPositionKm(p,days)).applyAxisAngle(new T.Vector3(0,0,1),tilt[p.parent]*DEG).add(positions[p.parent]);
  }
  for (const [id,p] of minors) positions[id] = cometOrbitPoint(p,cometEccentricAnomaly(p,days)).multiplyScalar(SUN_DISTANCE).add(sun);
  for (const [id,p] of Object.entries(SOLAR_OBSERVATION_TARGETS)) if (p.anchor) positions[id] = positions[p.anchor].clone();
  return positions;
}

function proceduralMap(id) {
  const canvas=document.createElement('canvas');canvas.width=512;canvas.height=256;
  const ctx=canvas.getContext('2d'), data=ctx.createImageData(512,256);
  const tones={ceres:[[67,66,67],[175,172,167]],vesta:[[97,88,76],[201,185,157]]};
  const [dark,light]=tones[id];
  for(let y=0;y<256;y++) for(let x=0;x<512;x++){
    const u=x/512*TAU,v=(y/256-.5)*Math.PI;
    const rock=.5+.2*Math.sin(u*6+Math.sin(v*8)*1.5)*Math.cos(v*10)+.1*Math.sin(u*21-v*17);
    const rgb=dark.map((c,k)=>c+(light[k]-c)*rock);
    const n=(y*512+x)*4;rgb.forEach((c,k)=>data.data[n+k]=c);data.data[n+3]=255;
  }
  ctx.putImageData(data,0,0);
  let seed=47;const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  for(let i=0;i<180;i++){const x=rand()*512,y=rand()*256,r=1+rand()**3*14;
    const g=ctx.createRadialGradient(x-r*.2,y-r*.3,.2,x,y,r);g.addColorStop(0,'#17161c55');g.addColorStop(.65,'#22222970');g.addColorStop(.82,'#e6dbbc70');g.addColorStop(1,'#b3b1a900');ctx.fillStyle=g;ctx.fillRect(x-r,y-r,r*2,r*2);}
  if(id==='ceres'){ctx.fillStyle='#eee5d2';ctx.beginPath();ctx.ellipse(285,113,4,2,0,0,TAU);ctx.fill();}
  const map=new T.CanvasTexture(canvas);map.colorSpace=T.SRGBColorSpace;return map;
}
export function createSolarObservationBodies() {
  const records = {};
  const sphere = new T.SphereGeometry(1, 96, 64);
  for (const id of [...planetIds, ...moonIds, ...minors.keys()]) {
    const group = new T.Group(), axis = new T.Group();
    group.add(axis);
    const light = new T.Vector3();
    const preview = minors.has(id) ? proceduralMap(id) : null;
    const body = planets.get(id) ?? moons.get(id) ?? minors.get(id);
    const material = planetMaterial(id, preview, light, body.color);
    const surface = new T.Mesh(sphere, material);
    axis.add(surface);
    shapePlanet(surface, id);
    if (id === 'vesta') surface.scale.set(1.08, .86, 1.05);
    if (planetIds.includes(id)) axis.rotation.z = tilt[id] * DEG;
    if (id === 'saturn' || id === 'uranus') axis.add(planetRings(id, light));
    records[id] = {group, surface, light, visible:false};
  }
  const relative = new T.Vector3();
  return {
    objects: Object.fromEntries(Object.entries(records).map(([id,r]) => [id, r.group])),
    update(frame) {
      for (const [id, record] of Object.entries(records)) {
        const {group, surface, light} = record;
        if (group.visible && !record.visible) loadPlanetDetail(id, surface.material);
        record.visible = group.visible;
        if (!record.visible) continue;
        light.copy(frame.positions.sun).sub(frame.positions[id]).normalize();
        if (moons.has(id)) {
          const parent = moons.get(id).parent;
          relative.copy(frame.positions[id]).sub(frame.positions[parent]);
          surface.rotation.y = Math.atan2(relative.x, relative.z) + Math.PI;
        } else {
          surface.rotation.y = TAU * frame.days / (spin[id] ?? minors.get(id).spinDays);
        }
      }
    },
  };
}

/** Pixel-space labels, kept separate from physical angular sizes. */
export function observationLabelPlacement(x, y, radius, row, width, height, occupied) {
  const boxWidth=110,boxHeight=28,minY=Math.min(76,height*.18),maxY=Math.max(minY,height-88-boxHeight);
  const base=(row%2?1:-1)*(Math.min(50,radius)+18);
  const candidates=[];
  for(const dy of [base,-base,...Array.from({length:7},(_,i)=>(i+1)*32+Math.abs(base)).flatMap(v=>[v,-v])]){
    for(const dx of [18,-18,78,-78,138,-138]){
      const left=T.MathUtils.clamp(x+dx-boxWidth/2,6,Math.max(6,width-boxWidth-6));
      const top=T.MathUtils.clamp(y+dy-boxHeight/2,minY,maxY);
      const rect={x:left,y:top,width:boxWidth,height:boxHeight};
      const overlap=occupied.reduce((sum,r)=>sum+Math.max(0,Math.min(left+boxWidth+4,r.x+r.width)-Math.max(left-4,r.x))*Math.max(0,Math.min(top+boxHeight+4,r.y+r.height)-Math.max(top-4,r.y)),0);
      candidates.push({rect,overlap,dx:left+boxWidth/2-x,dy:top+boxHeight/2-y});
      if(overlap===0){occupied.push(rect);return candidates.at(-1);}
    }
  }
  candidates.sort((a,b)=>a.overlap-b.overlap);occupied.push(candidates[0].rect);return candidates[0];
}
