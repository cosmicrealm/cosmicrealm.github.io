import {updateOrbit} from './camera-frame.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {EXPEDITION_TARGETS, expeditionAt} from './planet-mission-data.js';
export {EXPEDITION_TARGETS, expeditionAt} from './planet-mission-data.js';

// Spatial distances, spacecraft size and phase durations are deliberately
// separated here: this is a historical engineering illustration, not ephemerides.
export const EXPEDITION_MARKERS = [
  {id: 'expedition-primary', name: '探测目标', color: '#f7c592'},
  {id: 'expedition-craft', name: '探测器', color: '#80edff'},
  {id: 'expedition-moon', name: '卫星', color: '#ffc97b'},
  {id: 'expedition-probe', name: '下降探测器', color: '#c8a4ff'},
  {id: 'expedition-site', name: '科学目标', color: '#ffe19a'},
  {id: 'expedition-route', name: '任务阶段示意 · 距离与模型放大', color: '#a6bacd'},
];
const TAU = Math.PI * 2;
const v = (x=0,y=0,z=0) => new T.Vector3(x,y,z);
const lerp = T.MathUtils.lerp;
const clamp = T.MathUtils.clamp;
const smooth = T.MathUtils.smoothstep;
const mat = (color, extra={}) => new T.MeshStandardMaterial({color, roughness:.54, metalness:.16, ...extra});
const palettes = {gold:mat('#d5ad57',{metalness:.75,roughness:.37}), silver:mat('#d9e4ef',{metalness:.68,roughness:.29}), dark:mat('#222b36'), blue:mat('#193e79',{metalness:.6,roughness:.3}), wheel:mat('#27272a',{roughness:.9})};
function mesh(geometry, material, parent, xyz=[0,0,0]) {
  const object = new T.Mesh(geometry, material); object.position.set(...xyz); parent.add(object); return object;
}
function box(parent, size, xyz, material) {return mesh(new T.BoxGeometry(...size), material, parent, xyz);}
function rod(parent, a, b, radius=.035, material=palettes.silver) {
  const A=v(...a),B=v(...b),length=A.distanceTo(B);
  const object=mesh(new T.CylinderGeometry(radius,radius,length,8),material,parent);
  object.position.copy(A).add(B).multiplyScalar(.5);
  object.quaternion.setFromUnitVectors(v(0,1,0),B.sub(A).normalize()); return object;
}
function line(parent, points, color='#76cfe2', opacity=.7) {
  const object=new T.Line(new T.BufferGeometry().setFromPoints(points),new T.LineBasicMaterial({color,transparent:true,opacity,depthWrite:false}));parent.add(object);return object;
}
function orbit(parent, rx, rz, color, incline=0, offset=[0,0,0]) {
  const points=Array.from({length:193},(_,i)=>v(rx*Math.cos(i*TAU/192),0,rz*Math.sin(i*TAU/192)));
  const path=line(parent,points,color,.38);path.rotation.z=incline;path.position.set(...offset);return path;
}
function random(seed) {let a=seed;return()=>{a=(Math.imul(1664525,a)+1013904223)>>>0;return a/4294967296;};}
function basicScene(surface=false) {
  const scene=new T.Scene();scene.background=new T.Color(surface?'#20130f':'#050b17');
  scene.add(new T.AmbientLight(surface?'#df9e76':'#9bb6d0',surface?.8:.9));
  const key=new T.DirectionalLight('#fff1d6',3.2);key.position.set(-8,10,8);scene.add(key);
  const fill=new T.DirectionalLight('#88b8ff',1.0);fill.position.set(8,3,-7);scene.add(fill);
  if (!surface) {
    const rand=random(42),pts=[],cols=[];
    for(let i=0;i<950;i++) {const a=rand()*TAU,z=rand()*2-1,r=Math.sqrt(1-z*z);pts.push(65*r*Math.cos(a),65*z,65*r*Math.sin(a));const c=.3+rand()*.65;cols.push(c*.8,c*.89,c);}
    const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pts,3));g.setAttribute('color',new T.Float32BufferAttribute(cols,3));scene.add(new T.Points(g,new T.PointsMaterial({size:1.3,sizeAttenuation:false,vertexColors:true,transparent:true,opacity:.75,depthWrite:false})));
  }
  return scene;
}
function gasTexture(type) {
  const canvas=document.createElement('canvas');canvas.width=1024;canvas.height=512;const ctx=canvas.getContext('2d');
  const colors=type==='saturn'?['#bda173','#cfb78a','#dac79d','#bca27d','#eee0b4']:['#9c705c','#dec9ad','#ad7a63','#ece0bf','#be9b7f'];
  const rand=random(type==='saturn'?96:58);
  for(let y=0;y<512;y++) {
    const band=Math.floor(y/(type==='saturn'?17:25));ctx.fillStyle=colors[(band+Math.floor(Math.sin(y*.05)*2)+20)%colors.length];ctx.fillRect(0,y,1024,1);
    ctx.globalAlpha=.1+rand()*.1;ctx.fillStyle=rand()>.5?'#ffffff':'#402c29';
    for(let x=0;x<1024;x+=6) ctx.fillRect(x,y,6,Math.sin(x*.025+y*.02)*2+2);ctx.globalAlpha=1;
  }
  if(type==='jupiter') {
    ctx.save();ctx.translate(700,321);ctx.rotate(-.08);
    for(let i=0;i<16;i++){ctx.fillStyle=['#8d5341','#ae6b48','#c58a61','#cb9970'][i%4];ctx.beginPath();ctx.ellipse(0,0,66-i*3.3,25-i*1.2,0,0,TAU);ctx.fill();}ctx.restore();
  }
  const map=new T.CanvasTexture(canvas);map.colorSpace=T.SRGBColorSpace;return map;
}
function gasPlanet(scene,type,radius) {
  const group=new T.Group();scene.add(group);const sphere=mesh(new T.SphereGeometry(radius,72,48),mat('#ffffff',{map:gasTexture(type),roughness:.94,metalness:0}),group);
  if(type==='saturn') {
    for(const [a,b,c,opacity] of [[1.26,1.51,'#ae9b7a',.65],[1.55,1.97,'#e5d5ae',.92],[2.04,2.29,'#c2b396',.74]]) {
      const ring=mesh(new T.RingGeometry(radius*a,radius*b,192),mat(c,{roughness:.95,metalness:0,side:T.DoubleSide,transparent:true,opacity}),group);ring.rotation.x=-Math.PI/2;
    }
    for(let i=0;i<20;i++)orbit(group,radius*(1.3+i*.049),radius*(1.3+i*.049),'#645744');
    group.rotation.z=.42;
  }
  return {group,sphere};
}
function solarPanel(parent,w,h,x=0,y=0,z=0) {
  const panel=box(parent,[w,.055,h],[x,y,z],palettes.silver);
  box(parent,[w-.05,.06,h-.05],[x,y+.016,z],palettes.blue);
  for(let i=1;i<7;i++)box(parent,[.009,.008,h-.04],[x-w/2+i*w/7,y+.052,z],palettes.silver);
  for(let i=1;i<4;i++)box(parent,[w-.04,.008,.009],[x,y+.053,z-h/2+i*h/4],palettes.silver);
  return panel;
}
function dish(parent,r=.58,xyz=[0,1,0]) {
  const group=new T.Group();group.position.set(...xyz);parent.add(group);
  const surface=mesh(new T.SphereGeometry(r,32,12,0,TAU,0,.72),palettes.silver,group);surface.rotation.x=Math.PI;
  rod(group,[-r*.63,-.15,0],[0,.34,0],.015);rod(group,[r*.63,-.15,0],[0,.34,0],.015);rod(group,[0,-.15,r*.63],[0,.34,0],.015);
  mesh(new T.SphereGeometry(.05,10,8),palettes.gold,group,[0,.35,0]);return group;
}
function orbiter(type) {
  const group=new T.Group();
  if(type==='juno') {
    mesh(new T.CylinderGeometry(.4,.4,.56,6),palettes.gold,group);
    dish(group,.39,[0,.61,0]);
    for(let i=0;i<3;i++) {
      const wing=new T.Group();wing.rotation.y=i*TAU/3;group.add(wing);
      rod(wing,[.25,0,0],[1.5,0,0],.035);
      solarPanel(wing,1.53,.56,1.25,0,0);
      solarPanel(wing,.72,.56,2.39,0,0);
    }
  } else {
    mesh(new T.CylinderGeometry(.41,.48,1.03,12),palettes.gold,group);
    box(group,[.63,.38,.58],[0,-.55,0],palettes.dark);
    dish(group,.74,[0,.98,0]);
    for(let i=0;i<3;i++) {
      const a=i*TAU/3;const end=[Math.cos(a)*.94,-.45,Math.sin(a)*.94];rod(group,[0,-.1,0],end,.055);
      const rtg=mesh(new T.CylinderGeometry(.12,.12,.39,12),palettes.dark,group,end);rtg.rotation.z=.55;
      for(let k=0;k<5;k++){const fin=mesh(new T.CylinderGeometry(.165,.165,.022,12),palettes.silver,rtg,[0,k*.07-.14,0]);}
    }
    rod(group,[.2,.1,0],[1.9,.27,0],.025);box(group,[.24,.22,.24],[1.9,.27,0],palettes.dark);
    rod(group,[-.14,.4,0],[-.8,1.8,-.15],.016);
    if(type==='cassini')mesh(new T.SphereGeometry(.28,24,14,0,TAU,0,Math.PI*.7),palettes.gold,group,[.53,-.08,0]);
  }
  return group;
}
function descentProbe(parachute=true) {
  const group=new T.Group();mesh(new T.SphereGeometry(.26,24,14,0,TAU,0,Math.PI*.66),palettes.gold,group);
  mesh(new T.CylinderGeometry(.23,.16,.14,20),palettes.silver,group,[0,-.1,0]);
  const chute=new T.Group();group.add(chute);
  if(parachute){const cap=mesh(new T.SphereGeometry(.63,32,12,0,TAU,0,Math.PI/2),mat('#efe3c4',{side:T.DoubleSide}),chute,[0,1.12,0]);for(let i=0;i<8;i++){const a=i*TAU/8;rod(chute,[.18*Math.cos(a),0,.18*Math.sin(a)],[.62*Math.cos(a),1.12,.62*Math.sin(a)],.006,palettes.silver);}}
  return {group,chute};
}
function marker(id,name,position,visible=true,offset=[10,-24]) {return {id,name,position,visible,offset};}
function saturnScene() {
  const scene=basicScene(),planet=gasPlanet(scene,'saturn',1.75);planet.group.position.set(-2.8,0,0);
  const craft=orbiter('cassini');craft.scale.setScalar(.42);scene.add(craft);
  const moon=mesh(new T.SphereGeometry(.87,48,32),mat('#d8a15b',{roughness:.97,metalness:0}),scene,[4.2,.1,0]);
  const haze=mesh(new T.SphereGeometry(.905,48,32),new T.MeshBasicMaterial({color:'#dfb36a',transparent:true,opacity:.12,side:T.BackSide}),scene,[4.2,.1,0]);
  orbit(scene,3.9,2.4,'#77e7f3',.12,[-2.8,0,0]);
  const probe=descentProbe();probe.group.scale.setScalar(.64);scene.add(probe.group);
  const track=line(scene,[v(1.1,.9,.4),v(2.0,1.9,.2),v(4.2,1.9,0),v(4.2,.94,0)],'#c4a6ff',.64);
  const plume=mesh(new T.ConeGeometry(.16,.9,16),new T.MeshBasicMaterial({color:'#ffaf60',transparent:true,opacity:.6}),craft,[0,-1.18,0]);plume.rotation.z=Math.PI;
  return {scene,width:14.5,height:9.7,center:v(.4,0,0),direction:v(.15,.78,1.3),update(m){
    const p=m.progress;planet.sphere.rotation.y=p*3;
    const a=-.6+p*TAU*2.1;craft.position.set(-2.8+3.9*Math.cos(a),.45*Math.sin(a),2.4*Math.sin(a));craft.rotation.set(.15,p*6,.22);
    if(p>.75){const t=smooth(p,.75,1);craft.position.lerp(v(-2.8,1.78,.05),t);craft.scale.setScalar(lerp(.42,.16,t));}
    else craft.scale.setScalar(.42);
    plume.visible=p>.94;craft.visible=p<.999;
    probe.group.visible=p>=.25&&p<=.72;track.visible=p>=.25&&p<=.75;
    const t=clamp((p-.25)/.25,0,1);probe.group.position.set(lerp(1.1,4.2,t),lerp(2.4,1.06,t),.25);
    probe.chute.visible=t>.65&&p<.5;probe.group.rotation.y=p*2;
    return [marker('expedition-primary','土星 · 主环系',v(-2.8,1.82,0)),marker('expedition-craft',p>.93?'卡西尼 · 终章大气层进入':'卡西尼轨道器',craft.position,craft.visible),marker('expedition-moon','土卫六 · 泰坦',v(4.2,-.83,0),true,[10,12]),marker('expedition-probe',p>=.5?'惠更斯 · 着陆':'惠更斯 · 分离与下降',probe.group.position,probe.group.visible),marker('expedition-site','泰坦大气与表面',v(4.2,.92,0),p>.5&&p<.76),marker('expedition-route','任务阶段示意 · 土星 / 泰坦非等比例',v(-3,-2.2,2.5),true,[-75,15])];
  }};
}
function jupiterScene(type) {
  const scene=basicScene(),planet=gasPlanet(scene,'jupiter',2.08);planet.group.position.x=-1.6;
  const craft=orbiter(type);craft.scale.setScalar(type==='juno'?.44:.46);scene.add(craft);
  const moon=mesh(new T.SphereGeometry(.55,36,24),mat(type==='juno'?'#b0a391':'#e1d7b1',{roughness:.95,metalness:0}),scene,[4.5,0,0]);
  // Dark streaks suggest fractured icy terrain without claiming mapped imagery.
  const scars=new T.Group();moon.add(scars);for(let i=0;i<9;i++){const points=[];for(let j=0;j<24;j++){const a=j*.07-1;points.push(v(.556*Math.cos(a)*Math.cos(i*.6),.556*Math.sin(a),.556*Math.cos(a)*Math.sin(i*.6)));}line(scars,points,'#716960',.5);}
  const trajectory=orbit(scene,3.5,type==='juno'?4.4:2.8,'#82e7f5',type==='juno'?Math.PI/2:.18,[-1.6,0,0]);
  const probe=descentProbe();probe.group.scale.setScalar(.5);scene.add(probe.group);
  return {scene,width:12.7,height:11.7,center:v(.2,0,0),direction:v(.2,.46,1.25),update(m){
    const p=m.progress,a=-1.1+p*TAU*3;planet.sphere.rotation.y=-.8+p*3.4;
    if(type==='juno'){craft.position.set(-1.6+.5*Math.cos(a),3.6*Math.cos(a),4.0*Math.sin(a));craft.rotation.set(.5,p*10,.25);}
    else {craft.position.set(-1.6+3.55*Math.cos(a),.5*Math.cos(a),2.8*Math.sin(a));craft.rotation.set(.2,p*7,.3);if(p>.75)craft.position.lerp(v(-1.6,2.08,0),smooth(p,.75,1));}
    craft.visible=type==='juno'||p<.999;
    probe.group.visible=type==='galileo'&&p<=.43;
    const t=clamp(p/.32,0,1);probe.group.position.set(-1.1,lerp(3.8,1.75,t),1.0);probe.chute.visible=t>.28;probe.group.rotation.z=-.13;
    const moonName=m.event.id==='io'?'木卫一 · 艾奥':m.event.id==='ganymede'?'木卫三 · 盖尼米德':'木卫二 · 欧罗巴';
    moon.visible=type==='galileo'&&p>.4&&p<.8||type==='juno'&&p>=.5;
    moon.material.color.set(m.event.id==='io'?'#d2a94c':'#c9c0a5');
    if(type==='juno'&&p>=.75)moon.rotation.y=p*4;
    return [marker('expedition-primary','木星 · 云带与大红斑',v(-1.6,2.12,0)),marker('expedition-craft',type==='juno'?'朱诺 · 三片太阳翼 / 极轨':'伽利略轨道器',craft.position,craft.visible),marker('expedition-moon',moonName,moon.position,moon.visible,[10,15]),marker('expedition-probe','伽利略大气探测器',probe.group.position,probe.group.visible),marker('expedition-site',type==='juno'?'极区大气与磁场':'探测木星大气',v(-1.1,1.9,1.1),type==='juno'&&p<.5||probe.group.visible),marker('expedition-route','任务阶段示意 · 卫星距离与飞船已放大',v(-1.4,-3.1,1),true,[-120,18])];
  }};
}
function roverModel() {
  const group=new T.Group(),wheels=[];
  box(group,[.98,.34,1.2],[0,.68,0],palettes.gold);
  box(group,[1.17,.15,1.27],[0,.92,0],palettes.silver);
  solarPanel(group,1.1,1.3,0,1.05,0);solarPanel(group,.68,1.15,-.9,1.04,0);solarPanel(group,.68,1.15,.9,1.04,0);
  for(const side of [-1,1]){
    rod(group,[side*.42,.73,.3],[side*.73,.45,-.17],.035);rod(group,[side*.73,.45,-.17],[side*.73,.32,-.83],.035);rod(group,[side*.73,.45,-.17],[side*.73,.32,.83],.035);
    for(const z of [-.83,0,.83]){
      const wheel=mesh(new T.CylinderGeometry(.26,.26,.2,20),palettes.wheel,group,[side*.83,.3,z]);wheel.rotation.z=Math.PI/2;wheels.push(wheel);
      const hub=mesh(new T.CylinderGeometry(.11,.11,.212,12),palettes.silver,wheel);for(let i=0;i<12;i++){const tread=box(wheel,[.23,.215,.023],[Math.cos(i*TAU/12)*.25,0,Math.sin(i*TAU/12)*.25],palettes.dark);tread.rotation.y=-i*TAU/12;}
    }
  }
  rod(group,[.22,1.1,-.4],[.22,1.98,-.4],.048);
  const head=box(group,[.54,.23,.27],[.22,2.02,-.4],palettes.silver);
  for(const x of [-.13,.14]){const eye=mesh(new T.CylinderGeometry(.073,.073,.05,16),palettes.dark,head,[x,0,-.15]);eye.rotation.x=Math.PI/2;}
  rod(group,[-.42,.68,-.55],[-.55,.36,-1.04],.045);rod(group,[-.55,.36,-1.04],[-.2,.25,-1.25],.04);box(group,[.26,.14,.22],[-.2,.25,-1.25],palettes.silver);
  dish(group,.26,[-.37,1.28,.38]);rod(group,[.49,1.05,.49],[.49,1.57,.49],.02);
  return {group,wheels,head};
}
function terrainHeight(x,z) {return .08*Math.sin(x*.8)*Math.cos(z*.9)+.035*Math.sin(x*2+z);}
function marsScene(type) {
  const scene=basicScene(true);scene.fog=new T.Fog('#381f16',19,55);
  const geo=new T.PlaneGeometry(30,24,80,64);geo.rotateX(-Math.PI/2);
  const pos=geo.attributes.position;for(let i=0;i<pos.count;i++)pos.setY(i,terrainHeight(pos.getX(i),pos.getZ(i)));geo.computeVertexNormals();
  const ground=mesh(geo,mat('#9d6041',{roughness:1,metalness:0}),scene);const rand=random(type==='spirit'?59:81);
  for(let i=0;i<150;i++){
    const x=(rand()-.5)*28,z=(rand()-.5)*22;if(Math.abs(x)<6&&Math.abs(z)<1)continue;
    const s=.05+rand()*.38;const rock=mesh(new T.DodecahedronGeometry(s,0),mat(i%4?'#82533b':'#b08a6d',{roughness:1,metalness:0}),scene,[x,terrainHeight(x,z)+s*.4,z]);rock.scale.set(1.4,.7,1);rock.rotation.set(rand(),rand()*TAU,rand());
  }
  for(let i=0;i<16;i++){
    const x=-18+i*2.5,z=-11-rand()*5;const hill=mesh(new T.ConeGeometry(2.8+rand()*2,1+rand()*2.3,7),mat('#80503a',{roughness:1,metalness:0}),scene,[x,.5,z]);hill.rotation.y=rand()*TAU;
  }
  const routePoints=[v(-4.9,0,1.5),v(-2.4,0,.1),v(-.2,0,1.15),v(2.7,0,-.65),v(4.6,0,-1.5)];
  const route=new T.CatmullRomCurve3(routePoints);const pathPoints=route.getPoints(180).map(p=>p.setY(terrainHeight(p.x,p.z)+.025));
  const fullRoute=line(scene,pathPoints,'#d6b793',.26),driven=line(scene,pathPoints,'#8ce6ed',.9);
  const stations=routePoints.map((point,i)=>{
    const disc=mesh(new T.RingGeometry(.2,.26,36),new T.MeshBasicMaterial({color:i===0?'#e1cf9d':'#8ce6ed',side:T.DoubleSide,transparent:true,opacity:.64}),scene,[point.x,terrainHeight(point.x,point.z)+.035,point.z]);disc.rotation.x=-Math.PI/2;return disc;
  });
  const scienceRock=mesh(new T.DodecahedronGeometry(.57,1),mat('#a78a70',{roughness:1,metalness:0}),scene,[0,.35,.3]);scienceRock.scale.set(1.65,.5,1.1);
  const rover=roverModel();scene.add(rover.group);rover.group.scale.setScalar(.68);
  // Two discrete wheel tracks reinforce locomotion without hiding the rover.
  const tracks=[-.46,.46].map(offset=>line(scene,pathPoints.map((p,i)=>{const tangent=route.getTangent(i/180);return p.clone().add(v(-tangent.z,0,tangent.x).multiplyScalar(offset));}),'#563c2d',.9));
  return {scene,width:14.5,height:9,center:v(0,.7,0),direction:v(.4,.72,1.1),update(m){
    const p=type==='spirit'?Math.min(m.progress,.75):m.progress,point=route.getPoint(p),tangent=route.getTangent(p);point.y=terrainHeight(point.x,point.z)+.04;rover.group.position.copy(point);rover.group.rotation.y=Math.atan2(-tangent.x,-tangent.z);
    rover.wheels.forEach(w=>w.rotation.x=-p*42);rover.head.rotation.y=Math.sin(p*TAU*3)*.32;
    const n=Math.max(2,Math.ceil(p*180)+1);driven.geometry.setDrawRange(0,n);tracks.forEach(track=>track.geometry.setDrawRange(0,n));
    stations.forEach((s,i)=>s.material.opacity=p>=i/4?.8:.25);
    const eventIndex=Math.min(4,Math.floor(p*4+.001));const site=routePoints[eventIndex].clone();site.y=terrainHeight(site.x,site.z);
    scienceRock.position.set(site.x+.8,terrainHeight(site.x+.8,site.z)+.2,site.z-.4);
    return [marker('expedition-primary',type==='spirit'?'火星 · 古谢夫陨石坑':'火星 · 子午线高原',v(-4.5,.3,-3),true,[-35,-15]),marker('expedition-craft',type==='spirit'?'勇气号 · 六轮太阳能火星车':'机遇号 · 六轮太阳能火星车',rover.group.position.clone().add(v(0,1.55,0)),true),marker('expedition-site',m.event.name,scienceRock.position.clone().add(v(0,.4,0)),true,[15,18]),marker('expedition-route','行驶路径与地形为示意 · 浅蓝为已行驶',v(0,.05,3.3),true,[-135,12]),marker('expedition-moon','',v(),false),marker('expedition-probe','',v(),false)];
  }};
}

export function createPlanetMissions(renderer,canvas,maps) {
  const camera=new T.OrthographicCamera(-8,8,6,-6,.01,180);
  const controls=new OrbitControls(camera,canvas);controls.enabled=false;controls.enableDamping=true;controls.dampingFactor=.1;controls.minZoom=.45;controls.maxZoom=6;
  const scenes=new Map(),projected=v();let active=null,lastId='',resetPending=true;
  function frame(state,w,h,force=false){
    const metrics=expeditionAt(state.expeditionTarget,state.expeditionProgress);const id=metrics.target.id;
    if(!scenes.has(id))scenes.set(id,id==='cassini'?saturnScene():id==='spirit'||id==='opportunity'?marsScene(id):jupiterScene(id));
    active=scenes.get(id);const marks=active.update(metrics),span=Math.max(active.width,active.height*w/h);
    camera.left=-span/2;camera.right=span/2;camera.top=span*h/w/2;camera.bottom=-camera.top;
    if(force||resetPending||lastId!==id){controls.enableDamping=false;controls.update();camera.position.copy(active.center).addScaledVector(active.direction.clone().normalize(),28);camera.zoom=1;controls.target.copy(active.center);camera.lookAt(active.center);controls.update();controls.enableDamping=true;resetPending=false;}
    lastId=id;camera.updateProjectionMatrix();updateOrbit(controls, state);return {metrics,marks};
  }
  return {
    setEnabled(enabled){controls.enabled=enabled;if(!enabled)resetPending=true;},
    setInteraction(mode){const pan=mode==='pan';controls.enablePan=pan;controls.mouseButtons.LEFT=pan?T.MOUSE.PAN:T.MOUSE.ROTATE;controls.touches.ONE=pan?T.TOUCH.PAN:T.TOUCH.ROTATE;},
    zoom(factor){camera.zoom=clamp(camera.zoom*factor,controls.minZoom,controls.maxZoom);camera.updateProjectionMatrix();},
    reset(state,w,h){frame(state,w,h,true);},
    render(state,w,h){const {metrics,marks}=frame(state,w,h);renderer.render(active.scene,camera);return {metrics,scale:null,markers:marks.map(m=>{projected.copy(m.position).project(camera);return {...m,position:undefined,x:(1+projected.x)*w/2,y:(1-projected.y)*h/2,visible:m.visible&&Math.abs(projected.x)<.98&&Math.abs(projected.y)<.94&&projected.z>-1&&projected.z<1};})};},
  };
}
