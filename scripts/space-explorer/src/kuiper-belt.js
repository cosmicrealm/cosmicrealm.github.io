import {updateOrbit} from './camera-frame.js';
import {addCelestialSky} from './celestial-sky.js';
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const AU = 149597870.7, TAU = Math.PI * 2, DEG = Math.PI / 180;
export const KUIPER_SOURCES = [
  {title: 'NASA · 柯伊伯带', href: 'https://science.nasa.gov/solar-system/kuiper-belt/facts/'},
  {title: 'NASA · 冥王星', href: 'https://science.nasa.gov/dwarf-planets/pluto/facts/'},
  {title: 'NASA · Arrokoth', href: 'https://science.nasa.gov/solar-system/kuiper-belt/arrokoth-2014-mu69/facts/'},
  {title: 'NASA · 海王星', href: 'https://science.nasa.gov/neptune/facts/'},
];
export const KUIPER_TARGETS = [
  {id:'all', name:'柯伊伯带全景', description:'海王星轨道以外约 30–50 AU 的冰质小天体区域，保留了太阳系早期形成的物质。光从太阳到这里要走约 4–7 小时。带内有倾斜、偏心和共振轨道；粒子仅表示分布，数量、亮度与尺寸均为教学示意。', source:KUIPER_SOURCES[0].href},
  {id:'pluto', name:'冥王星与卡戎', description:'冥王星约 248 年绕太阳一圈，轨道倾斜约 17°。它与卡戎每约 6.39 天绕共同质心一周，并相互潮汐锁定；质心在冥王星表面之外。此处用局部尺度放大查看双体系统。表面纹理为概念渲染。', source:KUIPER_SOURCES[1].href},
  {id:'arrokoth', name:'Arrokoth 接触双体', description:'平均位于约 44.6 AU，两个扁平的叶瓣通过细颈相连。新视野号于 2019 年元旦飞掠，帮助我们认识原始小天体如何温和聚合。模型约 36 km 长，形状、颜色及自转姿态为概念重建。', source:KUIPER_SOURCES[2].href},
  {id:'neptune', name:'海王星 · 外侧行星', description:'海王星平均距离太阳约 30 AU，约 165 年完成一次公转。它的引力塑造了许多柯伊伯带天体的轨道。冥王星每绕太阳两圈，海王星约绕三圈，这称为 3∶2 轨道共振。', source:KUIPER_SOURCES[3].href},
];
export const KUIPER_FACTS = {range:'主带约 30–50 AU', period:'冥王星约 248 年 / 海王星约 165 年', model:'开普勒教学轨道；初相位为示意，不是实时星历。', particles:'粒子表示轨道分布，不代表实际数量、间距或大小。', scale:'真实模式使用共同距离尺度；圆形定位符不代表天体大小。演示模式压缩日心距离并放大天体。'};
export const KUIPER_MARKERS = [
  {id:'kuiper-sun',name:'太阳',color:'#ffe0a0',offset:[9,11]},
  {id:'kuiper-neptune',name:'海王星',color:'#8cc9ff',target:'neptune',offset:[12,-28]},
  {id:'kuiper-pluto',name:'冥王星',color:'#f1c6a0',target:'pluto',offset:[12,-28]},
  {id:'kuiper-charon',name:'卡戎',color:'#c4c7d4',target:'pluto',offset:[12,-28]},
  {id:'kuiper-arrokoth',name:'Arrokoth',color:'#e5a18e',target:'arrokoth',offset:[12,-28]},
  {id:'kuiper-inner',name:'30 AU · 主带内侧',color:'#bdabea',offset:[8,10]},
  {id:'kuiper-outer',name:'50 AU · 主带外侧',color:'#bdabea',offset:[8,10]},
  {id:'kuiper-barycenter',name:'共同质心',color:'#83e2de',offset:[10,12]},
];
const ELEMENTS = {
  neptune:{a:30.07,e:.0086,i:1.77,node:132,phase:.32,period:60190,radius:24622},
  pluto:{a:39.48,e:.2488,i:17.16,node:110,phase:2.12,period:90560,radius:1188.3},
  arrokoth:{a:44.6,e:.042,i:2.45,node:159,phase:4.04,period:108800,radius:18},
};
function seeded(seed=319) {return () => {seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};}
function radial(radius,real) {return real?radius:Math.sqrt(radius)*8;}
function orbit(el,days,real,out=new T.Vector3(),phaseOverride) {
  const mean=phaseOverride ?? ((el.phase + TAU*days/el.period)%TAU);
  let ecc=mean;for(let k=0;k<7;k++) ecc-=(ecc-el.e*Math.sin(ecc)-mean)/(1-el.e*Math.cos(ecc));
  out.set(el.a*(Math.cos(ecc)-el.e),0,el.a*Math.sqrt(1-el.e*el.e)*Math.sin(ecc));
  out.applyAxisAngle(new T.Vector3(1,0,0),el.i*DEG).applyAxisAngle(new T.Vector3(0,1,0),el.node*DEG);
  return out.multiplyScalar(radial(out.length(),real)/out.length());
}
function texture(type) {
  const canvas=document.createElement('canvas');canvas.width=512;canvas.height=256;
  const ctx=canvas.getContext('2d'), data=ctx.createImageData(512,256),random=seeded(type==='neptune'?24:19);
  for(let y=0;y<256;y++) for(let x=0;x<512;x++) {
    const u=x/512*TAU,v=y/256*Math.PI;
    const wave=Math.sin(u*5+Math.sin(v*8)*2)*Math.cos(v*9)+Math.sin(u*12+v*15)*.3+(random()-.5)*.17;
    const off=(y*512+x)*4;
    let c=type==='neptune'?[65+wave*10+Math.sin(v*31)*8,120+wave*14+Math.sin(v*31)*10,185+wave*16]:type==='charon'?[136+wave*27,133+wave*23,131+wave*23]:type==='arrokoth'?[150+wave*22,89+wave*13,70+wave*12]:[183+wave*30,154+wave*25,125+wave*25];
    if(type==='pluto') {const dx=(x-275)/55,dy=(y-130)/40; if((dx*dx+dy*dy-1)**3-dx*dx*(-dy)**3<0)c=[224+wave*7,213+wave*7,193+wave*7];}
    if(type==='charon'&&y<40)c=c.map((q,i)=>q*(.58+y/120)+(i===0?13:0));
    for(let k=0;k<3;k++)data.data[off+k]=c[k];data.data[off+3]=255;
  }
  ctx.putImageData(data,0,0);const map=new T.CanvasTexture(canvas);map.colorSpace=T.SRGBColorSpace;return map;
}
function sphere(type) {return new T.Mesh(new T.SphereGeometry(1,48,32),new T.MeshStandardMaterial({map:texture(type),roughness:type==='neptune'?.87:1,metalness:0}));}
function line(points,color,opacity=.5) {return new T.Line(new T.BufferGeometry().setFromPoints(points),new T.LineBasicMaterial({color,transparent:true,opacity,depthWrite:false}));}
function locator(color) {
  const cv=document.createElement('canvas');cv.width=cv.height=64;const c=cv.getContext('2d');
  c.strokeStyle='white';c.lineWidth=2;c.beginPath();c.arc(32,32,17,0,TAU);c.stroke();
  c.globalAlpha=.6;c.beginPath();c.moveTo(8,32);c.lineTo(20,32);c.moveTo(44,32);c.lineTo(56,32);c.moveTo(32,8);c.lineTo(32,20);c.moveTo(32,44);c.lineTo(32,56);c.stroke();
  return new T.Sprite(new T.SpriteMaterial({map:new T.CanvasTexture(cv),color,transparent:true,depthTest:false,depthWrite:false}));
}
function belt() {
  const count=4300,random=seeded(),positions=new Float32Array(count*3),elements=new Float32Array(count*4),colors=new Float32Array(count*3);
  for(let k=0;k<count;k++) {
    const cold=random()<.68,a=cold?41+random()*7:30+random()*20;
    elements.set([a,random()*TAU,(cold?1.7:10)*DEG*(random()*2-1),random()*TAU],k*4);
    const color=new T.Color().setHSL(.69+random()*.07,.25+random()*.2,.55+random()*.3);colors.set([color.r,color.g,color.b],k*3);
  }
  const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.BufferAttribute(positions,3));geometry.setAttribute('orbital',new T.BufferAttribute(elements,4));geometry.setAttribute('color',new T.BufferAttribute(colors,3));
  const material=new T.ShaderMaterial({uniforms:{days:{value:0},real:{value:0},pixelRatio:{value:1}},vertexColors:true,transparent:true,depthWrite:false,blending:T.AdditiveBlending,
    vertexShader:`attribute vec4 orbital;uniform float days;uniform float real;uniform float pixelRatio;varying vec3 tint;void main(){float a=orbital.x;float phase=orbital.y+6.28318530718*days/(365.25*pow(a,1.5));float r=mix(sqrt(a)*8.,a,real);vec3 p=vec3(r*cos(phase),r*sin(phase)*sin(orbital.z),r*sin(phase)*cos(orbital.z));float co=cos(orbital.w),si=sin(orbital.w);p=vec3(p.x*co-p.z*si,p.y,p.x*si+p.z*co);gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);gl_PointSize=(1.1+fract(a)*1.5)*pixelRatio;tint=color;}`,
    fragmentShader:`varying vec3 tint;void main(){float d=length(gl_PointCoord-vec2(.5));if(d>.5)discard;float alpha=(1.-smoothstep(.03,.5,d))*.53;gl_FragColor=vec4(tint,alpha);#include <colorspace_fragment>}`.replace(';#include',';\n#include')});
  const points=new T.Points(geometry,material);points.frustumCulled=false;return points;
}

export function createKuiperBelt(renderer,canvas,maps,onTarget) {
  const scene=new T.Scene(),global=new T.Group(),local=new T.Group();scene.add(global,local);
  addCelestialSky(scene);
  const camera=new T.OrthographicCamera(-65,65,45,-45,.001,3000);
  const controls=new OrbitControls(camera,canvas);controls.enableDamping=true;controls.dampingFactor=.13;controls.enabled=false;controls.minZoom=.35;controls.maxZoom=80;
  scene.add(new T.AmbientLight('#c9d6f2',.35));const sunlight=new T.DirectionalLight('#fff0dd',3);sunlight.position.set(-40,30,60);scene.add(sunlight);const solarLight=new T.PointLight('#fff0dd',3,0,0);global.add(solarLight);
  const particles=belt();global.add(particles);
  const sun=new T.Mesh(new T.SphereGeometry(1,32,24),new T.MeshBasicMaterial({color:'#ffe4b2'}));global.add(sun);
  const bodies={},closeBodies={};for(const type of ['neptune','pluto','charon']) {bodies[type]=sphere(type);global.add(bodies[type]);closeBodies[type]=sphere(type);local.add(closeBodies[type]);}
  function arrokoth() {const group=new T.Group(),material=new T.MeshStandardMaterial({map:texture('arrokoth'),roughness:1});
    const a=new T.Mesh(new T.SphereGeometry(1,40,28),material),b=a.clone();a.scale.set(11,5,10);a.position.x=-7;b.scale.set(8.5,5.5,7.5);b.position.x=10.5;group.add(a,b);
    const neck=new T.Mesh(new T.SphereGeometry(1,24,16),new T.MeshStandardMaterial({color:'#c39a83',roughness:1}));neck.scale.set(2.5,3.1,4.2);neck.position.x=3;group.add(neck);return group;}
  bodies.arrokoth=arrokoth();global.add(bodies.arrokoth);closeBodies.arrokoth=arrokoth();local.add(closeBodies.arrokoth);
  const tracks={},boundaries=[];for(const [id,el] of Object.entries(ELEMENTS)) {tracks[id]=line(Array.from({length:361},(_,k)=>orbit(el,0,false,undefined,k/360*TAU)),id==='neptune'?'#6aabdb':id==='pluto'?'#d4a778':'#ca8b96',id==='arrokoth'?.32:.65);global.add(tracks[id]);}
  for(const radius of [30,50]) {const ring=line(Array.from({length:361},(_,k)=>new T.Vector3(Math.cos(k*TAU/360)*radial(radius,false),0,Math.sin(k*TAU/360)*radial(radius,false))),'#ad8fd3',.24);boundaries.push(ring);global.add(ring);}
  const binaryTrack=line(Array.from({length:181},(_,k)=>new T.Vector3(Math.cos(k*TAU/180)*17.47,0,Math.sin(k*TAU/180)*17.47)),'#aab5d4',.35);local.add(binaryTrack);
  const marks=new Map(KUIPER_MARKERS.map(item=>{const sprite=locator(item.color);sprite.renderOrder=10;scene.add(sprite);return[item.id,{...item,sprite}];}));
  const projected=new T.Vector3(),temp=new T.Vector3();let active=false,key='',previousWidth=0,previousHeight=0,currentMarkers=[],drag=null;
  canvas.addEventListener('pointerdown',e=>{if(active)drag={x:e.clientX,y:e.clientY};});
  canvas.addEventListener('pointerup',e=>{if(!active||!drag)return;const d=Math.hypot(e.clientX-drag.x,e.clientY-drag.y);drag=null;if(d>6||typeof onTarget!=='function')return;const rect=canvas.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;const pick=currentMarkers.filter(m=>m.target&&m.visible).sort((a,b)=>Math.hypot(a.x-x,a.y-y)-Math.hypot(b.x-x,b.y-y))[0];if(pick&&Math.hypot(pick.x-x,pick.y-y)<24)onTarget(pick.target);});
  const targetOf=state=>KUIPER_TARGETS.some(x=>x.id===state.kuiperTarget)?state.kuiperTarget:'all';
  function frame(state,width,height,force=false) {
    const target=targetOf(state),real=state.scaleMode==='real',nextKey=target+real,changed=nextKey!==key;
    if(!changed&&!force&&width===previousWidth&&height===previousHeight)return;
    const aspect=Math.max(.1,width/Math.max(1,height));const span=target==='all'?132:target==='pluto'?51:target==='neptune'?12:48;
    const w=Math.max(span,span*.76*aspect);camera.left=-w/2;camera.right=w/2;camera.top=w/aspect/2;camera.bottom=-w/aspect/2;
    if(changed||force) {controls.enableDamping=false;controls.update();controls.target.set(0,0,0);camera.position.set(0,span*.67,span*.97);camera.zoom=1;controls.enableDamping=true;}
    if(changed) {for(const [id,el] of Object.entries(ELEMENTS)) {const attr=tracks[id].geometry.attributes.position;for(let k=0;k<=360;k++){orbit(el,0,real,temp,k/360*TAU);attr.setXYZ(k,temp.x,temp.y,temp.z);}attr.needsUpdate=true;tracks[id].geometry.computeBoundingSphere();}boundaries.forEach((ring,i)=>{const r=radial(i===0?30:50,real),attr=ring.geometry.attributes.position;for(let k=0;k<=360;k++)attr.setXYZ(k,Math.cos(k*TAU/360)*r,0,Math.sin(k*TAU/360)*r);attr.needsUpdate=true;ring.geometry.computeBoundingSphere();});}
    key=nextKey;previousWidth=width;previousHeight=height;camera.updateProjectionMatrix();controls.update();
  }
  function place(id,point,visible=true) {const mark=marks.get('kuiper-'+id);mark.sprite.position.copy(point);mark.sprite.visible=visible;}
  return {
    setEnabled(value){active=Boolean(value);controls.enabled=active;},
    setInteraction(mode){const pan=mode==='pan';controls.mouseButtons.LEFT=pan?T.MOUSE.PAN:T.MOUSE.ROTATE;controls.touches.ONE=pan?T.TOUCH.PAN:T.TOUCH.ROTATE;},
    zoom(factor){if(factor>0&&Number.isFinite(factor)){camera.zoom=T.MathUtils.clamp(camera.zoom*factor,controls.minZoom,controls.maxZoom);camera.updateProjectionMatrix();}},
    reset(state,width,height){frame(state,width,height,true);},
    render(state,width,height){
      frame(state,width,height);const real=state.scaleMode==='real',target=targetOf(state),days=Number.isFinite(state.days)?state.days:0,all=target==='all';
      global.visible=all;local.visible=!all;sunlight.visible=!all;for(const mark of marks.values())mark.sprite.visible=false;
      particles.material.uniforms.days.value=days%109575000;particles.material.uniforms.real.value=real?1:0;particles.material.uniforms.pixelRatio.value=renderer.getPixelRatio();
      if(all) {
        sun.scale.setScalar(real?695700/AU:1.25);place('sun',sun.position);
        for(const [id,el] of Object.entries(ELEMENTS)){const body=bodies[id];orbit(el,days,real,body.position);body.scale.setScalar(real?(id==='arrokoth'?1/AU:el.radius/AU):(id==='arrokoth'?.026:id==='pluto'?.65:1.4));body.rotation.y=days*TAU/(id==='neptune'?.6713:6.387);place(id,body.position);}
        bodies.charon.visible=false;place('inner',new T.Vector3(-radial(30,real),0,0));place('outer',new T.Vector3(0,0,-radial(50,real)));
      } else {
        for(const [id,body] of Object.entries(closeBodies))body.visible=id===target||(target==='pluto'&&id==='charon');binaryTrack.visible=target==='pluto';
        const body=closeBodies[target];body.position.set(0,0,0);body.scale.setScalar(target==='neptune'?2.4622:1);
        if(target==='pluto') {
          const phase=days/6.38723*TAU,sep=19.596;const p=closeBodies.pluto,c=closeBodies.charon;
          p.scale.setScalar(real?1.1883:2);c.scale.setScalar(real?.606:.99);
          p.position.set(-Math.cos(phase)*sep*.1086,0,-Math.sin(phase)*sep*.1086);c.position.set(Math.cos(phase)*sep*.8914,0,Math.sin(phase)*sep*.8914);
          p.rotation.y=-phase;c.rotation.y=-phase;place('pluto',p.position);place('charon',c.position);place('barycenter',new T.Vector3());
        } else {body.rotation.y=days*TAU/(target==='neptune'?.6713:15.92/24);body.rotation.z=target==='arrokoth'?.25:28.3*DEG;place(target,body.position);}
      }
      const perPixel=(camera.right-camera.left)/(Math.max(1,width)*camera.zoom);for(const item of marks.values())item.sprite.scale.setScalar((item.id.includes('barycenter')?19:22)*perPixel);
      updateOrbit(controls, state);renderer.render(scene,camera);
      currentMarkers=Array.from(marks.values()).map(({sprite,...item})=>{projected.copy(sprite.position).project(camera);return{...item,x:(projected.x+1)*width/2,y:(1-projected.y)*height/2,visible:sprite.visible&&Math.abs(projected.x)<.98&&Math.abs(projected.y)<.94&&Math.abs(projected.z)<=1};});
      const kmPerUnit=all?AU:target==='pluto'?1000:target==='neptune'?10000:1;
      const maxDistance=perPixel*Math.min(120,width*.2)*kmPerUnit;const units=all?AU:1,base=10**Math.floor(Math.log10(maxDistance/units));const amount=[5,2,1].map(x=>x*base).find(x=>x<=maxDistance/units)||base;
      const scale=real?{width:amount*units/kmPerUnit/perPixel,label:amount.toLocaleString('zh-CN')+(all?' AU':' km')}:null;
      return{markers:currentMarkers,scale,metrics:{target,real,days,rangeAU:[30,50],plutoPeriodYears:248,neptunePeriodYears:165,model:KUIPER_FACTS.model,scaleNote:real?'尺寸与距离按共同尺度；圆环仅用于定位':all?'日心距离按平方根压缩；天体大小放大':'近景天体大小适当放大；局部距离尺度',description:KUIPER_TARGETS.find(x=>x.id===target).description}};
    },
  };
}
