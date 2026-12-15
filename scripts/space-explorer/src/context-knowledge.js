import {annotateText} from './english-annotations.js';
import {PLANET_KNOWLEDGE} from './knowledge-planets.js';
import {MOON_NEIGHBOR_KNOWLEDGE} from './knowledge-moons.js';
import {SPACECRAFT_KNOWLEDGE} from './knowledge-spacecraft.js';
import {CONCEPT_KNOWLEDGE} from './knowledge-concepts.js';

export const KNOWLEDGE = {
  ...PLANET_KNOWLEDGE,
  ...MOON_NEIGHBOR_KNOWLEDGE,
  ...SPACECRAFT_KNOWLEDGE,
  ...CONCEPT_KNOWLEDGE,
};

const archiveTargets = new Set(['hubble-hudf', 'hubble-xdf', 'webb-smacs0723', 'webb-jades', 'southern-ring', 'cosmic-cliffs']);

export function contextKnowledgeFor(canonicalId, state = {}) {
  let key = canonicalId;
  if (canonicalId === 'escape-speed' && state.lesson === 'solar-escape') key = 'solar-escape';
  if (canonicalId === 'nearby-alpha' && ['binary', 'proxima-b'].includes(state.neighborhoodTarget)) key = 'nearby-' + state.neighborhoodTarget;
  const content = KNOWLEDGE[key];
  if (!content || canonicalId === 'local-sky') return null;
  let look = content.look;
  if (canonicalId === 'hubble' || canonicalId === 'webb') {
    if (state.mode === 'observe') {
      look = archiveTargets.has(state.target)
        ? '查看已发布的观测照片；这些是历史影像，不是望远镜此刻的直播。'
        : '选择一个目标，体验望远镜所在位置的模拟视野；数字放大不代表真实分辨率。';
    } else if (state.mode === 'orbit') {
      look = canonicalId === 'hubble' ? '播放近地轨道，观察哈勃怎样绕地球运行。' : '观察韦伯在 L2 附近的绕行，以及它与太阳、地球的位置关系。';
    }
  } else if (canonicalId === 'earth-globe' && state.earthView === 'map' && state.mode === 'earth') {
    look = '比较大陆、海洋与城市灯光；展开地图会改变地表形状和面积的视觉比例。';
  } else if (['earth-globe', 'moon'].includes(canonicalId) && state.mode === 'observe') {
    look = '切换观测目标，比较从这里看到的地月与太阳；画面使用移动的示意地表视点。';
  }
  return {...content, key, look};
}

// Each pair varies one factor in the existing scene. The full controls below
// still support arbitrary values and should reflect the preset the reader tried.
const experiments = {
  lagrange: [['l1', '看 L1'], ['l2', '看 L2']],
  ecliptic: [['pole', '从上方看'], ['edge', '沿平面看']],
  'eclipse-lab': [['solar-total', '月球在近处'], ['solar-annular', '月球在远处']],
  'solar-weather': [['spots', '追踪黑子'], ['flare', '回放耀斑'], ['wind', '跟随太阳风']],
  'escape-speed': [['circular', '绕地一圈'], ['escape', '刚好逃逸']],
  'solar-escape': [['departure', '离开地球'], ['lap', '绕日一圈后']],
};

// The introduction is visible by default, in the current object's own panel.
export const contextKnowledgeMarkup = `
  <section id="context-knowledge" class="contextual-knowledge" aria-labelledby="context-knowledge-title" hidden>
    <div class="contextual-knowledge-heading"><span>天文小百科</span><span data-context-kind></span></div>
    <h2 id="context-knowledge-title"></h2>
    <p class="contextual-knowledge-intro" data-context-intro></p>
    <div class="contextual-knowledge-look">
      <strong data-context-prompt>看一看</strong><span data-context-look></span>
      <div class="knowledge-actions" data-context-actions hidden></div>
    </div>
    <a class="contextual-knowledge-source" data-context-source target="_blank" rel="noopener noreferrer">资料来源</a>
  </section>`;

export const contextKnowledgeStyles = `
  .contextual-knowledge[hidden] { display:none !important; }
  .contextual-knowledge { margin:0 0 18px; padding:14px 14px 12px; border:1px solid #38586b; border-radius:10px; background:linear-gradient(135deg,#163344ab,#0c202e); }
  .contextual-knowledge-heading { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:6px; margin-bottom:9px; font-size:10px; color:#87bbc2; letter-spacing:.04em; }
  .contextual-knowledge-heading > span:last-child { color:#aebfd0; }
  .contextual-knowledge h2 { margin:0 0 9px; color:#e5f4f8; font-size:17px; font-weight:650; line-height:1.5; }
  .contextual-knowledge-intro { margin:0; color:#cad9e5; font-size:13px; line-height:1.85; }
  .contextual-knowledge-look { display:grid; gap:3px; margin:12px 0 10px; padding:9px 10px; border-left:2px solid #80c8c2; background:#a7d7e009; color:#a9cbd5; font-size:12px; line-height:1.75; }
  .contextual-knowledge-look strong { font-size:11px; font-weight:650; color:#b8e5df; }
  .knowledge-actions { display:flex; flex-wrap:wrap; gap:6px; margin:5px 0 1px; }
  .knowledge-actions .action { flex:auto; border-color:#41757b; min-height:34px; font-size:12px; padding:5px 8px; color:#b1f3e7; background:#14353e; }
  .knowledge-actions .action:hover { border-color:var(--cyan); background:#1b4851; }
  .contextual-knowledge-source { display:inline-block; color:#8fb9c9; font-size:10px; line-height:1.6; text-underline-offset:3px; }
  .contextual-knowledge-source:focus-visible { outline:2px solid #83d3d7; outline-offset:3px; }
  @media (max-width:720px) { .contextual-knowledge { padding:12px; } }
  @media (min-width:721px) and (max-height:870px) {
    .contextual-knowledge[data-object="system"] { display:grid; grid-template-columns:1fr auto; align-items:center; padding:11px 12px; margin-bottom:10px; }
    [data-object="system"] .contextual-knowledge-heading, [data-object="system"] [data-context-prompt] { display:none; }
    [data-object="system"] .contextual-knowledge-source { grid-area:1 / 2; margin-bottom:8px; }
    [data-object="system"] .contextual-knowledge-source .english-name { display:none; }
    [data-object="system"] .contextual-knowledge-intro, [data-object="system"] .contextual-knowledge-look { grid-column:1/-1; line-height:1.6; }
    [data-object="system"] .contextual-knowledge-look { margin:8px 0 0; padding:6px 9px; }
  }
`;

export function updateContextKnowledge(root, canonicalId, state = {}) {
  const panel = root?.querySelector?.('#context-knowledge');
  if (!panel) return false;
  const content = contextKnowledgeFor(canonicalId, state);
  panel.hidden = !content;
  if (!content) {
    delete panel.dataset.object;
    delete panel.dataset.knowledge;
    return false;
  }
  panel.dataset.object = canonicalId;
  panel.dataset.knowledge = content.key;
  const write = (selector, text) => {
    const element = panel.querySelector(selector);
    annotateText(element, text);
  };
  write('#context-knowledge-title', content.title);
  write('[data-context-kind]', content.kind);
  write('[data-context-intro]', content.intro);
  write('[data-context-look]', content.look);
  const actions = panel.querySelector('[data-context-actions]');
  if (actions.dataset.key !== content.key) {
    actions.dataset.key = content.key;
    const presets = experiments[content.key] ?? [];
    actions.hidden = presets.length === 0;
    write('[data-context-prompt]', actions.hidden ? '看一看' : '动手试试');
    actions.replaceChildren(...presets.map(([preset, label]) => {
      const button = panel.ownerDocument.createElement('button');
      button.type = 'button';
      button.className = 'action';
      button.dataset.demo = preset;
      button.textContent = label;
      return button;
    }));
  }
  write('[data-context-source]', content.sourceLabel + ' ↗');
  panel.querySelector('[data-context-source]').href = content.source;
  return true;
}
