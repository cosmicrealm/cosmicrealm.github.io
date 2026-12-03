export const LEARNING_STOPS = [
  {
    route: 'earth-local',
    title: '在地球上定位',
    question: '从西安市区出发，往哪边更快到秦岭？',
    options: ['向南', '向北', '向东'],
    answer: 0,
    action: '在地图上定位西安和秦岭，切换地形与标注，比较渭河流域的低地和山脊。',
    explanation: '秦岭在西安以南，渭河在市区以北。地名帮助定位，山脊、河谷和高程帮助解释地表形状。',
  },
  {
    route: 'eclipse-lab',
    title: '月亮为什么不总挡住太阳',
    question: '有了新月，就一定会发生日食吗？',
    options: ['一定会', '还要看月球是否靠近轨道交点'],
    answer: 1,
    action: '停在新月，先调整轨道交点的方向，再试试把月球轨道倾角改成 0°。',
    explanation: '日食需要新月和接近轨道交点两个条件。月球轨道倾斜，大多数时候月球会从日地连线的上方或下方经过。',
  },
  {
    route: 'solar-weather',
    title: '追踪太阳活动',
    question: '一组黑子连续几天移过日面，主要反映了什么运动？',
    options: ['太阳自转', '太阳风把黑子吹离了太阳'],
    answer: 0,
    action: '播放黑子观测回放，并用时间轴追踪同一区域。再切换到模拟，比较短时耀斑和持续向外的太阳风。',
    explanation: '黑子位于光球，随太阳自转穿过我们看到的日面，也可能改变形状。耀斑会短时增亮，太阳风则是持续向外流动的带电粒子。',
  },
  {
    route: 'mission-voyager-1',
    title: '跟着旅行者飞出日球层',
    question: '旅行者 1 号进入星际空间时，跨过了哪条边界？',
    options: ['日球层顶', '奥尔特云外缘', '海王星轨道'],
    answer: 0,
    action: '拖到 2012 年的任务节点。对照探测器读数、柯伊伯带的位置，以及邻星地图上奥尔特云的估计尺度。',
    explanation: '旅行者 1 号在 2012 年越过日球层顶，进入星际空间。日球层顶由太阳风与星际介质相互作用形成，奥尔特云的估计范围还在更远处。',
  },
  {
    route: 'nearby-alpha',
    title: '播放最近的三星系统',
    question: '比邻星绕外轨转一圈时，南门二 A、B 大约相互绕行多少圈？',
    options: ['1 圈', '70 圈', '6900 圈'],
    answer: 2,
    action: '分别播放双星一圈与外轨一圈，比较同一时钟上的两个周期，再点比邻星 C 看它的行星。',
    explanation: '外轨约 55 万年，内侧双星约 80 年一圈，两者相除约 6900。比邻星 b 是围绕 C 运行的行星。',
  },
];

export const LEARNING_NAV = `
  <nav class="experience-nav" aria-label="探索方式">
    <button class="action subtle" type="button" data-experience="explore" aria-pressed="true">自由探索</button>
    <button class="action subtle" type="button" data-experience="guide" aria-pressed="false">学习路线</button>
    <button class="action subtle" type="button" data-experience="missions" aria-pressed="false">任务回放</button>
  </nav>
  <section class="learning-guide" id="learning-guide" aria-labelledby="learning-title" hidden>
    <div class="panel-head"><h2 id="learning-title">学习路线</h2><span class="learning-progress" id="learning-count"></span></div>
    <label class="single-control" for="learning-stop"><span>当前实验</span><select id="learning-stop">
      ${LEARNING_STOPS.map(({title}, index) => `<option value="${index}">${title}</option>`).join('')}
    </select></label>
    <fieldset class="learning-question">
      <legend id="learning-question"></legend>
      <div id="learning-choices"></div>
    </fieldset>
    <p class="note" id="learning-action"></p>
    <p class="learning-feedback" id="learning-feedback" role="status" hidden></p>
    <div class="learning-buttons">
      <button class="action subtle" type="button" id="learning-previous">上一站</button>
      <button class="action subtle" type="button" id="learning-reveal" disabled>查看解释</button>
      <button class="action" type="button" id="learning-next">下一站</button>
    </div>
  </section>`;

export function createLearningGuide(root, go) {
  const byId = id => root.querySelector('#' + id);
  let index = 0;
  let active = false;
  let route = '';
  const answers = new Map();
  const explained = new Set();

  function refresh() {
    const mode = active ? 'guide' : route.startsWith('mission-') ? 'missions' : 'explore';
    for (const button of root.querySelectorAll('[data-experience]')) {
      button.setAttribute('aria-pressed', String(button.dataset.experience === mode));
    }
    byId('learning-guide').hidden = !active;
    if (!active) return;
    const task = LEARNING_STOPS[index];
    byId('learning-count').textContent = (index + 1) + ' / ' + LEARNING_STOPS.length;
    byId('learning-stop').value = index;
    byId('learning-question').textContent = task.question;
    byId('learning-choices').replaceChildren(...task.options.map((label, option) => {
      const container = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'radio';
      input.name = 'learn-prediction';
      input.value = option;
      input.checked = answers.get(index) === option;
      container.append(input, document.createTextNode(label));
      return container;
    }));
    byId('learning-action').textContent = task.action;
    renderAnswer();
    byId('learning-previous').disabled = index === 0;
    byId('learning-next').textContent = index === LEARNING_STOPS.length - 1 ? '回到总览' : '下一站';
  }

  function renderAnswer() {
    const task = LEARNING_STOPS[index];
    const option = answers.get(index);
    byId('learning-reveal').disabled = option === undefined;
    const feedback = byId('learning-feedback');
    feedback.hidden = !explained.has(index);
    if (!feedback.hidden) feedback.textContent = option === task.answer
      ? '你的判断成立。' + task.explanation
      : '再对照一下画布。' + task.explanation;
  }

  function enter(next) {
    index = next;
    active = true;
    go(LEARNING_STOPS[index].route);
    refresh();
  }

  root.querySelectorAll('[data-experience]').forEach(button => button.addEventListener('click', () => {
    if (button.dataset.experience === 'guide') {
      enter(index);
      return;
    }
    active = false;
    go(button.dataset.experience === 'missions' ? 'mission-voyager-1' : 'system');
    refresh();
  }));
  byId('learning-stop').addEventListener('change', event => enter(Number(event.target.value)));
  byId('learning-choices').addEventListener('change', event => {
    answers.set(index, Number(event.target.value));
    explained.delete(index);
    renderAnswer();
  });
  byId('learning-reveal').addEventListener('click', () => {
    explained.add(index);
    renderAnswer();
  });
  byId('learning-previous').addEventListener('click', () => enter(index - 1));
  byId('learning-next').addEventListener('click', () => {
    if (index < LEARNING_STOPS.length - 1) enter(index + 1);
    else {
      active = false;
      go('system');
      refresh();
    }
  });

  return {
    update(location) {
      const nextIndex = LEARNING_STOPS.findIndex(item => item.route === location);
      if (active && nextIndex >= 0) index = nextIndex;
      route = location;
      refresh();
    },
  };
}
