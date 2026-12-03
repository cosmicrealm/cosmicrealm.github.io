// Short introductions, checked against the linked primary sources.
export const CONCEPT_KNOWLEDGE = {
  system: {
    title: '太阳系', kind: '我们的星际家园',
    intro: '太阳系是太阳和受它引力束缚的天体组成的大家庭，包括八大行星、矮行星、卫星、小行星和彗星。太阳是一颗恒星，会自己发光；行星绕太阳运行，天然卫星则围绕行星等天体运行。',
    look: '播放轨道运动，再切换两种比例，比较天体大小与彼此的距离。',
    source: 'https://science.nasa.gov/solar-system/solar-system-facts/', sourceLabel: 'NASA · 太阳系',
  },
  'sun-earth': {
    title: '太阳与地球', kind: '日地关系',
    intro: '地球受太阳引力约束，绕太阳公转一周大约是一年。两者平均相距约 1.5 亿公里，这个尺度叫一个天文单位（AU）。阳光走过这段距离需要约八分钟，所以我们看到的是几分钟前的太阳。',
    look: '切换真实比例与演示比例，比较地球的大小和日地之间的空旷距离。',
    source: 'https://science.nasa.gov/earth/facts/', sourceLabel: 'NASA · 地球与太阳的距离',
  },
  'earth-moon': {
    title: '地球与月球', kind: '行星与天然卫星',
    intro: '月球是地球的天然卫星，月光主要来自反射的太阳光。月球绕地球运动时，我们看到的明亮部分不断变化，形成新月、上弦、满月等月相。平常的月相变化并不是地球的影子遮住了月球。',
    look: '播放月球的轨道，留意太阳照亮的半球和月球绕地球的位置。',
    source: 'https://science.nasa.gov/moon/moon-phases/', sourceLabel: 'NASA · 月相',
  },
  'body-asteroid-belt': {
    title: '主小行星带', kind: '太阳系结构',
    intro: '主小行星带位于火星和木星轨道之间，聚集着许多太阳系形成时留下的小天体。它们分别沿自己的轨道绕太阳运动，并不是一圈连在一起的岩石墙。真实的小行星之间非常空旷。',
    look: '观察宽阔的环带和各条轨道；画面中的颗粒为了可见而放大。',
    source: 'https://science.nasa.gov/solar-system/asteroids/facts/', sourceLabel: 'NASA · 小行星',
  },
  'kuiper-all': {
    title: '柯伊伯带', kind: '太阳系结构',
    intro: '柯伊伯带是海王星轨道外的一片冰质小天体区域，主要部分离太阳约 30–50 个天文单位，整体像一个较厚的圆盘。冥王星也是其中的成员。这些冰世界保存了早期太阳系的线索。',
    look: '观察海王星轨道之外的带状分布；粒子的大小和数量是示意。',
    source: 'https://science.nasa.gov/solar-system/kuiper-belt/facts/', sourceLabel: 'NASA · 柯伊伯带',
  },
  'nearby-oort': {
    title: '奥尔特云', kind: '太阳系遥远外缘',
    intro: '奥尔特云是假说中包围太阳系的遥远冰质天体群，整体近似球状，被认为是许多长周期彗星的来源。这里的“云”不是发光气体，也不是已拍到的完整云团，而是根据彗星轨道等线索推断的分布。',
    look: '比较球状分布与内部轨道的尺度；画面展示的是推测结构。',
    source: 'https://science.nasa.gov/solar-system/oort-cloud/facts/', sourceLabel: 'NASA · 奥尔特云',
  },
  lagrange: {
    title: '什么是拉格朗日点？', kind: '天文实验',
    intro: '在理想的日地模型中，有五个位置能让小物体与太阳、地球保持相对位置，一起绕行。这里的引力没有消失，而是恰好支持这种同步运动。L1 在太阳与地球之间，L2 在地球背向太阳的一侧；航天器在它们附近仍需修正轨道。',
    look: '选择 L1–L5，对照太阳、地球和韦伯的位置，比较各点的分布。',
    source: 'https://science.nasa.gov/resource/what-is-a-lagrange-point/', sourceLabel: 'NASA · 拉格朗日点',
  },
  ecliptic: {
    title: '什么是黄道面？', kind: '天文实验',
    intro: '把地球绕太阳的轨道想成画在一张无限延伸的纸上，这张假想的平面就是黄道面。天文学家常用它作参考，描述其他天体轨道倾斜了多少。它是一个几何基准，并不是太空中真的存在一张薄膜。',
    look: '切到侧视角，比较水星轨道与蓝色参考平面之间的夹角。',
    source: 'https://ssd.jpl.nasa.gov/glossary/ecliptic_plane.html', sourceLabel: 'NASA / JPL · 黄道面',
  },
  'solar-weather': {
    title: '太阳也有活动', kind: '太阳活动实验',
    intro: '太阳黑子是表面温度较低、看起来较暗的区域，与强磁场有关。耀斑是突然释放能量的爆发；太阳风则是持续向外流动的带电粒子。它们是不同现象，强烈的太阳活动会影响通信、卫星和地球附近的空间环境。',
    look: '分别播放黑子、耀斑与太阳风，比较缓慢移动、短时爆发和持续外流。',
    source: 'https://www.nasa.gov/learning-resources/for-kids-and-students/how-does-the-sun-behave/', sourceLabel: 'NASA · 认识太阳活动',
  },
  'eclipse-lab': {
    title: '日食与月食', kind: '天文实验',
    intro: '日食是月球挡住太阳，让影子落到地球上；月食是月球进入地球的影子。月球轨道相对黄道面倾斜约 5°，所以不是每次新月、满月都会发生食。三者还要在轨道交点附近排成合适的直线。',
    look: '比较新月和满月，再调整轨道倾角、交点与地月距离。',
    source: 'https://science.nasa.gov/eclipses/geometry/', sourceLabel: 'NASA · 日月食的原理',
  },
  'escape-speed': {
    title: '什么是宇宙速度？', kind: '轨道与逃逸实验',
    intro: '第一宇宙速度描述贴近地面的圆轨道速度，第二宇宙速度描述摆脱地球引力束缚的速度，第三宇宙速度则讨论从地球出发逃离太阳的束缚。它们对应不同目标；实际所需速度还与发射高度、方向等条件有关。',
    look: '保持同一发射高度，改变初速，比较落回、绕行和逃逸三种轨迹。',
    source: 'https://www.cnsa.gov.cn/n6758968/n6758973/c6771764/content.html', sourceLabel: '国家航天局 · 航天飞行速度',
  },
  'solar-escape': {
    title: '逃离地球，不等于逃离太阳', kind: '第二、第三宇宙速度',
    intro: '探测器离开地球时，还带着地球绕太阳运动的速度。即使摆脱地球束缚，它仍可能沿闭合轨道绕太阳运行。要继续逃离太阳，还需要合适方向上的额外速度；本实验用理想条件对比这两种结果。',
    look: '同时播放两条轨迹：蓝色探测器继续绕日，金色探测器向外远去。',
    source: 'https://science.nasa.gov/learn/basics-of-space-flight/chapter14-1/', sourceLabel: 'NASA · 从地球飞向深空',
  },
};
