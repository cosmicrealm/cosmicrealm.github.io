---
layout: home
permalink: /
title: "Jinyang Zhang"
seo_title: "Jinyang Zhang - Generative AI Researcher"
excerpt: "Generative AI researcher focused on digital humans, image restoration, multimodal generation, and efficient model inference."
author_profile: false
---

<header class="folio-intro">
  <p class="folio-role">Generative AI researcher</p>
  <h1 id="folio-name">Jinyang <span>Zhang</span></h1>
  <p class="folio-lead">I focus on digital humans, image restoration, multimodal generation, and efficient model inference.</p>
  <div class="folio-actions">
    <a href="{{ '/projects/' | relative_url }}">Explore projects <span aria-hidden="true">→</span></a>
    <a href="{{ '/cv/' | relative_url }}">View CV <span aria-hidden="true">↗</span></a>
  </div>
</header>

{% assign home_limit = 4 %}
<section class="folio-section" aria-labelledby="folio-projects">
  <div class="folio-heading"><h2 id="folio-projects">Projects</h2><a href="{{ '/projects/' | relative_url }}">Project index <span aria-hidden="true">→</span></a></div>
  <ul class="folio-project-rows">
    {% assign projects = site.data.projects | sort: 'date' | reverse %}
    {% for project in projects limit:home_limit %}
      {% assign target = project.homepage_url | default: project.links.first.url %}
      {% capture href %}{% if target contains '://' %}{{ target }}{% else %}{{ target | relative_url }}{% endif %}{% endcapture %}
      <li class="folio-project-row">
        <a class="folio-row-thumb" href="{{ href }}" tabindex="-1" aria-label="{{ project.name }}"><img src="{{ project.teaser | relative_url }}" alt="{{ project.teaser_alt | default: project.name }}" loading="lazy"></a>
        <div>
          <h3><a href="{{ href }}">{{ project.name }} <span aria-hidden="true">↗</span></a></h3>
          <p class="folio-project-lead">{{ project.highlight }}</p>
          {% if project.demo.audio_url %}<details class="folio-audio"><summary>Listen to the demo</summary><audio controls preload="none" aria-label="{{ project.demo.title }}"><source src="{{ project.demo.audio_url }}" type="{{ project.demo.audio_type }}"></audio></details>{% endif %}
        </div>
        <div class="folio-row-meta"><span>{{ project.category }}</span><time datetime="{{ project.date | date: '%Y-%m-%d' }}">{{ project.display_date }}</time></div>
      </li>
    {% endfor %}
  </ul>
</section>

<section class="folio-section" aria-labelledby="folio-papers">
  <div class="folio-heading"><h2 id="folio-papers">Publications</h2><a href="{{ '/publications/' | relative_url }}">All publications <span aria-hidden="true">→</span></a></div>
  <ul class="folio-list">
    {% assign papers = site.publications | sort: 'date' | reverse %}
    {% for paper in papers limit:home_limit %}
      <li><time datetime="{{ paper.date | date: '%Y-%m-%d' }}">{{ paper.date | date: '%Y' }}</time><div><h3><a href="{{ paper.url | relative_url }}">{{ paper.title }}</a></h3><small>{{ paper.venue }}</small></div></li>
    {% endfor %}
  </ul>
</section>

<section class="folio-section" aria-labelledby="folio-foundations">
  <div class="folio-heading"><h2 id="folio-foundations">Foundations</h2><a href="{{ '/foundations/' | relative_url }}">All notes <span aria-hidden="true">→</span></a></div>
  <ul class="folio-list">
    {% assign notes = site.data.foundations | sort: 'date' | reverse %}
    {% for note in notes limit:home_limit %}
      <li><time datetime="{{ note.date | date: '%Y-%m-%d' }}">{{ note.date | date: '%Y.%m.%d' }}</time><div><h3 lang="zh"><a href="{{ note.url | relative_url }}">{{ note.name }}</a></h3><small>{{ note.category }}</small></div></li>
    {% endfor %}
  </ul>
</section>

<section class="folio-section" aria-labelledby="folio-blogs">
  <div class="folio-heading"><h2 id="folio-blogs">Blogs</h2><a href="{{ '/writing/' | relative_url }}">All articles <span aria-hidden="true">→</span></a></div>
  <ul class="folio-list">
    {% for post in site.posts limit:home_limit %}
      <li><time datetime="{{ post.date | date: '%Y-%m-%d' }}">{{ post.date | date: '%Y.%m.%d' }}</time><div><h3><a href="{{ post.url | relative_url }}">{{ post.title }}</a></h3></div></li>
    {% endfor %}
  </ul>
</section>
{% include home-visitor-stats.html %}
