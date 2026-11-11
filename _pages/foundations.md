---
layout: archive
title: Foundations
permalink: /foundations/
author_profile: false
covers:
  llm-mechanics: [tokens, "BYTE PAIR", "o", "w", "ow"]
  llm-interview-qa: [dialogue, "Q & A", "Q", "A"]
  aigc-llm-math: [formula, "GRADIENT", "∇", "θ", "ℒ"]
  leetcode-hot100: [tree, "ALGORITHMS"]
  video-generation: [frames, "FRAMES"]
  image-generation-data-training: [patches, "PATCHES"]
  generation-acceleration: [cache, "KV CACHE"]
  generation-math: [formula, "DENSITY", "p", "θ", "(x)"]
  generation-distillation: [pair, "DISTILLATION", "T", "S"]
---

<ul class="index-list project-index-list foundation-index-list">
{% for foundation in site.data.foundations %}
  {% assign slug = foundation.url | split: '/' | last %}
  {% assign cover = page.covers[slug] %}
  <li>
    <a class="list-thumb folio-note-cover" href="{{ foundation.url | relative_url }}" aria-label="{{ foundation.name | escape }}">
      <span class="folio-cover-art folio-cover-art--{{ cover[0] | default: 'formula' }}" aria-hidden="true">
        {% case cover[0] %}
        {% when 'tokens' %}<b>{{ cover[2] }}</b><b>{{ cover[3] }}</b><i>→</i><b>{{ cover[4] }}</b>
        {% when 'dialogue' %}<b>{{ cover[2] }}</b><b>{{ cover[3] }}</b>
        {% when 'pair' %}<b>{{ cover[2] }}</b><i>→</i><b>{{ cover[3] }}</b>
        {% when 'tree', 'frames', 'cache' %}<b></b><b></b><b></b>
        {% when 'patches' %}<b></b>
        {% when 'formula' %}<b>{{ cover[2] }}<sub>{{ cover[3] }}</sub>{{ cover[4] }}</b>
        {% else %}<i class="fas fa-book-open"></i>
        {% endcase %}
      </span>
      <small aria-hidden="true">{{ cover[1] | default: 'NOTES' }}</small>
    </a>
    <div class="project-index-list__body">
      <a class="project-index-list__title" href="{{ foundation.url | relative_url }}">{{ foundation.name }}</a>
      <span>{{ foundation.display_date }} · {{ foundation.status }} · {{ foundation.highlight }}</span>
      <p>{{ foundation.summary }}</p>
      {% if foundation.tags and foundation.tags.size > 0 %}
        <div class="foundation-index-list__tags" aria-label="{{ foundation.name | escape }} tags">
          {% for tag in foundation.tags %}<span>{{ tag }}</span>{% endfor %}
        </div>
      {% endif %}
    </div>
  </li>
{% endfor %}
</ul>
