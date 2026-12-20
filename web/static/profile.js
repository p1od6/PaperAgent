const $ = id => document.getElementById(id);

const fields = [
  ['question', '当前研究问题', '压缩对话后，模型还能保留实验条件吗？'],
  ['direction', '研究方向', '长对话中的记忆压缩'],
  ['background', '身份与背景', '计算机专业研一学生'],
  ['preference', '回答偏好', '先给结论，术语保留英文']
];

export function profileEditor({api, el, action, changed}) {
  const cards = new Map();
  let loaded = false;
  const status = $('profile-status');
  function sync(key, entry, preserveDraft = true) {
    const c = cards.get(key);
    const dirty = c.input.value !== c.saved;
    const before = c.revision;
    c.saved = entry?.value || '';
    c.revision = entry?.revision || null;
    if (!preserveDraft || !dirty) c.input.value = c.saved;
    if (!preserveDraft || c.input.value === c.saved) c.conflict = false;
    else if (before !== c.revision) c.conflict = true;
    c.source.textContent = entry ? (entry.quote ? '你在对话中说过「' + entry.quote + '」' : '来自手动编辑') : '尚未填写';
    if (c.conflict) {
      c.source.textContent += '。最新内容为「' + (c.saved || '空') + '」。请核对后再保存当前草稿。';
    }
    c.save.disabled = c.input.value.trim() === c.saved;
    c.remove.hidden = !entry;
  }
  for (const [key, title, placeholder] of fields) {
    const form = el('form', 'profile-field');
    form.dataset.field = key;
    const label = el('label', '', title);
    const input = el('textarea');
    input.id = 'profile-' + key;
    label.htmlFor = input.id;
    input.rows = 2; input.placeholder = placeholder; input.maxLength = 800;
    const source = el('small', 'profile-source');
    const controls = el('div', 'profile-actions');
    const save = el('button', 'secondary', '保存');
    save.type = 'submit'; save.disabled = true;
    const remove = el('button', 'delete-profile', '删除');
    remove.type = 'button'; remove.hidden = true;
    controls.append(source, remove, save);
    form.append(label, input, controls);
    if (key === 'question') form.append($('reading-controls'));
    $('profile-fields').append(form);
    const card = {input, source, save, remove, saved: '', revision: null, conflict: false};
    cards.set(key, card);
    input.oninput = () => { save.disabled = !loaded || input.value.trim() === card.saved; status.textContent = ''; };
    async function persist(value) {
      if (!value && card.revision && !confirm('删除「' + title + '」这项长期记忆？')) return;
      input.disabled = save.disabled = remove.disabled = true;
      try {
        const result = await api('/api/profile/fields/' + key, {method: 'PUT',
          body: JSON.stringify({value, revision: card.revision})});
        sync(key, result.fields[key], false);
        status.textContent = title + (value ? '已保存。' : '已删除。');
        await changed();
      } catch (error) {
        if (error.status === 409) sync(key, (await api('/api/profile')).fields[key]);
        status.textContent = error.message;
      } finally {
        input.disabled = remove.disabled = false;
        save.disabled = input.value.trim() === card.saved;
      }
    }
    form.onsubmit = action(async event => { event.preventDefault(); await persist(input.value.trim()); });
    remove.onclick = action(() => persist(''));
  }
  const toggle = $('reading-hints');
  toggle.onchange = action(async () => {
    toggle.disabled = true;
    try {
      await api('/api/profile/reading-hints', {method: 'PUT', body: JSON.stringify({enabled: toggle.checked})});
      status.textContent = toggle.checked ? '已开启阅读关联提示。' : '已关闭阅读关联提示。';
      await changed();
    } catch (error) { toggle.checked = !toggle.checked; throw error; }
    finally { toggle.disabled = false; }
  });
  return {
    display(data) {
      loaded = true;
      for (const [key] of fields) sync(key, data.fields[key]);
      toggle.checked = data.reading_hints;
      toggle.disabled = false;
    }
  };
}

// Resolve the paused reader position against the same Unicode offsets used by notes and citations.
export function readingHints({api, el, locate}) {
  const box = $('research-link'), content = $('reader-content');
  let paper, profile, timer, generation = 0, shown = '', pending = false;
  const cache = new Map();
  function hide() { shown = ''; box.hidden = true; box.open = false; $('research-link-body').replaceChildren(); }
  function schedule() {
    clearTimeout(timer);
    if (paper && profile?.fields.question && profile.reading_hints && profile.reading_available) {
      timer = setTimeout(update, 750);
    }
  }
  function position() {
    const edge = content.getBoundingClientRect().top + content.clientHeight * .3;
    let chosen;
    for (const marker of content.querySelectorAll('[data-window-start]')) {
      if (marker.getBoundingClientRect().top > edge && chosen) break;
      chosen = marker;
    }
    return chosen && {page: Number(chosen.closest('[data-page]').dataset.page), start: Number(chosen.dataset.windowStart)};
  }
  async function update() {
    const pos = position(), goal = profile?.fields.question;
    if (!pos || !paper || !goal || !profile.reading_hints || !profile.reading_available) return;
    const key = pos.page + '/' + pos.start, version = generation;
    if (shown === key) return;
    hide();
    if (!cache.has(key)) {
      if (pending) return;
      pending = true;
      try {
        const result = await api('/api/papers/' + encodeURIComponent(paper.id) + '/reading-link',
          {method: 'POST', body: JSON.stringify({...pos, revision: goal.revision})});
        if (generation !== version) return;
        cache.set(key, result.link);
      } catch (error) {
        if (generation === version) $('reader-hint').textContent = error.message;
        return;
      } finally {
        pending = false;
        if (generation !== version || key !== currentKey()) schedule();
      }
    }
    if (generation !== version || key !== currentKey()) return;
    shown = key;
    const link = cache.get(key);
    if (!link) return;
    const jump = el('button', 'secondary', '定位原句 · 第 ' + link.page + ' 页');
    jump.onclick = () => locate(paper, link);
    $('research-link-body').replaceChildren(el('small', '', goal.value), el('p', '', link.connection),
      el('blockquote', '', link.quote), jump);
    box.hidden = false;
  }
  function currentKey() {
    const pos = position();
    return pos ? pos.page + '/' + pos.start : '';
  }
  function reset() {
    generation++; cache.clear(); clearTimeout(timer); hide();
  }
  content.addEventListener('scroll', schedule, {passive: true});
  window.addEventListener('resize', schedule);
  return {
    open(doc, data) { reset(); paper = doc; profile = data; schedule(); },
    close() { reset(); paper = null; },
    refresh(data) {
      if (data.reading_hints !== profile?.reading_hints || data.fields.question?.revision !== profile?.fields.question?.revision) {
        reset(); profile = data; schedule();
      }
    }
  };
}
