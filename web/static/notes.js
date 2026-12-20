// Offsets refer to Unicode code points on a page of the original document.
const $ = id => document.getElementById(id);
const length = text => Array.from(text).length;
export const endOf = anchor => anchor.start + length(anchor.quote);

export function selectionAnchors(range, pages, offsets) {
  const boundary = (node, offset) => {
    if (!offsets.has(node)) return null;
    const page = Number(node.parentElement.closest('.source-page').dataset.page);
    return {page, position: offsets.get(node) + length(node.data.slice(0, offset))};
  };
  const first = boundary(range.startContainer, range.startOffset);
  const last = boundary(range.endContainer, range.endOffset);
  if (!first || !last) return [];
  const anchors = [];
  for (const page of pages) {
    if (page.page < first.page || page.page > last.page) continue;
    const start = page.page === first.page ? first.position : 0;
    const end = page.page === last.page ? last.position : undefined;
    const quote = Array.from(page.text).slice(start, end).join('');
    if (quote.trim()) anchors.push({page: page.page, start, quote});
  }
  return anchors;
}

export function notebook({el, api, action, refresh}) {
  let paper = null, notes = [], draft = null;
  const path = () => '/api/papers/' + encodeURIComponent(paper.id) + '/notes';
  const buttons = (text, handler) => {
    const button = el('button', 'secondary', text);
    button.onclick = action(handler);
    return button;
  };
  function showList(visible) {
    $('notes-panel').hidden = !visible;
    $('toggle-notes').setAttribute('aria-expanded', String(visible));
  }
  function reset(next) {
    if (next?.id !== paper?.id) showList(false);
    paper = next;
    notes = [];
    $('note-list').replaceChildren();
    $('toggle-notes').disabled = !next?.has_original;
    $('export-notes').disabled = true;
  }
  function display(items) {
    notes = items;
    $('toggle-notes').textContent = '本篇笔记 · ' + items.length;
    $('export-notes').disabled = !items.length;
    $('note-list').replaceChildren(...items.map(note => {
      const item = el('li');
      item.append(el('blockquote', '', note.anchors.map(a => a.quote).join('\n')));
      if (note.claim) item.append(el('p', '', '回答结论：' + note.claim));
      if (note.comment) item.append(el('p', '', '我的批注：' + note.comment));
      item.append(buttons('定位 · 第 ' + note.anchors[0].page + ' 页', () => {
        showList(false);
        return refresh(paper, note.anchors);
      }), buttons('编辑', () => edit(note.anchors, note.claim, note)), buttons('删除', async () => {
        if (!confirm('删除这条论文笔记？')) return;
        const owner = paper;
        await api(path() + '/' + note.id, {method: 'DELETE'});
        if (paper === owner) await refresh(owner);
      }));
      return item;
    }));
    if (!items.length) $('note-list').append(el('li', '', '还没有笔记。选中原文后点击“划线批注”。'));
  }
  function edit(anchors, claim = '', existing = null, choose = false) {
    if (!anchors.length) return;
    draft = {anchors, existing, choose, paper};
    $('note-paper').textContent = paper.title;
    $('note-source').replaceChildren(...(choose ? anchors.map((a, i) =>
      new Option('第 ' + a.page + ' 页 · ' + a.quote.slice(0, 65), String(i))) : []));
    $('anchor-label').hidden = !choose || anchors.length === 1;
    $('note-quote').textContent = (choose ? [anchors[0]] : anchors).map(a => a.quote).join('\n');
    $('note-claim').value = claim;
    $('claim-label').hidden = !claim;
    $('note-comment').value = existing?.comment || '';
    $('note-error').textContent = '';
    $('note-dialog').showModal();
    $('note-comment').focus();
  }
  $('note-source').onchange = () => { $('note-quote').textContent = draft.anchors[$('note-source').selectedIndex].quote; };
  $('cancel-note').onclick = () => $('note-dialog').close();
  $('note-form').onsubmit = action(async event => {
    event.preventDefault();
    const {anchors, existing, choose, paper: owner} = draft;
    const body = {claim: $('note-claim').value, comment: $('note-comment').value};
    if (!existing) body.anchors = choose ? [anchors[$('note-source').selectedIndex]] : anchors;
    $('save-note').disabled = true;
    try {
      await api(path() + (existing ? '/' + existing.id : ''), {
        method: existing ? 'PATCH' : 'POST', body: JSON.stringify(body)
      });
    } catch (error) {
      $('note-error').textContent = error.message;
      return;
    } finally { $('save-note').disabled = false; }
    $('note-dialog').close();
    if (paper === owner) { showList(true); await refresh(owner); }
  });
  $('toggle-notes').onclick = () => showList($('notes-panel').hidden);
  $('export-notes').onclick = () => {
    const lines = ['# ' + paper.title, ''];
    if (paper.source) lines.push('来源：' + paper.source, '');
    notes.forEach((note, i) => {
      lines.push('## 笔记 ' + (i + 1), '');
      for (const a of note.anchors) lines.push('第 ' + a.page + ' 页', '', '> ' + a.quote.replaceAll('\n', '\n> '), '');
      if (note.claim) lines.push('回答结论：' + note.claim, '');
      if (note.comment) lines.push('我的批注：' + note.comment, '');
    });
    const url = URL.createObjectURL(new Blob([lines.join('\n')], {type: 'text/markdown;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url; link.download = paper.title + '-笔记.md'; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return {reset, display, edit};
}
