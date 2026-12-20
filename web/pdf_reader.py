"""Original PDF page pixels with a selectable text layer in the same coordinates."""

from corpus.pdf_text import ordered_text_blocks


def page_layout(page):
    import pymupdf

    blocks = ordered_text_blocks(page)
    text = "\n".join(block[4] for block in blocks)
    offsets = {}
    cursor = 0
    for block in blocks:
        offsets[block[5]] = cursor
        cursor += len(block[4]) + 1
    characters = []
    for block in page.get_text('rawdict')['blocks']:
        if block['type'] != 0:
            continue
        block_text = ''.join(''.join(c['c'] for s in line['spans'] for c in s['chars']) + '\n'
                             for line in block['lines'])
        start = offsets.get(block['number'])
        if start is None or not text.startswith(block_text, start):
            continue
        offset = start
        for line in block['lines']:
            for span in line['spans']:
                for char in span['chars']:
                    box = pymupdf.Rect(char['bbox']) * page.rotation_matrix
                    characters.append({'offset': offset, 'text': char['c'], 'box': list(box)})
                    offset += len(char['c'])
            # Explicit newline preserves copy/selection order across PDF lines.
            characters.append({'offset': offset, 'text': '\n', 'box': None})
            offset += 1
    characters.sort(key=lambda c: c['offset'])
    return {'page': page.number + 1, 'text': text, 'width': page.rect.width,
            'height': page.rect.height, 'characters': characters}
