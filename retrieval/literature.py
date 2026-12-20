"""arXiv literature search and bounded PDF downloads from the same public source."""

import re
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager

import httpx

ATOM = '{http://www.w3.org/2005/Atom}'
ARXIV = '{http://arxiv.org/schemas/atom}'
_lock = threading.Lock()
_last_request = 0.0


def arxiv_id(value):
    """Accept modern and legacy arXiv identifiers, optionally in canonical URLs."""
    value = re.sub(r'^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/', '', value)
    value = re.sub(r'\.pdf$', '', value)
    if not re.fullmatch(r'(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?', value):
        raise ValueError('Invalid arXiv identifier')
    return value


def paper_key(value):
    return re.sub(r'[^\w]', '', value.casefold())


class ArxivSearch:
    def __init__(self, *, transport=None):
        self.transport = transport

    @contextmanager
    def connection(self):
        global _last_request
        # arXiv requires a single connection and at least three seconds between calls.
        with _lock:
            time.sleep(max(0, 3 - (time.monotonic() - _last_request)))

            def check_host(request):
                if request.url.scheme != 'https' or request.url.host not in {'arxiv.org', 'export.arxiv.org'}:
                    raise ValueError('arXiv request redirected to an unsupported host')

            try:
                with httpx.Client(timeout=60, follow_redirects=True, transport=self.transport,
                                  headers={'User-Agent': 'PaperAgent/1.0 (local research library)'},
                                  event_hooks={'request': [check_host]}) as client:
                    yield client
            finally:
                _last_request = time.monotonic()

    def search(self, query, excluded_titles=()):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Online search requires an arXiv query')
        with self.connection() as client:
            response = client.get('https://export.arxiv.org/api/query', params={
                'search_query': query, 'start': 0, 'max_results': 30, 'sortBy': 'relevance',
            })
            response.raise_for_status()
        root = ET.fromstring(response.content)
        if root.tag != ATOM + 'feed':
            raise ValueError('arXiv did not return a search feed')
        excluded = {paper_key(t) for t in excluded_titles}
        papers = {}
        for entry in root.findall(ATOM + 'entry'):
            identifier = arxiv_id(entry.findtext(ATOM + 'id', ''))
            pid = 'arxiv-' + re.sub(r'v\d+$', '', identifier).replace('/', '-')
            title = ' '.join(entry.findtext(ATOM + 'title', '').split())
            abstract = ' '.join(entry.findtext(ATOM + 'summary', '').split())
            if not title or not abstract:
                raise ValueError('arXiv returned a paper without title or abstract')
            if excluded.intersection(paper_key(t) for t in (pid, title, title.split(':', 1)[0])):
                continue
            metadata = {'paper_id': pid, 'title': title, 'arxiv_id': identifier,
                        'source': 'https://arxiv.org/abs/' + identifier,
                        'source_url': 'https://arxiv.org/abs/' + identifier,
                        'pdf_url': 'https://arxiv.org/pdf/' + identifier,
                        'published': entry.findtext(ATOM + 'published', '')[:10],
                        'authors': [a.findtext(ATOM + 'name', '') for a in entry.findall(ATOM + 'author')],
                        'venue': entry.findtext(ARXIV + 'journal_ref', '') or 'arXiv',
                        'origin': 'web'}
            chunk = {**metadata, 'chunk_id': pid + ':abstract', 'section': 'Abstract',
                     'chunk_index': 0, 'text': abstract}
            papers[pid] = {**metadata, 'introduction_chunks': [chunk]}
        return list(papers.values())

    def download(self, identifier, destination):
        url = 'https://arxiv.org/pdf/' + arxiv_id(identifier)
        size = 0
        with self.connection() as client, client.stream('GET', url) as response:
            response.raise_for_status()
            with destination.open('wb') as output:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 50 * 1024 * 1024:
                        raise ValueError('PDF 超过 50 MB，未导入。')
                    output.write(chunk)
        with destination.open('rb') as downloaded:
            if downloaded.read(4) != b'%PDF':
                raise ValueError('下载结果不是 PDF，未导入。')
