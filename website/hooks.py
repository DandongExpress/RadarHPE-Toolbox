"""Turns docs/*.md into the pages of the website, so that GitHub and the website share one text.

- Tutorials.md becomes one page per step.
- Links between the documents point to the new pages, links to other files of the repository point to GitHub.
- A comment like <!-- figure: simulator --> becomes an interactive figure, see static/radar.js.
"""
import posixpath
import re
from pathlib import Path

from mkdocs.structure.files import File
from pymdownx.slugs import slugify

ROOT = Path(__file__).resolve().parents[1]
GITHUB = 'https://github.com/DandongExpress/RadarHPE-Toolbox/blob/main/'
PAGES = {
    'docs/MmWave_Fundamentals.md': 'fundamentals.md',
    'docs/ModelCard.md': 'models.md',
    'docs/Dataset_Preparation.md': 'datasets.md',
    'docs/Instruction.md': 'extend.md',
    'docs/history_changelog.md': 'changelog.md',
}
TUTORIAL = 'docs/Tutorials.md'
FIGURES = {
    'simulator': 'Or try it here. Move the target and watch what changes:\n\n<div data-figure="simulator"></div>',
    'points': 'Compare the three settings here. The points of the last five frames are shown together:\n\n'
              '<div data-figure="player" data-panels="map points true" data-pfa></div>',
    'pose': 'You can also stop the recording, turn the skeleton, or choose the second model of this step:\n\n'
            '<div data-figure="player" data-panels="map points pose"></div>',
}
slug = slugify(case='lower')


def split_tutorial(text):
    """-> {page: text} and {anchor in Tutorials.md: page}."""
    intro, *sections = re.split(r'^## ', text, flags=re.M)
    pages, anchors, extra = {'tutorial/index.md': intro}, {}, []
    for section in sections:
        title = section.split('\n', 1)[0]
        step = re.match(r'Step (\d+)', title)
        if step:
            page = f'tutorial/step-{step.group(1)}.md'
            pages[page] = '# ' + section
        else:
            page = 'tutorial/help.md'
            extra.append(('## ' if extra else '# ') + section)
        anchors[slug(title, '-')] = page
    pages['tutorial/help.md'] = '\n'.join(extra)
    return {page: re.sub(r'\n---\s*$', '\n', body.rstrip()) + '\n' for page, body in pages.items()}, anchors


def convert(text, source, page, anchors):
    """Adapt the links and figures of a document of the repository to its page on the website."""
    def link(match):
        target = match.group(2)
        if re.match(r'[a-z]+:', target):
            return match.group(0)
        path, _, anchor = target.partition('#')
        path = posixpath.normpath(posixpath.join(posixpath.dirname(source), path)) if path else source
        if path == TUTORIAL:
            new, anchor = (anchors[anchor], '') if anchor in anchors else ('tutorial/index.md', '')
        elif path in PAGES:
            new = PAGES[path]
        elif path.startswith('docs/assets/'):
            new = path[len('docs/'):]
        else:
            new = GITHUB + path
        if not new.startswith(GITHUB):
            new = '' if new == page and anchor else posixpath.relpath(new, posixpath.dirname(page) or '.')
        return f'{match.group(1)}{new}{"#" + anchor if anchor else ""})'

    parts = re.split(r'(^ *```.*?^ *```)', text, flags=re.S | re.M)  # leave code alone
    parts[::2] = [re.sub(r'(\]\()([^)\s]+)\)', link, part) for part in parts[::2]]
    return re.sub(r'<!-- figure: (\w+) -->', lambda m: FIGURES[m.group(1)], ''.join(parts))


def on_files(files, config):
    for file in list(files):
        if file.src_uri.endswith('.md'):
            files.remove(file)
    tutorial, anchors = split_tutorial((ROOT / TUTORIAL).read_text(encoding='utf-8'))
    texts = {page: (TUTORIAL, text) for page, text in tutorial.items()}
    for source, page in PAGES.items():
        texts[page] = (source, (ROOT / source).read_text(encoding='utf-8'))
    for page, (source, text) in texts.items():
        files.append(File.generated(config, page, content=convert(text, source, page, anchors)))
    home = '---\ntemplate: home.html\ntitle: Home\nhide: [navigation, toc, footer]\n---\n'
    files.append(File.generated(config, 'index.md', content=home))
    static = Path(__file__).parent / 'static'
    for path in static.rglob('*'):
        if path.is_file():
            uri = f'static/{path.relative_to(static).as_posix()}'
            files.append(File.generated(config, uri, abs_src_path=str(path)))
    return files
