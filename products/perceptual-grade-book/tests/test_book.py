"""Check the two-book source projections and their combined Buck-built site."""
import ast
import hashlib
import html
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import tomllib
import unittest
from urllib.parse import urlsplit
from xml.etree import ElementTree
import zipfile

from pg_book_build import assemble, languages, parts, site, zip_utils


NUMERICAL_CHARTS = {
    'linear-basis', 'tone-curves', 'toe-lift', 'tone-saturation', 'toning-targets',
    'appearance-chroma', 'warp-exposure-effectiveness', 'output-rgb-compression', 'lut-input-grid',
    'lut-interpolation',
}
CHART_PATHS = {
    name: f'assets/figures/{name}.svg'
    for name in NUMERICAL_CHARTS
}
EDITIONS = {
    'user-manual': {'en': 'manual/en', 'zh-Hans': 'manual/zh-Hans'},
    'technical-report': {'en': 'technical/en'},
}
RELEASE_PACKAGES = {
    'perceptual_grade-v0.1.0-alpha.zip': '5583a24ce539d989138e19e58245e8f52a121e2d92e80fc27ae7bafbace7a031',
    'perceptual_grade_dctl-v0.1.0-alpha.zip': '1840bebe3eff864c63468f382c537bdd6fe8af0fdf5e76f35abb75e75ad82f12',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(root):
    return {path.relative_to(root).as_posix(): sha(path)
            for path in sorted(root.rglob('*')) if path.is_file()}


def markdown_files(root):
    return {path.relative_to(root).as_posix() for path in root.rglob('*.md')
            if path.name != 'SUMMARY.md'
            and path.relative_to(root).parts[0] not in ('assets', 'downloads')}


def selected_chapters(root, directories):
    return {'README.md'} | {
        path.relative_to(root).as_posix()
        for directory in directories for path in (root / directory).rglob('*.md')
    }


def assignment(path, name):
    for statement in ast.parse(path.read_text()).body:
        if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name
                for target in statement.targets):
            return ast.literal_eval(statement.value)
    raise AssertionError(f'Missing {name} in {path}')


class BookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Path(__file__).parent
        cls.docs = cls.resources / 'docs'
        cls.packages = cls.resources / 'published-packages'
        cls.inputs = cls.resources / 'book-inputs'
        cls.assets = [cls.resources / name for name in
                      ('generated-assets', 'diagram-assets', 'cdn-assets')]
        cls.output = (cls.resources / 'site').resolve()
        cls.book = cls.docs / 'book'
        cls.manifest_path = cls.resources / 'release-package-manifest.json'
        cls.manifest = json.loads(cls.manifest_path.read_text())
        cls.publication = json.loads((cls.output / 'site-manifest.json').read_text())
        cls.manual = cls.inputs / 'user-manual'
        cls.report = cls.inputs / 'technical-report'
        cls.policy_figures = json.loads((cls.resources / 'policy-figures.json').read_text())['figures']
        manual_chapters, manual_localized = site.check_language_chapters(cls.manual)
        report_chapters = site.check_chapters(cls.report)
        cls.chapters = {'user-manual': manual_chapters, 'technical-report': report_chapters}
        cls.localized = {'user-manual': manual_localized,
                         'technical-report': {'en': report_chapters}}

    def test_authored_and_generated_inputs_are_assembled(self):
        self.assertEqual(self.manifest['schema'], 1)
        self.assertEqual(inventory(self.packages), self.manifest['files'])
        self.assertFalse(any((self.book / 'src/assets/icons').glob('*.png')))
        sources = inventory(self.book)
        for root in [*self.assets, self.packages]:
            incoming = inventory(root)
            self.assertFalse(sources.keys() & incoming.keys())
            sources.update(incoming)
        self.assertEqual({path.name for path in self.inputs.iterdir()}, set(EDITIONS))
        for book_name in EDITIONS:
            assembled = self.inputs / book_name
            self.assertFalse((assembled / 'src/vendor').exists())
            config = tomllib.loads((assembled / 'book.toml').read_text())
            title = 'User Manual' if book_name == 'user-manual' else 'Technical Report'
            self.assertEqual(config['book']['title'], 'Perceptual Grade ' + title)
            for name, digest in inventory(assembled).items():
                with self.subTest(book=book_name, path=name):
                    if name == 'book.toml' or name.endswith('/SUMMARY.md'):
                        continue
                    original = ('src/report/README.md'
                                if book_name == 'technical-report' and name == 'src/README.md'
                                else name)
                    self.assertIn(original, sources)
                    self.assertEqual(digest, sources[original])
            for name, digest in sources.items():
                if name.startswith(('src/assets/', 'src/downloads/', 'theme/', 'diagrams/')):
                    if name.startswith('src/downloads/') and name.endswith('.md'):
                        continue
                    with self.subTest(book=book_name, shared=name):
                        self.assertEqual(sha(assembled / name), digest)

    def test_books_cover_the_authored_content_with_the_requested_languages(self):
        manual_chapters = selected_chapters(self.book / 'src', ('guide', 'reference'))
        report_chapters = selected_chapters(self.book / 'src', ('theory', 'development', 'reference'))
        report_downloads = {
            path.relative_to(self.book / 'src').as_posix()
            for path in (self.book / 'src/downloads').rglob('*.md')
        }
        for language, directory in (('en', 'src'), ('zh-Hans', 'zh-Hans')):
            with self.subTest(language=language):
                self.assertEqual(markdown_files(self.manual / directory), manual_chapters)
                self.assertEqual(set(self.localized['user-manual'][language]), manual_chapters)
                self.assertEqual(selected_chapters(self.book / directory, ('guide', 'reference')),
                                 manual_chapters)
                for excluded in ('theory', 'development', 'report'):
                    self.assertFalse((self.manual / directory / excluded).exists())
        self.assertEqual(markdown_files(self.report / 'src'), report_chapters)
        self.assertEqual({path.relative_to(self.report / 'src').as_posix()
                          for path in (self.report / 'src/downloads').rglob('*.md')},
                         report_downloads)
        self.assertEqual(set(self.localized['technical-report']['en']), report_chapters)
        self.assertFalse((self.report / 'zh-Hans').exists())
        self.assertFalse((self.report / 'src/guide').exists())
        self.assertFalse((self.output / 'technical/zh-Hans').exists())
        source_chapters = markdown_files(self.book / 'src') - {'report/README.md'}
        self.assertEqual(manual_chapters | report_chapters, source_chapters)

    def test_each_edition_preserves_its_authored_summary(self):
        for assembled, authored in (
                ('user-manual/src/SUMMARY.md', 'src/SUMMARY.md'),
                ('user-manual/zh-Hans/SUMMARY.md', 'zh-Hans/SUMMARY.md'),
                ('technical-report/src/SUMMARY.md', 'src/report/SUMMARY.md')):
            with self.subTest(edition=assembled):
                self.assertEqual((self.inputs / assembled).read_bytes(),
                                 (self.book / authored).read_bytes())

    def test_every_manual_chapter_has_substantive_chinese_content(self):
        for chapter in self.localized['user-manual']['en']:
            with self.subTest(chapter=chapter):
                english = (self.manual / 'src' / chapter).read_text()
                chinese = (self.manual / 'zh-Hans' / chapter).read_text()
                body = '\n'.join(line for line in chinese.splitlines()
                                 if not line.startswith(('#', '>')))
                self.assertGreater(len(re.findall(r'[\u3400-\u9fff]', body)), 100)
                self.assertEqual(re.findall(r'^(#{2,6}) ', chinese, re.M),
                                 re.findall(r'^(#{2,6}) ', english, re.M))

    def test_core_chinese_workflow_chapters_are_complete_translations(self):
        controls = {
            'workflow': ('Linear', 'Warp', 'Tone', 'Toning', 'Appearance', 'Output'),
            'linear': ('Exposure', 'Match White', 'Working White', 'Balance', 'Spread',
                       'Heading', 'ACEScg'),
            'tone': ('Black Level', 'Toe Lift EV', 'Input Midtones EV',
                     'Input Highlights EV', 'White Contrast', '趾部提亮 EV', '中间调对比度',
                     '叠加影调曲线', 'Node-Owned Grade'),
            'color': ('扭曲', '分区调色', '外观', '输出', '饱和度对比度',
                      '中点密度', '阴影饱和度', '高光饱和度', 'M / |J|',
                      '压缩起点', '压缩强度', '压缩密度', '裁切负值'),
        }
        for name, required in controls.items():
            with self.subTest(chapter=name):
                english = (self.manual / 'src/guide' / (name + '.md')).read_text()
                chinese = (self.manual / 'zh-Hans/guide' / (name + '.md')).read_text()
                # A title and scope notice cannot satisfy a translated chapter.
                body = '\n'.join(line for line in chinese.splitlines()
                                 if not line.startswith(('#', '>')))
                self.assertGreater(len(re.findall(r'[\u3400-\u9fff]', body)), 180)
                self.assertEqual(len(re.findall(r'^## ', chinese, re.M)),
                                 len(re.findall(r'^## ', english, re.M)))
                image_refs = re.compile(r'(?:src|data-still)="([^"]+)"|!\[[^]]*\]\([^)]+\)')
                self.assertEqual(image_refs.findall(english), [])
                self.assertEqual(image_refs.findall(chinese), [])
                self.assertEqual(re.findall(r'\]\(([^)]+)\)', chinese),
                                 re.findall(r'\]\(([^)]+)\)', english))
                self.assertEqual(re.findall(r'\\\((.*?)\\\)', chinese),
                                 re.findall(r'\\\((.*?)\\\)', english))
                self.assertNotIn('assets/demos/', chinese)
                self.assertNotIn('data-still', chinese)
                for marker in required:
                    self.assertIn(marker, chinese)

    def test_both_license_pages_explain_source_and_release_terms(self):
        repository = 'https://github.com/rei277hz/chromaticity/blob/main/'
        for book_name, language, directory in (
                ('user-manual', 'en', 'src'), ('user-manual', 'zh-Hans', 'zh-Hans'),
                ('technical-report', 'en', 'src')):
            source = (self.book / directory / 'reference/license.md').read_text()
            rendered = html.unescape(
                (self.output / EDITIONS[book_name][language] / 'reference/license.html').read_text())
            for stage, text in (('source', source), ('rendered', rendered)):
                with self.subTest(book=book_name, language=language, stage=stage):
                    for marker in ('MIT OR Apache-2.0', 'GPL-3.0-or-later',
                                   'DCTL', 'CC0 1.0'):
                        self.assertIn(marker, text)
                    corresponding_source = ('Corresponding Source' if language == 'en'
                                             else '对应源代码')
                    self.assertIn(corresponding_source, text)
                    self.assertIn('SHA-256', text)
                    for package_name in RELEASE_PACKAGES:
                        self.assertIn(package_name, text)
                    for license_name in ('LICENSE-MIT', 'LICENSE-APACHE'):
                        self.assertIn(repository + license_name, text)
        credits = (self.book / 'src/reference/credits.md').read_text()
        self.assertIn('10.1002/col.22792', credits)
        self.assertIn('Colour', credits)

    def test_generated_provenance_uses_stable_input_names(self):
        for name in ('numerical-figures', 'host-screenshots',
                     'grade-policy-diagrams'):
            document = self.output / 'downloads/provenance' / (name + '.json')
            provenance = json.loads(document.read_text())
            self.assertEqual(provenance['invocation'], 'buck2')
            self.assertTrue(provenance['inputs'])
            self.assertTrue(provenance['outputs'])
            for filename, digest in provenance['inputs'].items():
                with self.subTest(producer=name, input=filename):
                    path = PurePosixPath(filename)
                    self.assertFalse(path.is_absolute())
                    self.assertNotIn('..', path.parts)
                    self.assertNotIn('buck-out', path.parts)
                    self.assertRegex(digest, r'^[0-9a-f]{64}$')

    def test_rendered_links_and_manifest(self):
        checks = site.validate_site(self.output)
        self.assertEqual(checks['cdn_font_files'], 2)
        self.assertEqual(checks['cdn_katex_files'], 2)
        self.assertGreater(checks['html_pages'], sum(
            len(chapters) for editions in self.localized.values() for chapters in editions.values()))
        self.assertEqual(self.publication['validation'], checks)
        self.assertEqual(self.publication['invocation'], 'buck2')
        self.assertEqual(self.publication['build_target'],
                         'root//products/perceptual-grade-book:site')
        self.assertEqual(self.publication['tools'],
                         site.tool_pins(self.resources / 'tool-pins.bzl',
                                        self.resources / 'rust-versions.json'))
        self.assertEqual(self.publication['rust_dependencies'],
                         json.loads((self.resources / 'rust-versions.json').read_text()))
        self.assertEqual(self.publication['rust_dependencies_sha256'],
                         sha(self.resources / 'rust-versions.json'))
        self.assertNotIn('archives', self.publication['tools']['mdbook'])
        self.assertEqual(self.publication['tool_definitions_sha256'],
                         sha(self.resources / 'tool-pins.bzl'))
        self.assertEqual(self.publication['builder_sha256'], sha(site.__file__))
        self.assertEqual(self.publication['part_numbering_sha256'], sha(parts.__file__))
        self.assertEqual(self.publication['language_builder_sha256'], sha(languages.__file__))
        self.assertEqual((self.resources / 'site-manifest.json').read_bytes(),
                         (self.output / 'site-manifest.json').read_bytes())
        actual = inventory(self.output)
        actual.pop('site-manifest.json')
        self.assertEqual(actual, self.publication['site_files'])
        self.assertEqual(self.publication['input_files'], inventory(self.inputs))

    def test_book_editions_and_navigation(self):
        self.assertEqual(self.publication['languages'], self.localized)
        self.assertEqual(self.publication['chapters'], self.chapters)
        for book_name, editions in EDITIONS.items():
            for language, route in editions.items():
                edition = self.output / route
                for chapter in self.localized[book_name][language]:
                    with self.subTest(book=book_name, language=language, chapter=chapter):
                        page = 'index.html' if chapter == 'README.md' else chapter.removesuffix('.md') + '.html'
                        text = (edition / page).read_text()
                        self.assertIn(f'<html lang="{language}"', text)
                        self.assertNotIn('class="nav-wrapper"', text)
                        if book_name == 'user-manual':
                            self.assertIn('class="language-picker"', text)
                            self.assertIn('data-book-language="en"', text)
                            self.assertIn('data-book-language="zh-Hans"', text)
                            self.assertNotIn('class="language-unavailable"', text)
                        else:
                            self.assertNotIn('class="language-picker"', text)
                            self.assertNotIn('hreflang="zh-Hans"', text)
                search = next(edition.glob('searchindex-*.js')).read_text()
                section = 'guide' if book_name == 'user-manual' else 'theory'
                for page in (section + '/linear.html', 'reference/credits.html'):
                    self.assertIn(page, search)
                excluded = ('theory/', 'development/') if book_name == 'user-manual' else ('guide/',)
                toc = (edition / 'toc.html').read_text()
                for prefix in excluded:
                    self.assertNotIn('href="' + prefix, toc)
                    self.assertNotIn(prefix + 'linear.html', search)
                numbers = dict(re.findall(
                    r'<a href="([^"]+)"[^>]*><strong aria-hidden="true">([^<]+)</strong>', toc))
                if book_name == 'user-manual':
                    self.assertEqual(numbers['guide/install.html'], '1.')
                    self.assertEqual(numbers['guide/linear.html'], '2.1.')
                else:
                    self.assertEqual(numbers['theory/linear.html'], '1.')
                    self.assertEqual(numbers['development/architecture.html'], '1.')
                self.assertNotRegex(toc, r'href="[^"]*#')
        chinese_search = next((self.output / 'manual/zh-Hans').glob('searcher-*.js')).read_text()
        self.assertIn('window.PGChineseSearch.create', chinese_search)
        self.assertTrue((self.output / 'manual/chinese-search.js').is_file())
        self.assertIn('data-language-entry="true"', (self.output / 'manual/index.html').read_text())
        landing = self.output / 'index.html'
        targets = {site.local_target(self.output, landing, ref, False)
                   for ref, runtime in site.Page(landing.read_text()).refs if not runtime}
        self.assertIn(self.output / 'manual/index.html', targets)
        self.assertIn(self.output / 'technical/en/index.html', targets)
        self.assertFalse((self.output / 'en').exists())
        self.assertFalse((self.output / 'zh-Hans').exists())

    def test_cross_book_links_reach_the_correct_edition(self):
        destinations = (
            ('manual/en/index.html', 'technical/en/index.html'),
            ('manual/zh-Hans/index.html', 'technical/en/index.html'),
            ('technical/en/index.html', 'manual/en/index.html'),
            ('manual/en/guide/render-methods.html', 'technical/en/development/policies.html'),
            ('manual/zh-Hans/guide/render-methods.html', 'technical/en/development/policies.html'),
            ('manual/en/guide/tone.html', 'technical/en/theory/tone.html'),
            ('manual/zh-Hans/guide/tone.html', 'technical/en/theory/tone.html'),
        )
        for origin, destination in destinations:
            page = self.output / origin
            with self.subTest(origin=origin, destination=destination):
                published_path = '/perceptual-grade/' + destination
                references = [ref for ref, runtime in site.Page(page.read_text()).refs if not runtime]
                self.assertTrue(any(
                    (urlsplit(ref).path == published_path if urlsplit(ref).netloc
                     else site.local_target(self.output, page, ref, False) == self.output / destination)
                    for ref in references
                ))

    def test_current_reference_scope_and_stage_contract(self):
        source = self.report / 'src'
        intro = (source / 'README.md').read_text()
        architecture = (source / 'development/architecture.md').read_text()
        color = (source / 'theory/color.md').read_text()
        guard = (source / 'theory/hk-guard.md').read_text()
        tone = (source / 'theory/tone.md').read_text()
        self.assertIn('PG 0.1.3', intro)
        self.assertIn('libraries/perceptual-grade-lut-fit', intro)
        resolve = architecture.split('## Resolve DCTL product', 1)[1].split('\n## ', 1)[0]
        stage_names = (
            'Linear', 'Hue and Density', 'Tone', 'Regional Saturation', 'Black Level', 'Toning',
            'Saturation', 'Warp Exposure', 'Optional Output',
        )
        self.assertEqual(re.findall(r'^\| ([^|]+?) \|', resolve, re.M),
                         ['Operation', *stage_names])
        self.assertIn('Open Inverse', resolve)
        self.assertIn('## Warp Exposure', color)
        self.assertIn('## Six-anchor Warp', color)
        self.assertIn('## Toning', color)
        self.assertIn('## Appearance', color)
        self.assertIn('## Measure gamut capacity', guard)
        self.assertIn('## PG 0.1.3 Output shoulder', guard)
        self.assertIn('evaluate_stage("output"', guard)
        self.assertIn('## Apply Output once', guard)
        self.assertNotIn('Subtractive Density', guard)
        self.assertNotIn('Saturation Compression', guard)
        self.assertIn('## Regional saturation', tone)
        self.assertIn('## Black Level', tone)
        self.assertIn('203 × 2⁻¹²·⁵, 36.54, 203 and 1,000', tone)
        self.assertIn('J^2+50M', color)
        self.assertIn('−9.5, −5.25, −2 and 0 stops', color)
        rendered = html.unescape((self.output / 'technical/en/development/architecture.html').read_text())
        positions = [rendered.index(f'<td>{name}</td>') for name in stage_names]
        self.assertEqual(positions, sorted(positions))

    def test_blender_policy_chapter_is_only_in_the_english_edition(self):
        relative = 'development/policies.html'
        for route in ('manual/en', 'manual/zh-Hans', 'technical/en'):
            edition = self.output / route
            is_report = route == 'technical/en'
            with self.subTest(route=route):
                self.assertEqual((edition / relative).is_file(), is_report)
                for text in ((edition / 'toc.html').read_text(),
                             next(edition.glob('searchindex-*.js')).read_text()):
                    self.assertEqual(relative in text, is_report)
                printable = (edition / 'print.html').read_text()
                self.assertEqual('illustrations/grade-policy/' in printable, is_report)

    def test_blender_policy_figures_are_accessible_declared_svg_outputs(self):
        provenance = json.loads((self.output / 'downloads/provenance/grade-policy-diagrams.json').read_text())
        self.assertEqual(provenance['renderer']['name'], 'D2')
        self.assertEqual(provenance['renderer']['version'], '0.9.0')
        flags = provenance['renderer']['flags']
        self.assertEqual(flags[flags.index('--layout') + 1], 'elk')
        expected_names = {figure['id'] for figure in self.policy_figures}
        label_check = provenance['label_check']
        self.assertEqual(label_check['schema'], 1)
        self.assertEqual(label_check['engine'], 'Chromium')
        self.assertEqual(label_check['tolerance_svg_units'], 0.5)
        self.assertRegex(label_check['checker_sha256'], r'^[0-9a-f]{64}$')
        self.assertTrue(label_check['browser_version'])
        self.assertTrue(label_check['playwright_version'])
        self.assertEqual(set(label_check['figures']), expected_names)
        for name, checked in label_check['figures'].items():
            with self.subTest(label_geometry=name):
                self.assertGreater(checked['label_count'], 0)
                self.assertGreater(checked['embedded_font_count'], 0)
                self.assertEqual(checked['collision_count'], 0)
        self.assertEqual(set(provenance['outputs']), {
            f'assets/illustrations/grade-policy/{name}.svg' for name in expected_names
        })
        chapter = self.output / 'technical/en/development/policies.html'
        referenced = {site.local_target(self.output, chapter, ref, False)
                      for ref, _ in site.Page(chapter.read_text()).refs
                      if 'illustrations/grade-policy/' in ref}
        self.assertEqual(referenced, {self.output / name for name in provenance['outputs']})
        svg_namespace = '{http://www.w3.org/2000/svg}'
        for name, expected_hash in provenance['outputs'].items():
            with self.subTest(figure=name):
                path = self.output / name
                self.assertEqual(sha(path), expected_hash)
                root = ElementTree.parse(path).getroot()
                self.assertEqual(root.tag, svg_namespace + 'svg')
                self.assertEqual(root.get('role'), 'img')
                self.assertTrue(root.get('viewBox'))
                for dimension in ('width', 'height'):
                    self.assertGreater(int(root.get(dimension)), 0)
                labels = root.get('aria-labelledby', '').split()
                self.assertEqual(len(labels), 2)
                for element_name, label in zip(('title', 'desc'), labels):
                    element = root.find(svg_namespace + element_name + f'[@id="{label}"]')
                    self.assertIsNotNone(element)
                    self.assertTrue(element.text)

    def test_policy_sources_use_explicit_states_and_elk_conventions(self):
        diagrams = self.book / 'diagrams'
        sources = sorted(diagrams.glob('*.d2'))
        self.assertEqual({path.stem for path in sources},
                         {figure['id'] for figure in self.policy_figures})
        for path in sources:
            text = path.read_text()
            with self.subTest(diagram=path.name):
                self.assertNotIn('after confirmed closure', text.lower())
                for label in re.findall(r':\s*"([^"]*)"', text):
                    self.assertNotIn('->', label)
        bank = (diagrams / '04-bank-publication.d2').read_text()
        self.assertEqual(len(re.findall(r'^terminal:', bank, re.M)), 1)
        self.assertNotRegex(bank, re.compile(r'^closed:', re.M))
        self.assertIn('deliver -> terminal', bank)
        self.assertIn('fail -> terminal', bank)
        absorbing = {
            '03-helper.d2': 1,
            '04-bank-publication.d2': 1,
            '06-resources.d2': 1,
            '08-render-preflight.d2': 2,
            '09-bake.d2': 1,
        }
        for name, count in absorbing.items():
            with self.subTest(absorbing=name):
                self.assertEqual(len(re.findall(r'^\s*style\.double-border: true$',
                                                (diagrams / name).read_text(), re.M)), count)

    def test_numerical_charts_are_accessible_static_vectors(self):
        svg_namespace = '{http://www.w3.org/2000/svg}'
        self.assertEqual(len(CHART_PATHS), 10)
        provenance = json.loads((self.output / 'downloads/provenance/numerical-figures.json').read_text())
        self.assertEqual(provenance['renderer']['name'], 'PGFPlots')
        self.assertEqual({name for name in provenance['outputs'] if name.startswith('images/')},
                         {f'images/{name}.svg' for name in CHART_PATHS})
        for name, relative in CHART_PATHS.items():
            with self.subTest(chart=name):
                path = self.output / relative
                self.assertTrue(path.is_file())
                self.assertFalse(path.with_suffix('.png').exists())
                self.assertEqual(sha(path), provenance['outputs'][f'images/{name}.svg'])
                self.assertEqual(path.read_bytes(), (self.report / 'src' / relative).read_bytes())
                root = ElementTree.parse(path).getroot()
                self.assertEqual(root.tag, svg_namespace + 'svg')
                self.assertEqual(root.get('role'), 'img')
                self.assertTrue(root.get('viewBox'))
                for dimension in ('width', 'height'):
                    self.assertGreater(int(root.get(dimension)), 0)
                # At 96 dpi, 605 by 661 CSS pixels fit the 160 by 175 mm
                # print bounds without shrinking chart labels.
                self.assertLessEqual(int(root.get('width')), 605)
                self.assertLessEqual(int(root.get('height')), 661)
                labels = root.get('aria-labelledby', '').split()
                self.assertEqual(len(labels), 2)
                for tag, identifier in zip(('title', 'desc'), labels):
                    element = root.find(svg_namespace + tag + f'[@id="{identifier}"]')
                    self.assertIsNotNone(element)
                    self.assertTrue(element.text and element.text.strip())
                ids = {element.get('id') for element in root.iter() if element.get('id')}
                for element in root.iter():
                    tag = element.tag.rsplit('}', 1)[-1]
                    self.assertNotIn(tag, {'image', 'script', 'foreignObject', 'text', 'animate',
                                           'animateMotion', 'animateTransform', 'set'})
                    for key, value in element.attrib.items():
                        attribute = key.rsplit('}', 1)[-1]
                        self.assertFalse(attribute.lower().startswith('on'))
                        if attribute in ('href', 'src'):
                            self.assertTrue(value.startswith('#'), value)
                            self.assertIn(value[1:], ids)
                css = '\n'.join(element.text or '' for element in root.iter()
                                if element.tag == svg_namespace + 'style')
                css += '\n' + '\n'.join(value for element in root.iter()
                                         for value in element.attrib.values())
                self.assertNotIn('@import', css.lower())
                for resource in re.findall(r'url\(\s*[\'"]?([^\)\'"\s]+)', css):
                    self.assertTrue(resource.startswith('#'), resource)
                    self.assertIn(resource[1:], ids)

        for route in ('manual/en', 'manual/zh-Hans', 'technical/en'):
            page = self.output / route / 'print.html'
            parsed = site.Page(page.read_text())
            references = {}
            linked = {site.local_target(self.output, page, ref, False)
                      for ref, runtime in parsed.refs if not runtime
                      and Path(urlsplit(ref).path).stem in CHART_PATHS}
            for tag, attrs in parsed.runtime_tags:
                if tag != 'img' or Path(urlsplit(attrs.get('src', '')).path).stem not in CHART_PATHS:
                    continue
                name = Path(urlsplit(attrs['src']).path).stem
                with self.subTest(route=route, chart=name):
                    expected = self.output / CHART_PATHS[name]
                    self.assertEqual(site.local_target(self.output, page, attrs['src'], True), expected)
                    self.assertIn(expected, linked)
                    self.assertTrue(attrs.get('alt', '').strip())
                    self.assertGreater(int(attrs['width']), 0)
                    self.assertGreater(int(attrs['height']), 0)
                    references[name] = expected
            expected_names = set(CHART_PATHS) if route == 'technical/en' else set()
            self.assertEqual(set(references), expected_names)

    def test_chart_source_archive_contains_portable_sources_and_data(self):
        provenance = json.loads((self.output / 'downloads/provenance/numerical-figures.json').read_text())
        path = self.output / 'downloads/chart-sources.zip'
        self.assertEqual(sha(path), provenance['outputs']['chart-sources.zip'])
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            self.assertEqual(names, sorted(set(names)))
            self.assertEqual({name for name in names if name.startswith('plots/')},
                             {f'plots/{name}.tex' for name in CHART_PATHS})
            self.assertTrue(any(name.startswith('tables/') and name.endswith('.dat') for name in names))
            for required in ('figures.json', 'manifest.json', 'numerical-data.json',
                             'plot-style.tex', 'font-paths.tex',
                             'fonts/Tinos-Regular.ttf', 'fonts/Tinos-Bold.ttf',
                             'fonts/Tinos-Italic.ttf', 'fonts/Tinos-BoldItalic.ttf',
                             'fonts/Tinos-OFL.txt', 'fonts/texgyretermes-math.otf',
                             'fonts/TeX-Gyre-Math-LICENSE.txt'):
                self.assertIn(required, names)
                self.assertTrue(archive.read(required))
            figures = json.loads(archive.read('figures.json'))['figures']
            self.assertEqual({figure['id'] for figure in figures}, set(CHART_PATHS))
            scopes = {figure['id']: figure['scope'] for figure in figures}
            self.assertEqual(set(scopes.values()), {'current-reference'})
            source_manifest = json.loads(archive.read('manifest.json'))
            self.assertEqual(source_manifest, provenance['data_provenance'])
            self.assertTrue(source_manifest['inputs'])
            for name, expected in source_manifest['outputs'].items():
                self.assertIn(name, names)
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), expected)
            for item in archive.infolist():
                with self.subTest(source=item.filename):
                    member = PurePosixPath(item.filename)
                    self.assertFalse(member.is_absolute())
                    self.assertNotIn('..', member.parts)
                    self.assertEqual(item.date_time, (1980, 1, 1, 0, 0, 0))
                    self.assertEqual(item.external_attr >> 16, 0o100644)
                    self.assertNotIn(member.suffix, {'.aux', '.log', '.fls', '.xdv', '.dvi', '.fmt', '.pdf', '.svg'})
                    self.assertFalse({'cache', 'config', 'formats', '__pycache__'} & set(member.parts))
                    if member.suffix in {'.json', '.tex', '.dat', '.md', '.txt', '.csv'}:
                        text = archive.read(item.filename).decode('utf-8')
                        for transient in ('buck-out/', '/home/', '/tmp/', '/nix/store/', 'pg-book-latex-'):
                            self.assertNotIn(transient, text)
                        if member.suffix == '.tex':
                            for table in re.findall(r'\{(tables/[^}]+)\}', text):
                                self.assertIn(table, names)

    def test_math_and_shared_runtime_assets(self):
        structure = (self.output / 'technical/en/theory/structure.html').read_text()
        self.assertIn('data-tex="j=J/100"', structure)
        self.assertIn('data-tex="M=\\sqrt{a^2+b^2}"', html.unescape(structure))
        self.assertNotIn('![Published relationship', structure)
        self.assertIn('data-tex=', (self.output / 'technical/en/theory/hk-guard.html').read_text())
        self.assertFalse((self.output / 'vendor').exists())
        self.assertFalse(any(self.output.rglob('*.woff*')))
        katex = json.loads((self.output / 'downloads/provenance/katex.json').read_text())
        self.assertEqual(katex['katex'], assignment(self.resources / 'tool-pins.bzl', 'DOC_TOOLS')['katex'])
        for kind in ('stylesheet', 'script'):
            self.assertIn(katex['katex'][kind]['url'], structure)
            self.assertIn(katex['integrity'][kind], structure)
        for route in ('manual/en', 'manual/zh-Hans', 'technical/en'):
            for shared in ('assets', 'downloads', 'vendor'):
                self.assertFalse((self.output / route / shared).exists())
        fonts = json.loads((self.output / 'downloads/provenance/fonts.json').read_text())
        self.assertEqual(fonts['fonts'], assignment(self.resources / 'tool-pins.bzl', 'DOC_FONTS'))
        for font in fonts['fonts'].values():
            self.assertEqual(sha(self.output / 'downloads/licenses' / font['license']['out']),
                             font['license']['sha256'])
        icons = json.loads((self.output / 'downloads/provenance/favicon.json').read_text())
        for name, expected in icons['outputs'].items():
            self.assertEqual(sha(self.output / name), expected, name)
        for name, source in icons['sources'].items():
            self.assertEqual(sha(self.output / 'assets/icons' / name), source['sha256'])
        self.assertEqual(set(icons['sources']), {
            f'perceptual-grade-{size}-{variant}.png'
            for size in (16, 32, 48, 64, 180, 192, 256, 512)
            for variant in ('transparent', 'opaque')
        })
        webmanifest = json.loads((self.output / 'site.webmanifest').read_text())
        self.assertTrue(any(icon['purpose'] == 'maskable' for icon in webmanifest['icons']))

    def test_published_downloads_and_media(self):
        downloads = self.output / 'downloads'
        self.assertEqual(self.manifest['files'], {
            'src/downloads/' + name: digest for name, digest in RELEASE_PACKAGES.items()
        })
        for name, digest in RELEASE_PACKAGES.items():
            self.assertEqual(sha(downloads / name), digest)
        self.assertFalse(any(path.suffix.lower() == '.dctl' for path in downloads.rglob('*')))
        tutorial = assignment(self.resources / 'tool-pins.bzl', 'TUTORIAL_ASSETS')['colorchecker2014']
        self.assertEqual(sha(downloads / 'ACEScg_ColorChecker2014.exr'), tutorial['sha256'])
        for excluded in ('assets/demos', 'assets/intro', 'downloads/provenance/intro-video.json'):
            self.assertFalse((self.output / excluded).exists())
        generator_buck = (self.resources / 'generators.BUCK').read_text()
        self.assertIn('name = "demos"', generator_buck)
        self.assertIn('name = "intro"', generator_buck)
        for route in ('manual/en', 'manual/zh-Hans'):
            introduction = (self.output / route / 'index.html').read_text()
            with self.subTest(route=route):
                self.assertEqual([ref for ref in site.Page(introduction).iframes
                                  if urlsplit(ref).netloc], [])
                self.assertNotIn('assets/intro/', introduction)
            for page in ('index.html', 'guide/install.html', 'reference/license.html'):
                path = self.output / route / page
                with self.subTest(route=route, page=page):
                    linked = {site.local_target(self.output, path, ref, False)
                              for ref, runtime in site.Page(path.read_text()).refs
                              if not runtime and urlsplit(ref).path.endswith('.zip')}
                    self.assertTrue({downloads / name for name in RELEASE_PACKAGES} <= linked)

    def test_archive_bytes_and_fixed_metadata(self):
        expected = inventory(self.output)
        archive_path = self.resources / 'site.zip'
        with zipfile.ZipFile(archive_path) as archive:
            self.assertEqual(archive.namelist(), sorted(expected))
            for required in ('index.html', 'manual/index.html', 'manual/en/index.html',
                             'manual/zh-Hans/index.html', 'technical/en/index.html'):
                self.assertIn(required, archive.namelist())
            self.assertFalse(any(name.startswith('technical/zh-Hans/')
                                 for name in archive.namelist()))
            self.assertIsNone(archive.testzip())
            for item in archive.infolist():
                with self.subTest(path=item.filename):
                    self.assertEqual(item.date_time, (1980, 1, 1, 0, 0, 0))
                    self.assertEqual(item.external_attr >> 16, 0o100644)
                    self.assertEqual(hashlib.sha256(archive.read(item.filename)).hexdigest(),
                                     expected[item.filename])
        checksums = json.loads((self.resources / 'SHA256.json').read_text())
        self.assertEqual(checksums['perceptual-grade-site.zip'],
                         {'sha256': sha(archive_path), 'bytes': archive_path.stat().st_size})
        with tempfile.TemporaryDirectory() as temporary:
            rebuilt = Path(temporary) / 'site.zip'
            zip_utils.write_zip(rebuilt, zip_utils.files(self.output))
            self.assertEqual(sha(rebuilt), sha(archive_path))


class LanguageEditionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.book = Path(temporary.name)
        self.english = ['README.md', 'guide/common.md', 'reference/license.md']
        self.chinese = list(self.english)
        for directory, chapters in (('src', self.english), ('zh-Hans', self.chinese)):
            for name in chapters:
                path = self.book / directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('# Fixture chapter\n')
            self.write_summary(directory, chapters)

    def write_summary(self, directory, chapters):
        (self.book / directory / 'SUMMARY.md').write_text(
            '# Summary\n\n' + ''.join(f'- [Chapter]({name})\n' for name in chapters)
        )

    def test_every_manual_chapter_has_a_matching_translation(self):
        english, localized = site.check_language_chapters(self.book)
        self.assertEqual(english, self.english)
        self.assertEqual(localized, {'en': self.english, 'zh-Hans': self.chinese})

    def test_missing_translation_fails(self):
        (self.book / 'zh-Hans/guide/common.md').unlink()
        self.write_summary('zh-Hans', ['README.md', 'reference/license.md'])
        with self.assertRaisesRegex(ValueError, 'Simplified Chinese manual chapter paths must match'):
            site.check_language_chapters(self.book)

    def test_reordered_translation_fails(self):
        self.write_summary('zh-Hans', ['README.md', 'reference/license.md', 'guide/common.md'])
        with self.assertRaisesRegex(ValueError, 'Simplified Chinese manual chapter paths must match'):
            site.check_language_chapters(self.book)

    def test_unlisted_chinese_copy_is_rejected(self):
        copy = self.book / 'zh-Hans/development/policies.md'
        copy.parent.mkdir(parents=True)
        copy.write_text('# Accidental English fallback\n')
        with self.assertRaisesRegex(ValueError, 'unlisted chapters'):
            site.check_language_chapters(self.book)

    def test_manual_language_menu_links_to_each_matching_chapter(self):
        labels = {
            language: {'name': name, 'choose': 'Choose language', 'ui': {}}
            for language, name in (('en', 'English'), ('zh-Hans', '简体中文'))
        }
        markup = '<html><head></head><body><div class="right-buttons"></div></body></html>'
        for page in (Path('guide/common.html'), Path('reference/license.html')):
            with self.subTest(page=page):
                rendered = languages.language_chrome(markup, page, 'en', labels)
                self.assertIn('data-book-language="en"', rendered)
                self.assertNotIn('aria-disabled="true"', rendered)
                self.assertIn('data-book-language="zh-Hans"', rendered)
                self.assertIn('hreflang="zh-Hans"', rendered)
                self.assertIn('../../zh-Hans/' + page.as_posix(), rendered)


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.docs = self.root / 'docs'
        self.assets = self.root / 'assets'
        self.packages = self.root / 'packages'
        source = self.docs / 'book/src'
        source.mkdir(parents=True)
        (self.docs / 'book/book.toml').write_text(
            '[book]\ntitle = "Handbook"\nlanguage = "en"\nsrc = "src"\n')
        self.chapters = {
            'src': ['README.md', 'guide/install.md', 'reference/license.md'],
            'src/report': ['README.md', 'theory/model.md',
                           'development/architecture.md', 'reference/license.md'],
            'zh-Hans': ['README.md', 'guide/install.md', 'reference/license.md'],
        }
        texts = {
            'src/README.md': '# User Manual\n',
            'src/guide/install.md': '# Install\n',
            'src/reference/license.md': '# License\n',
            'src/report/README.md': '# Technical Report\n',
            'src/theory/model.md': '# Model\n',
            'src/development/architecture.md': '# Architecture\n',
            'zh-Hans/README.md': '# 用户手册\n',
            'zh-Hans/guide/install.md': '# 安装\n',
            'zh-Hans/reference/license.md': '# 许可\n',
        }
        for name, value in texts.items():
            path = self.docs / 'book' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
        (source / 'downloads/measurement.md').parent.mkdir(parents=True)
        (source / 'downloads/measurement.md').write_text('# Downloadable measurement\n')
        for summary_root, chapters in self.chapters.items():
            target = self.docs / 'book' / summary_root / 'SUMMARY.md'
            target.parent.mkdir(parents=True, exist_ok=True)
            self.write_summary(target, chapters)
        self.asset = self.assets / 'src/assets/figure.png'
        self.asset.parent.mkdir(parents=True)
        self.asset.write_bytes(b'generated figure')
        self.downloads = [self.packages / 'src/downloads' / name for name in RELEASE_PACKAGES]
        self.downloads[0].parent.mkdir(parents=True)
        for download in self.downloads:
            download.write_bytes(('fixture ' + download.name).encode())
        self.manifest = self.root / 'release-package-manifest.json'
        self.spec = {'schema': 1, 'files': inventory(self.packages)}
        self.write_manifest()
        self.output = self.root / 'assembled'

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.spec))

    @staticmethod
    def write_summary(path, chapters):
        path.write_text('# Summary\n\n' + ''.join(f'- [Chapter]({name})\n' for name in chapters))

    def build(self, assets=None):
        return assemble.assemble(self.docs, [self.assets] if assets is None else assets,
                                 self.packages, self.manifest, self.output)

    def test_chapter_edits_and_new_generator_results_are_build_inputs(self):
        chapter = self.docs / 'book/src/README.md'
        chapter.write_text('# Edited chapter\n')
        self.asset.write_bytes(b'regenerated figure')
        assembled = self.build()
        manual, report = assembled / 'user-manual', assembled / 'technical-report'
        self.assertEqual((manual / 'src/README.md').read_bytes(), chapter.read_bytes())
        self.assertEqual((report / 'src/README.md').read_bytes(),
                         (self.docs / 'book/src/report/README.md').read_bytes())
        self.assertEqual((report / 'src/theory/model.md').read_bytes(),
                         (self.docs / 'book/src/theory/model.md').read_bytes())
        self.assertFalse((manual / 'src/theory').exists())
        self.assertFalse((report / 'src/guide').exists())
        for edition in (manual, report):
            self.assertEqual((edition / 'src/assets/figure.png').read_bytes(), self.asset.read_bytes())
            for download in self.downloads:
                self.assertEqual((edition / 'src/downloads' / download.name).read_bytes(),
                                 download.read_bytes())
            self.assertEqual((edition / 'src/downloads/measurement.md').read_text(),
                             '# Downloadable measurement\n')
        self.assertFalse((report / 'zh-Hans').exists())

    def test_read_only_sources_produce_writable_private_assembly(self):
        before = {name: inventory(root) for name, root in
                  [('docs', self.docs), ('assets', self.assets), ('packages', self.packages)]}
        for root in (self.docs, self.assets, self.packages):
            for path in root.rglob('*'):
                if path.is_file():
                    path.chmod(0o444)
        directories = [path for path in self.docs.rglob('*') if path.is_dir()]
        for path in reversed(directories):
            self.addCleanup(path.chmod, 0o755)
            path.chmod(0o555)
        assembled = self.build()
        for path in (assembled / 'user-manual/book.toml',
                     assembled / 'user-manual/src/README.md',
                     assembled / 'user-manual/zh-Hans/README.md',
                     assembled / 'technical-report/src/README.md',
                     assembled / 'technical-report/src/assets/figure.png',
                     *(assembled / 'technical-report/src/downloads' / download.name
                       for download in self.downloads)):
            self.assertTrue(path.stat().st_mode & 0o200, str(path))
            path.write_bytes(path.read_bytes() + b'\nprivate staging edit')
        for name, root in [('docs', self.docs), ('assets', self.assets), ('packages', self.packages)]:
            self.assertEqual(inventory(root), before[name])

    def test_missing_package_fails_before_assembly(self):
        self.downloads[0].unlink()
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_tampered_package_fails_before_assembly(self):
        self.downloads[0].write_bytes(b'changed bytes')
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_unlisted_package_fails(self):
        (self.downloads[0].parent / 'unlisted.zip').write_bytes(b'unregistered')
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_generated_file_cannot_replace_authored_chapter(self):
        (self.assets / 'src/README.md').write_text('# Replacement chapter\n')
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_generated_file_cannot_introduce_an_unlisted_chapter(self):
        path = self.assets / 'src/guide/generated.md'
        path.parent.mkdir(parents=True)
        path.write_text('# Generated chapter\n')
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_package_file_cannot_replace_generated_file(self):
        conflict = self.assets / 'src/downloads' / self.downloads[0].name
        conflict.parent.mkdir(parents=True)
        conflict.write_bytes(self.downloads[0].read_bytes())
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_two_generators_cannot_own_the_same_path(self):
        with self.assertRaises(ValueError):
            self.build([self.assets, self.assets])
        self.assertFalse(self.output.exists())

    def test_file_cannot_shadow_an_authored_directory(self):
        (self.assets / 'src').rename(self.assets / 'old-src')
        (self.assets / 'src').write_bytes(b'conflict')
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_invalid_package_manifest_path_fails(self):
        self.spec['files']['../outside'] = '0' * 64
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_chinese_technical_chapter_is_rejected(self):
        unexpected = self.docs / 'book/zh-Hans/theory/model.md'
        unexpected.parent.mkdir(parents=True)
        unexpected.write_text('# 不应出现的技术章节\n')
        with self.assertRaisesRegex(ValueError, 'Simplified Chinese SUMMARY must cover exactly'):
            self.build()
        self.assertFalse(self.output.exists())


class RenderingFailureTests(unittest.TestCase):
    def test_cross_book_routing_preserves_fragments_and_queries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            report = root / 'technical/en/theory/model.html'
            report.parent.mkdir(parents=True)
            report.write_text('<a href="../guide/common.html#manual-detail">Manual</a>')
            for language in ('en', 'zh-Hans'):
                chapter = root / 'manual' / language / 'guide/common.html'
                chapter.parent.mkdir(parents=True)
                chapter.write_text(
                    '<a href="../theory/model.html?x=1&amp;y=2#technical-detail">Report</a>'
                    '<a href="common.html#manual-detail">Same book</a>'
                    '<a href="https://example.org/theory/model.html">External</a>')
            self.assertEqual(site.repair_cross_book_links(root), 3)
            for language in ('en', 'zh-Hans'):
                chapter = root / 'manual' / language / 'guide/common.html'
                self.assertIn(
                    'href="../../../technical/en/theory/model.html?x=1&amp;y=2#technical-detail"',
                    chapter.read_text())
                self.assertIn('href="common.html#manual-detail"', chapter.read_text())
                self.assertIn('href="https://example.org/theory/model.html"', chapter.read_text())
            self.assertIn('href="../../../manual/en/guide/common.html#manual-detail"', report.read_text())
            self.assertEqual(site.repair_cross_book_links(root), 0)

    def test_unresolved_cross_book_destination_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            chapter = root / 'manual/en/guide/common.html'
            chapter.parent.mkdir(parents=True)
            chapter.write_text('<a href="../theory/absent.html">Missing report chapter</a>')
            with self.assertRaisesRegex(ValueError, 'Unresolved cross-book link'):
                site.repair_cross_book_links(root)

    def test_markdown_download_repair_preserves_other_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            book, output = root / 'book', root / 'site'
            source = book / 'src/downloads/nested/report.md'
            source.parent.mkdir(parents=True)
            source.write_bytes(b'# Original downloadable report\n')
            chapter = output / 'technical/en/development/testing.html'
            chapter.parent.mkdir(parents=True)
            chapter.write_text(
                '<a href="../../../downloads/nested/report.html?x=1&amp;y=2#section">Report</a>'
                '<a href="https://example.org/downloads/nested/report.html">External</a>'
                '<a href="../../../downloads/existing.html">Existing HTML</a>'
                '<a href="missing.html">Unrelated missing HTML</a>')
            (chapter.parent / 'missing.md').write_text('# Not a download\n')
            printable = output / 'technical/en/print.html'
            printable.write_text('<a href="../../downloads/nested/report.html">Report</a>')
            site.copy_markdown_downloads(book, output)
            self.assertEqual((output / 'downloads/nested/report.md').read_bytes(), source.read_bytes())
            for suffix in ('.html', '.md'):
                (output / ('downloads/existing' + suffix)).write_text('Existing download')
            self.assertEqual(site.restore_markdown_download_links(output), 2)
            self.assertIn('href="../../../downloads/nested/report.md?x=1&amp;y=2#section"', chapter.read_text())
            self.assertIn('href="../../downloads/nested/report.md"', printable.read_text())
            for unchanged in ('https://example.org/downloads/nested/report.html',
                              '../../../downloads/existing.html', 'missing.html'):
                self.assertIn('href="' + unchanged + '"', chapter.read_text())
            self.assertEqual(site.restore_markdown_download_links(output), 0)

    def test_math_preserves_code_literals_and_paragraph_separation(self):
        sample = '$$\nH^2=J_A^2+66C\n$$\n\n![Chart](chart.png)\n\n## Next\n'
        converted = site.prepare_math(sample)
        self.assertIn('</div>\n\n', converted)
        self.assertIn('![Chart](chart.png)', converted)
        literal = '`\\(H\\)` and ``\\(C\\)``\n\n```text\n\\(a\\)\n```\n'
        self.assertEqual(site.prepare_math(literal), literal)

    def test_publication_rejects_broken_fragment_and_external_script(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / 'downloads/provenance').mkdir(parents=True)
            (root / 'downloads/provenance/fonts.json').write_text('{"fonts": {}}')
            (root / 'downloads/provenance/katex.json').write_text(json.dumps({
                'katex': {'version': '0.19.0',
                          'stylesheet': {'url': 'https://cdn.jsdelivr.net/npm/katex@0.19.0/dist/katex.min.css'},
                          'script': {'url': 'https://cdn.jsdelivr.net/npm/katex@0.19.0/dist/katex.min.js'}},
                'integrity': {'stylesheet': 'sha384-fixture', 'script': 'sha384-fixture'},
            }))
            (root / '.nojekyll').write_bytes(b'')
            page = root / 'index.html'
            for markup, message in (
                ('<a href="#absent">Broken fragment</a>', 'Broken fragment'),
                ('<script src="https://example.com/math.js"></script>', 'External runtime resource'),
                ('<img src="missing.png">', 'Broken local link'),
                ('<script defer src="https://cdn.jsdelivr.net/npm/katex@0.19.0/dist/katex.min.js" '
                 'crossorigin="anonymous"></script>', 'Invalid CDN KaTeX integration'),
                ('<script defer src="https://cdn.jsdelivr.net/npm/katex@0.19.0/dist/katex.min.js" '
                 'crossorigin="anonymous" integrity="sha384-wrong"></script>', 'Invalid CDN KaTeX integration'),
                ('<script defer src="https://cdn.jsdelivr.net/npm/katex@latest/dist/katex.min.js" '
                 'crossorigin="anonymous" integrity="sha384-fixture"></script>', 'External runtime resource'),
                ('<img src="https://cdn.jsdelivr.net/npm/katex@0.19.0/dist/katex.min.js" '
                 'crossorigin="anonymous" integrity="sha384-fixture">', 'Invalid CDN KaTeX integration'),
                ('<script async src="https://cdn.jsdelivr.net/npm/katex@0.19.0/dist/katex.min.js" '
                 'crossorigin="anonymous" integrity="sha384-fixture"></script>', 'Invalid CDN KaTeX integration'),
                ('<img srcset="https://cdn.jsdelivr.net/npm/katex@0.19.0/dist/katex.min.js 2x">',
                 'Invalid CDN KaTeX integration'),
                ('<span data-tex="x^2">x^2</span>', 'Missing CDN KaTeX'),
            ):
                with self.subTest(markup=markup):
                    page.write_text(markup)
                    with self.assertRaisesRegex(ValueError, message):
                        site.validate_site(root)


if __name__ == '__main__':
    unittest.main()
