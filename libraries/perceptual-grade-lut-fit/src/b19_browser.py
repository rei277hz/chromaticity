"""Exercise the delivered B19 review locally in offline Chromium on the worker."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape


_CHECK = r"""
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium} = await import(pathToFileURL(resolve(process.env.NPM, 'node_modules/playwright-core/index.mjs')).href);
const browser = await chromium.launch({
  executablePath: resolve(process.env.BROWSER, 'chrome'),
  args: ['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--disable-gpu-compositing']
});
try {
  const page = await browser.newPage({offline: true, viewport: {width: 1280, height: 800}});
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on('pageerror', error => errors.push(error));
  page.on('request', request => {
    if (/^https?:|\/reveal\//.test(request.url())) errors.push(Error('Unexpected request ' + request.url()));
  });
  const click = id => page.locator('#' + id).click();
  const loaded = async pair => {
    await page.waitForFunction(id => document.querySelector('#jump').value === id &&
      !document.querySelector('#rating').disabled && document.querySelector('#loading').hidden &&
      ['A', 'B'].every(side => {
        const img = document.querySelector('#' + side + ' img');
        return img && img.complete && img.naturalWidth && img.src.endsWith('/pairs/' + id + '-' + side + '.jpg');
      }), pair);
  };
  const download = async id => {
    const result = page.waitForEvent('download');
    await click(id);
    return readFile(await (await result).path(), 'utf8');
  };
  async function upload(id, path) {
    const chooser = page.waitForEvent('filechooser');
    await click(id);
    await (await chooser).setFiles(path);
  }
  const root = resolve(process.env.B19_REVIEW);
  await page.goto(pathToFileURL(resolve(root, 'index.html')).href);
  await loaded('001');
  assert(await page.locator('#reveal').isHidden());
  assert.equal(await page.locator('#summary tr').count(), 0);
  assert(!/B16|B18|AgX|Khronos|ACES|OpenDRT|Power|Pivot|Tail|\.exr/.test(await page.locator('body').innerText()));
  await click('native');
  assert(await page.evaluate(() => [...document.images].every(img => img.width === img.naturalWidth)));
  await click('in');
  await click('in');
  await click('in');
  const pane = page.locator('#A .pane');
  const origin = await pane.boundingBox();
  const start = await page.locator('#A img').evaluate(img => img.style.left);
  await page.mouse.move(origin.x + origin.width / 2, origin.y + origin.height / 2);
  await page.mouse.down();
  await page.mouse.move(origin.x + origin.width / 2 + 22, origin.y + origin.height / 2 + 16);
  await page.mouse.up();
  const left = await page.locator('img').evaluateAll(images => images.map(img => img.style.left));
  assert.notEqual(left[0], start);
  assert.equal(left[0], left[1]);
  await page.keyboard.press('x');
  assert(await page.locator('#B').isHidden());
  await page.keyboard.press('x');
  assert(await page.locator('#A').isHidden());
  await page.keyboard.press('s');
  await page.keyboard.press('f');
  assert(await page.locator('#A').isVisible() && await page.locator('#B').isVisible());
  const note = 'A, "fine"\n第二行';
  await page.fill('#notes', note);
  await page.locator('[data-choice=A]').click();
  await click('next');
  await loaded('002');
  await page.keyboard.press('2');
  await click('undo');
  await loaded('002');
  assert.equal(await page.locator('#bar').evaluate(b => b.value), 1);
  await page.reload();
  await loaded('002');
  await click('prev');
  await loaded('001');
  assert.equal(await page.inputValue('#notes'), note);
  assert.equal(await page.locator('[data-choice=A]').getAttribute('aria-pressed'), 'true');
  const csv = await download('csv');
  assert(csv.includes('001,A,"A, ""fine""\n第二行"'));
  const json = JSON.parse(await download('json'));
  assert.equal(json.scores.length, 48);
  assert.deepEqual(json.scores[0], {pair:'001', choice:'A', notes: note});
  assert(!JSON.stringify(json).includes('.exr'));

  // A malformed replacement must leave the existing scores intact.
  const bad = page.waitForEvent('dialog').then(async error => {
    await error.dismiss();
    assert.equal(error.type(), 'alert');
  });
  await upload('import', {name: 'bad.csv', mimeType: 'text/csv', buffer: Buffer.from('pair,choice,notes\n001,C,\n')});
  await bad;
  assert.equal(await page.inputValue('#notes'), note);
  page.once('dialog', dialog => dialog.accept());
  await upload('import', resolve(root, 'scores.csv'));
  await page.waitForFunction(() => document.querySelector('#bar').value === 0);
  await upload('import', {name: 'scores.csv', mimeType: 'text/csv', buffer: Buffer.from(csv)});
  await loaded('002');
  assert.equal(await page.locator('#bar').evaluate(b => b.value), 1);

  for (let index = 2; index <= 48; ++index) {
    await loaded(String(index).padStart(3, '0'));
    assert(await page.locator('#reveal').isHidden());
    await page.keyboard.press(String((index - 1) % 4 + 1));
    if (index !== 48) await page.keyboard.press('ArrowRight');
  }
  assert(await page.locator('#reveal').isVisible());
  const key = resolve(root, 'reveal/key.json');
  await upload('reveal', key);
  await page.waitForSelector('#results[open]');
  assert.equal(await page.locator('#summary tr').count(), 48);
  assert((await page.locator('#summary').innerText()).includes('第二行'));
  assert(!(await page.locator('#summary').innerText()).includes('undefined'));
  await page.keyboard.press('Escape');
  await page.setViewportSize({width: 390, height: 820});
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  if (errors.length) throw errors[0];
} finally {
  await browser.close();
}
"""


class B19BrowserTest(unittest.TestCase):
    def test_offline_review(self):
        with TemporaryDirectory(dir="/tmp") as home:
            config = Path(home) / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK],
                           env=env, timeout=120, check=True)
