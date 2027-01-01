"""Exercise every scoring state even if the current numerical study selects no pair."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

from PIL import Image

from color_tools.perceptual_grade_lut_fit import jmh_trio_blind as blind


_CHECK = r"""
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const root=resolve(process.env.JMH_REVIEW);
const viewer=pathToFileURL(resolve(root,'index.html')).href;
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--disable-gpu-compositing']});
try {
  const page=await browser.newPage({offline:true,viewport:{width:1280,height:800}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(r.url()!==viewer&&!/\/pairs\/\d{3}-[AB][012]\.jpg$/.test(r.url()))errors.push(r.url())});
  const el=id=>page.locator('#'+id);
  const press=k=>page.keyboard.press(k);
  const ready=async pair=>page.waitForFunction(p=>document.querySelector('#loading').hidden &&
    document.querySelector('#jump').value===p,pair);
  const shown=async (...views)=>assert.deepEqual(await page.locator('figure:visible img').evaluateAll(
    a=>a.map(i=>i.src.slice(-6,-4))),views);
  const count=async n=>assert.equal(await el('bar').evaluate(b=>b.value),n);
  const download=async id=>{
    const event=page.waitForEvent('download');
    await el(id).click();
    const file=await event;
    assert.equal(file.suggestedFilename(),'JMh-Shadows-003-scores.'+id);
    return readFile(await file.path(),'utf8');
  };
  await page.goto(viewer);
  await ready('001');
  await shown('B0','B1');
  for (const k of ['1','2','3','5','a','s','b','t']) await press(k);
  await shown('B0','B1');
  assert(await el('rating').isHidden());
  await press('0');
  await press('y');
  await shown('B0');
  await press('4');
  await shown('B1');
  await press('3');
  await shown('B0','B1');
  await press('y');
  await shown('B0','B2');
  await press('n');
  await shown('A0','A1');
  await el('undo').click();
  await ready('001');
  await shown('B0','B2');
  await press('n');
  await page.reload();
  await ready('001');
  await shown('A0','A1');
  await press('y');
  await shown('A0','A2');
  await press('n');
  await shown('A2','B2');
  assert(await el('rating').isVisible());
  assert(await el('effects').isHidden());
  await count(0);
  await press('0');
  await shown('A0','B0');
  await press('4');
  await shown('A1','B1');
  await press('1');
  await press('z');
  await el('in').click();
  const position=id=>el(id).locator('img').evaluate(img=>[img.style.left,img.style.top,img.width,img.height]);
  const rect=await el('A').locator('.pane').boundingBox();
  const x=rect.x+rect.width/2,y=rect.y+rect.height/2;
  await page.mouse.move(x,y);
  await page.mouse.down();
  await page.mouse.move(x+50,y+25);
  await page.mouse.up();
  const a=await position('A');
  await press('2');
  await shown('B1');
  assert.deepEqual(await position('B'),a);
  await press('f');
  await press('3');
  await shown('A1','B1');
  const notes='A, "fine"\n第二行';
  await el('notes').fill(notes);
  await press('ArrowRight');
  await press('Escape');
  await press('b');
  await ready('002');
  await shown('A0','A1');
  await count(1);
  const scores=JSON.parse(await download('json'));
  assert.deepEqual(scores.scores[0],{pair:'001',A1:'Yes',A2:'No',B1:'Yes',B2:'No',choice:'B',notes});
  const csv=await download('csv');
  const upload=async text=>el('csvFile').setInputFiles({name:'resume.csv',mimeType:'text/csv',buffer:Buffer.from(text)});
  const confirm=page.waitForEvent('dialog').then(async d=>{assert.equal(d.type(),'confirm');await d.accept()});
  await upload(await readFile(resolve(root,'scores.csv'),'utf8'));
  await confirm;
  await ready('001');
  await count(0);
  await upload(csv);
  await ready('002');
  assert.deepEqual(JSON.parse(await download('json')),scores);
  await page.evaluate(()=>{
    const decode=HTMLImageElement.prototype.decode;
    const gate=new Promise(resolve=>{window.release=resolve});
    HTMLImageElement.prototype.decode=async function(){
      await decode.call(this);
      if(this.src.endsWith('001-A1.jpg')){
        if(window.fail)throw Error('Test image failure');
        window.waiting=true;
        await gate;
        window.released=true;
      }
    };
  });
  await press('ArrowLeft');
  await page.waitForFunction(()=>window.waiting);
  assert.equal(await page.locator('.pane img').count(),0);
  await press('n');
  assert(await el('rating').evaluate(f=>f.disabled));
  await press('ArrowRight');
  await ready('002');
  await page.evaluate(()=>window.release());
  await page.waitForFunction(()=>window.released);
  await shown('A0','A1');
  await page.evaluate(()=>{window.fail=true});
  await press('ArrowLeft');
  await page.locator('#loading.error').waitFor();
  assert(await el('rating').evaluate(f=>f.disabled));
  assert.equal(await page.locator('.pane img').count(),0);
  await page.close();
  const phone=await browser.newPage({offline:true,isMobile:true,hasTouch:true,viewport:{width:390,height:820}});
  phone.on('pageerror',e=>errors.push(e.message));
  await phone.goto(viewer);
  await phone.waitForSelector('#effects:enabled');
  for(let i=0;i<4;++i)await phone.locator('[data-answer=Yes]').tap();
  for(const mode of ['A','B','both']){
    const button=phone.locator('[data-view='+mode+']');
    await button.tap();await button.tap();
    assert.equal(await button.getAttribute('aria-pressed'),'true');
    assert(await button.evaluate(b=>b.getBoundingClientRect().width>=95 && getComputedStyle(b).touchAction==='manipulation'));
    assert(await phone.evaluate(()=>visualViewport.scale===1 && document.documentElement.scrollWidth<=390));
  }
  assert.deepEqual(errors,[]);
} finally {await browser.close()}
"""


def fixture(root):
    source = root / "source"
    source.mkdir()
    paths, hashes = {}, {}
    for index, role in enumerate(blind.ROLES):
        path = source / (role + ".jpg")
        Image.new("RGB", (1024, 512), (index * 40,) * 3).save(path, icc_profile=b"synthetic")
        paths[role] = path.name
        hashes[role] = blind.base.digest(path)
    rows, pairs = [], []
    for pair, first in (("001", "B"), ("002", "A")):
        row = dict(id=pair, source="test.exr", control="contrast", direction=1, eligible=True,
                   images=paths, hashes=hashes)
        rows.append(row)
        pairs.append(dict(id=pair, pair=pair, first=first, control=row["control"], direction=1,
                          A="first", B="second", left=first,
                          hashes={blind.filename(first, k): v for k, v in hashes.items()}))
    (source / "replay.json").write_text(json.dumps(dict(cases=rows, source="test.exr", decision_sha256="test")))
    key = dict(label=blind.LABEL, decision_sha256="test", pairs=pairs,
               study_id=blind.base.fingerprint([blind.LABEL, "test", pairs]))
    blind.package(key, Path(os.environ["JMH_TEMPLATE"]), [source], root)


class BrowserTests(unittest.TestCase):
    def test_offline_review(self):
        with TemporaryDirectory(dir="/tmp") as home:
            fixture(Path(home))
            config = Path(home) / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home, JMH_REVIEW=home)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK], env=env, timeout=90, check=True)
