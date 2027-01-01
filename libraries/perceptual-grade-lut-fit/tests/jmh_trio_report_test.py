"""Exercise the explorer with numerical probes and with the exported photographs offline."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import jmh_trio_report as report, jmh_control_study as study


def fixture(out, passed):
    """Exercise all preview families without depending on a particular fit outcome."""
    tri = report.trio
    rules = {
        "baseline": tri.BASELINE,
        "shear": dict(kind="shear", design="current", s=[-.3, .2]),
        "pivot": dict(kind="pivot", design="current", g=[.1, .2]),
        "extra": dict(kind="adaptive", design="knot-250-harmonic-compact", h=[.2, .1]),
    }
    models, images = {}, []
    for key, info in rules.items():
        looks = {}
        for look, level in (("reset", 0.), ("mixed", 4.)):
            original = dict(merged_black_level=level)
            edits = []
            for i, control in enumerate(report.CONTROLS):
                for step in (-2, -1, 1, 2):
                    target = list(tri.encode(info, original))
                    target[i] += step * (1. if i == 0 else .01)
                    try:
                        after = tri.decode(info, original, target)
                    except ValueError:
                        continue
                    edit = dict(control=control, direction=int(np.sign(step)), size=abs(step))
                    edits.append(dict(edit, controls=after))
                    images.append(dict(edit, key=key, look=look, source="sample.exr",
                                       original="original.jpg", edited="edited.jpg"))
            stats = dict(unique=[.1, .2, .3], overlap=[.3, .2, .1])
            looks[look] = dict(controls=original, edits=edits, errors=[], measurements=dict(train=dict(all=stats)))
        summary = dict(mean_overlap=.3, max_overlap=.4, min_unique=.1, mean_unique=.2, spill=0., black_leak=.1,
                       blocked=0, wrong=0, weak=0, progression=0, raw_leak=.11)
        models[key] = dict(label=key.title(), design=info["design"], info=info, summary=summary, looks=looks,
                           checks=dict(train=summary), failures=[] if key in passed else ["Excluded"])
    frozen = {look: dict(controls=1.e-12, pixels=2.e-12, inverse=1.e-10) for look in looks}
    source = json.dumps(dict(passing=passed, preview=list(models), models=models, screen={}, ideal={},
                             frozen=frozen, replay=None, geometry={})).encode()
    out.mkdir()
    for name, color in (("original", "black"), ("edited", "white")):
        Image.new("RGB", (100, 60), color).save(out / (name + ".jpg"))
    manifest = dict(decision_sha256=sha256(source).hexdigest(), examples=images)
    (out / "examples.json").write_text(json.dumps(manifest))
    template = Path(os.environ["TEMPLATE"]).read_text()
    census = dict(decision_sha256=manifest["decision_sha256"], models={
        key: dict(looks={look: row["measurements"] for look, row in model["looks"].items()},
                  checks=dict(train=dict(model["summary"], failures=[], max_pixel_fraction=.2)))
        for key, model in models.items()})
    report.build(source, census, out, template, out / "report")
    return out / "report"


def probes(data):
    inputs = np.linspace(0., 100., 101)
    entries = []
    for key in data["preview"]:
        model = data["models"][key]
        for look, row in model["looks"].items():
            states = {"initial": row["controls"]}
            for e in row["edits"]:
                states[e["control"] + str(e["direction"] * e["size"])] = e["controls"]
            for name, controls in states.items():
                tone = study.tone(inputs, report.trio.curve(model["info"], controls))
                expected = report.trio.black(model["info"], controls, tone)
                entries.append([key, look, name, expected.tolist()])
    return entries


_BROWSER = r"""
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
 args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu']});
try{
  for(const {url,samples} of JSON.parse(readFileSync(process.argv[1],'utf8'))){
    const page=await browser.newPage({offline:true, viewport:{width:1440,height:960}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
    await page.goto(url);
    assert.deepEqual(errors,[]);
    const review=await page.evaluate(rows=>{
      if(Math.abs(parseFloat(exposure(100)))>.01)throw Error('Expected reference white to be zero EV');
      for(const [key,look,name,values] of rows){
        const grid=D.plots[key][look];
        const index=name==='initial'?grid.initial:grid.edits[name];
        const s=state(grid,index);
        if(!s)throw Error('Missing measured state '+key+' '+look+' '+name);
        if(!values.every((v,j)=>Math.abs(postBlack(s,j)-v)<1.e-7))throw Error('Curve mismatch '+key+' '+look+' '+name);
        for(let i=0;i<3;i++){
          const [a,b]=limits(grid,index,i);
          if(a>index[i]||b<index[i])throw Error('Starting point outside drag domain');
          for(let k=a;k<=b;k++){
            const next=index.slice();next[i]=k;
            if(!state(grid,next)||(k!==a&&!(state(grid,next)[0]&(1<<i))))throw Error('Invalid slider range');
          }
        }
      }
      return {candidates:D.order.length,passing:D.passing.length,examples:D.examples.length};
    },samples);
    assert.equal(await page.locator('#screen tr').count(),review.candidates+1);
    assert.match(await page.locator('#metrics article').first().innerText(),/Mean independent energy/);
    assert.ok(await page.locator('#frozen_look_replay tr').count()>=3);
    if(!review.passing)assert.match(await page.locator('#verdict').innerText(),/No design/);
    if(review.examples){
      await page.click('#jump');
      await page.locator('figure img').first().waitFor();
      await page.waitForFunction(()=>Array.from(document.images).some(i=>i.naturalWidth>0));
      const src=await page.locator('figure img').first().getAttribute('src');
      await page.click('#original');
      assert.notEqual(await page.locator('figure img').first().getAttribute('src'),src);
    }
    await page.click('#reset');
    assert.equal(await page.locator('figure img').count(),0);
    await page.selectOption('#look','reset');
    await page.selectOption('#control','black');
    await page.click('[data-step="-1"]');
    assert.match(await page.locator('article .warn').last().innerText(),/unavailable/);
    await page.click('#reset');
    await page.selectOption('article .pick >> nth=0','baseline');
    for(const name of ['black','brightness','contrast']){
      const slider=page.locator('#'+name+'0');
      const before=await slider.inputValue();
      await slider.press('ArrowRight');
      assert.notEqual(await slider.inputValue(),before);
      await page.click('#reset');
    }
    await page.selectOption('#control','brightness');
    await page.click('[data-step="2"]');
    await page.click('#zero');
    assert.equal(await page.evaluate(()=>plots.every(p=>p.point.every((j,i)=>Math.abs(p.grid.axes[i][j])<1.e-8))),true);
    await page.selectOption('#range','all');
    await page.selectOption('#source','census');
    await page.selectOption('#split','validation');
    await page.selectOption('#colors','signed');
    await page.locator('canvas').first().hover();
    await page.locator('#screen button').first().click();
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=390));
    assert.deepEqual(errors,[]);
    await page.close();
  }
} finally { await browser.close() }
"""


class TrioReportTests(unittest.TestCase):
    def test_removing_a_redundant_slider(self):
        axes = np.eye(5)
        axes[2] = axes[1]
        self.assertEqual(report.locked_pair(axes @ axes.T, 2), dict(overlap=0., unique=[1., 1.]))
        self.assertEqual(report.locked_pair(axes @ axes.T, 0), dict(overlap=1., unique=[0., 0.]))
        axes[1] = axes[4]
        self.assertEqual(report.locked_pair(axes @ axes.T, 2), dict(overlap=0., unique=[1., 0.]))

    def test_mismatched_examples(self):
        with TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp)
            (root / "examples.json").write_text(json.dumps(dict(decision_sha256="another decision", examples=[])))
            with self.assertRaisesRegex(ValueError, "decision differ"):
                report.build(b"{}", {}, root, "", root / "unused")

    def test_neighboring_movement(self):
        row = dict(controls={}, edits=[dict(control="black", direction=1, size=1,
                                           controls=dict(merged_black_level=1., shadow_contrast=.1))])
        with self.assertRaisesRegex(ValueError, "neighboring slider"):
            report.grid(report.trio.BASELINE, row)

    def test_explorer(self):
        with TemporaryDirectory(dir="/tmp") as tmp:
            home = Path(tmp)
            if "STUDY" in os.environ:
                studies = [Path(os.environ["STUDY"]).resolve()]
            else:
                studies = [fixture(home / "none", []), fixture(home / "pass", ["pivot", "extra"])]
            inputs = []
            for root in studies:
                data = json.loads((root / "report.json").read_bytes())
                self.assertEqual(len(data["order"]), len(data["models"]))
                self.assertTrue(data["examples"])
                for entry in data["examples"]:
                    for role in ("original", "edited"):
                        with Image.open(root / entry[role]) as photo:
                            self.assertEqual(photo.format, "JPEG")
                self.assertIn(data["verdict"], (root / "summary.md").read_text())
                inputs.append(dict(url=(root / "index.html").as_uri(), samples=probes(data)))
            entry = home / "probes.json"
            entry.write_text(json.dumps(inputs, allow_nan=False))
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = home / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=tmp, TMP=tmp, TEMP=tmp, HOME=tmp)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _BROWSER, str(entry)],
                           env=env, timeout=90, check=True)
