"""Contracts for the exact sampled curve explorer and its offline controls."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

import numpy as np
from color_tools.perceptual_grade_lut_fit import jmh_duo_report as report


KEY = "learned-12"


def fixture(template, output, toe=False):
    designs = {}
    for key in (("current", "toe-arc-30", "fixed-30") if toe else ("current", KEY)):
        d = report.model.design(key)
        starts = {"reset": {}, "mixed": report.sh.mixed(d)}
        fits = [dict(grade=r["grade"], controls={k: v for k,v in r["controls"].items() if k in d.limits})
                for r in report.sh.frozen()["model"]["fits"]]
        starts.update({r["grade"]: r["controls"] for r in fits})
        looks = {}
        for look, controls in starts.items():
            move = report.joint.matched
            if key == "current":
                op, step = ("toe", -.12) if toe else ("brightness", .12)
                bright = move(report.trio.BASE, controls, op, step)
            else:
                bright = controls | {report.sh.LOW: controls.get(report.sh.LOW, 0.) - .25}
            edits = [dict(control="brightness", direction=1, size=1, controls=bright)]
            level = controls.get(report.trio.LEVEL, 0.)
            if level + 1. <= report.model.MAX_LEVEL:
                edits.append(dict(control="black", direction=1, size=1, controls=controls | {report.trio.LEVEL: level+1.}))
            looks[look] = dict(controls=controls, edits=edits, errors=[])
            if toe:
                depth = report.mc._depth(controls.get(report.sh.LOW, 0.))
                dest = (move(report.trio.BASE, controls, "toe", -.25) if key == "current" else
                        controls | {report.sh.LOW: report.mc._source(depth - .25)})
                looks[look]["toe_steps"] = [dict(toe=-.25, blocked=False, controls=dest, band=.03, wrong=False)]
        stats = dict(mean_overlap=.63,max_overlap=.9,min_unique=.045)
        probe = dict(looks=looks, summary=dict(blocked=2, spill=.0035), checks=dict(train=stats,validation=stats))
        designs[key] = dict(name=d.name, fits=fits, probe=probe, fit=dict(mean=3.,worst=12.),
                            failures=[] if key=="current" else ["minimum independence"])
    decision = dict(models=designs, passing=[])
    if toe:
        decision["brightness"] = designs.pop("fixed-30")
    report.build(decision, template, output, toe=toe)
    return output / "index.html", decision


def oracle(decision):
    """Independent neutral samples, with simultaneous edits to both parameters."""
    values = []
    records = dict(decision["models"])
    if "brightness" in decision:
        records["fixed-30"] = decision["brightness"]
    for key, row in records.items():
        d = report.model.design(key)
        toe = "brightness" in decision and key != "fixed-30"
        for name, look in row["probe"]["looks"].items():
            v = look["controls"]
            cases = [(0., v), *report.candidates(d, v, toe=toe)[::40]]
            levels = [v.get(report.trio.LEVEL, 0.)] + [.47 * report.model.MAX_LEVEL] * (len(cases) - 1)
            for L, (delta, controls) in zip(levels, cases, strict=True):
                c = report.model.curve(d, controls | {report.trio.LEVEL: L})
                m = c[0][-3]
                points = np.array([0., .6 * c[0][1], .1 * m, .36 * m, .77 * m, m, 99., 100.])
                expected = report.model.black(d, report.study.tone(points, c), L)
                # Differentiate native Tone + Black independently of the browser's
                # formula. Use a one-sided quadratic estimate at the floor.
                # At the end of input travel the next tangent can be very
                # steep relative to the first secant. Keep the step local.
                step = 1.e-5 * c[0][1] / max(1., c[3][1] / c[3][0])
                y1, y2 = report.model.black(d, report.study.tone(np.array([step, 2. * step]), c), L)
                slope = (4. * (y1 - L) - (y2 - L)) / (2. * step)
                values.append([key, name, delta, L, points.tolist(), expected.tolist(), slope])
    return values


_BROWSER = r"""
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
 args:['--no-sandbox','--disable-dev-shm-usage','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true,viewport:{width:1280,height:950}});
  const errors=[];
  page.on('pageerror',err=>errors.push(String(err)));
  page.on('request',request=>{if(!request.url().startsWith('file:'))errors.push(request.url())});
  await page.goto(process.argv[1]);
  assert.deepEqual(errors,[]);
  await page.selectOption('#look','ev0-rgc-5219');
  const all=await page.evaluate(probes=>{
    for(const [key, name, delta, L, inputs, expected, slope] of probes){
      const row=D.curves[key].looks[name], k=row.values.findIndex(p=>p[0]===delta);
      if(k<0 || !inputs.every((x,i)=>Math.abs(output(row,k,L,x)-expected[i])<1.e-7))
        throw Error('Browser evaluator disagrees with native Tone + Black at '+key+' / '+name);
      if(Math.abs(initialSlope(row,k,L)-slope)>1.e-5)
        throw Error('Incorrect initial slope for '+[key,name,k,L,initialSlope(row,k,L),slope].join(' / '));
    }
    for(const d of Object.values(D.curves))for(const row of Object.values(d.looks)){
      if(row.values[row.original][0]!==0)throw Error('Missing original spline');
      const n=row.values.length;
      for(let i=0;i<n;i+=Math.max(1,Math.floor(n/9))){
        for(const L of [0,row.black,D.max_level]){
          if(Math.abs(output(row,i,L,0)-L)>1.e-9)throw Error('Black floor mismatch');
          if(Math.abs(output(row,i,L,100)-100)>1.e-8)throw Error('White mismatch');
        }
        const d=row.values[i];
        for(let k=0;k<d[1].length;k++){
          if(Math.abs(output(row,i,0,d[1][k])-d[2][k])>1.e-8)throw Error('Knot mismatch');
        }
      }
    }
    if(Math.abs(output(get(panes[0]),panes[0].index,panes[0].level,0)-panes[0].level)>1.e-9)
      throw Error('Plot disagrees with Black readout');
    return Object.keys(D.curves);
  },JSON.parse(readFileSync(process.argv[2],'utf-8')));
  assert.ok(all.includes('current'));
  assert.ok((await page.locator('#results tr').count())===all.length+1);
  assert.equal(await page.locator('.pane .status').first().innerText(),'Reference');
  const selected=await page.evaluate(()=>panes.map(p=>p.select.value));
  assert.ok(selected.every(k=>all.includes(k)));
  await page.click('[data-step="1"]');
  await page.evaluate(()=>{
    for(const p of panes){
      const row=get(p),edit=row.edits.brightness1;
      if(!edit){if(p.index!==row.original || !p.warn.textContent.includes('unavailable'))
        throw Error('Unavailable edit does not retain original curve')}
      else if(row.values[p.index][0]!==edit[0])throw Error('Not the measured edit');
    }
  });
  await page.click('#original');
  if(await page.evaluate(()=>D.toe)){
    assert.equal(await page.locator('h1').innerText(),'Black Level and Toe');
    assert.equal(await page.locator('.pane .handle').first().getAttribute('aria-label'),'Toe lift');
    await page.selectOption('#look','reset');
    await page.selectOption('#operation','slope');
    await page.click('[data-step="1"]');
    await page.evaluate(()=>{
      for(const p of panes){
        const r=get(p), slope=initialSlope(r,p.index,p.level);
        if(Math.abs(Math.log2(slope/initialSlope(r,r.original,r.black))-.25)>1.e-9)
          throw Error('Slope change is inconsistent with +¼ stop');
        if(!p.info.textContent.includes('Broad shadows'))throw Error('Expected measured shadow change');
      }
    });
    await page.selectOption('.pane:nth-child(2) .design','fixed-30');
    await page.click('[data-step="1"]');
    assert.equal(await page.locator('.pane .status').last().innerText(),'Prior design');
    assert.ok((await page.locator('.pane .slope').last().innerText()).includes('+0.25 stops'));
    assert.ok((await page.locator('.pane .slope-info').last().innerText()).includes('Broad shadows'));
    await page.selectOption('#operation','brightness');
    await page.selectOption('#look','ev0-rgc-5219');
  }
  const pose=()=>page.evaluate(()=>panes.map(p=>[p.index,p.level]));
  const before=await pose();
  for(const [name,amount] of [['handle',-12],['black',-12]]){
    const r=await page.locator('.pane svg .'+name).first().boundingBox();
    const x=r.x+r.width/2, y=r.y+r.height/2;
    await page.mouse.move(x,y);
    await page.mouse.down();
    await page.mouse.move(x,y+amount,{steps:6});
    await page.mouse.up();
  }
  const after=await pose();
  assert.ok(after[0][0]>before[0][0]);
  assert.ok(after[0][1]>before[0][1]);
  assert.deepEqual(after[1],before[1]);
  await page.click('#original');
  assert.deepEqual(before,await pose());
  const arc=page.locator('.pane svg .handle').first();
  await arc.press('ArrowDown');
  assert.ok((await pose())[0][0]<before[0][0]);
  await page.selectOption('#look','reset');
  await page.selectOption('#operation','black');
  await page.click('[data-step="-2"]');
  assert.ok((await page.locator('.pane .warn').first().innerText()).includes('unavailable'));
  await page.selectOption('#range','white');
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=390));
  assert.deepEqual(errors,[]);
} finally {await browser.close()}
"""


class DuoReport(unittest.TestCase):
    def test_combined_curve_projection(self):
        for key in ("current", *report.model.IDS, *report.model.TOE_IDS):
            d = report.model.design(key)
            row = dict(controls={report.sh.LOW: 3.6, report.trio.LEVEL: 19.}, edits=[], errors=[], toe_steps=[])
            grid = report.trace(d, row, toe=key in report.model.TOE_IDS)
            self.assertEqual(grid["values"][grid["original"]][0], 0.)
            self.assertTrue(np.all(np.diff([s[0] for s in grid["values"]]) > 0.))
            self.assertGreater(grid["endpoint"], 0.)

    def test_rejects_malformed_edit(self):
        d = report.model.design(KEY)
        row = dict(controls={}, errors=[], edits=[dict(control="brightness", direction=1, size=1,
                   controls={report.sh.LOW: -1., report.trio.LEVEL: 2.})])
        with self.assertRaisesRegex(ValueError, "black floor"):
            report.trace(d, row)
        toe = report.model.design("toe-secant-45")
        row = dict(controls={}, edits=[], errors=[], toe_steps=[
            dict(toe=.25, blocked=False, controls={report.sh.LOW: 0.})
        ])
        with self.assertRaisesRegex(ValueError, "initial slope"):
            report.trace(toe, row, toe=True)

    def test_interaction(self):
        self._interaction(os.environ.get("CONTROL") == "black-toe")

    if "STUDY" not in os.environ:
        def test_toe_fixture(self):
            self._interaction(True)

    def _interaction(self, toe):
        with TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp)
            if "STUDY" in os.environ:
                entry = Path(os.environ["STUDY"])
                decision = json.loads(Path(os.environ["DECISION"]).read_bytes())
                self.assertEqual("brightness" in decision, toe)
            else:
                entry, decision = fixture(Path(os.environ["TEMPLATE"]).read_text(), root / "fixture", toe)
            probes = root / "native.json"
            probes.write_text(json.dumps(oracle(decision), allow_nan=False))
            cfg = root / "fonts.conf"
            cfg.write_text(f"<fontconfig><dir>{escape(str(Path(os.environ['BROWSER_FONTS']).resolve()))}"
                           f"</dir><cachedir>{tmp}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(cfg), HOME=tmp, TMPDIR=tmp, TMP=tmp, TEMP=tmp)
            subprocess.run([env["NODE"], "--input-type=module", "-e", _BROWSER, entry.resolve().as_uri(), probes],
                           env=env, check=True, timeout=90)
