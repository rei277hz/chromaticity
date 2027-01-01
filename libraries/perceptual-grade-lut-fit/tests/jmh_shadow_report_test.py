"""Offline behavior and data integrity of the JMh shadow control study viewer."""
import json
import os
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape
import zlib

from color_tools.perceptual_grade_lut_fit import jmh_shadow_report as viewer, ok_report


def _fixture(success=True):
    grades = {f"grade-{i}": "xyz" if i < 2 else "aces" for i in range(9)}
    losses = {"current": .2, "m8": .201, "toe": .24}
    comparisons, screen, models = {}, [], []
    scenes = dict(method="Two synthetic scenes.", looks=[dict(id=k, name=k) for k in ("reset", "mixed")],
                  selected="m8" if success else None, models=[], frames=[])
    for i in range(2):
        scenes["frames"].append(dict(id=f"frame-{i}", title=f"Test frame {i}", source=f"test-{i}.exr",
                                     width=800, height=400, cohort="fixture", samples=16384,
                                     crop=[50, 50, 200, 100], rows=[]))
    span = dict(negative_ap1=.1, negative_linear_j=.05, negative_toning_j=.02)
    intervals = [dict(low=0., high=2., weight=.25, **span), dict(low=2., high=None, weight=.75, **span)]
    coverage = {g: dict(tone_low=.25, toning_low=.25, **span,
                        intervals=dict(tone=intervals, toning=intervals)) for g in grades}
    for i, (key, loss) in enumerate(losses.items()):
        passes = success and key == "m8"
        name = {"current": "Rounded JMh", "m8": "Merged tint −8 EV", "toe": "Black slope"}[key]
        change = 100. * (loss / losses["current"] - 1.)
        comparisons[key] = dict(mean=change, worst=change, worst_grade="grade-0", grade_hits=0, blocked=0,
                                output_hits=0, near=1, eligible=passes, usability=.4 + .05 * i,
                                reasons=[] if passes else ["No gain"])
        screen.append(dict(id=key, name=name, mean=change, worst=change, grade_hits=0, blocked=0,
                           output_hits=0, shortlisted=True))
        controls = dict(shadow_contrast=.4, toning_low_midtones_a=.8)
        if key != "m8":
            controls["toning_shadows_a"] = .3
        status = {k: dict(room=[.01, .99], status="near") for k in controls}
        scores = {s: dict.fromkeys(ok_report._METRICS, loss) for s in ok_report._SPLITS}
        fits = [dict(grade=g, mode=m, steps=500, controls=controls, travel_status=status, losses=scores, hits=[],
                     optimizer=dict(fit=dict(work=[dict(termination="iteration limit")] * 4),
                                    linear=dict(fallback=None))) for g, m in grades.items()]
        geometry = dict(source=[0., .5, 1.], target=[0., .2, 1.], peak_curvature=2., peak_input_j=.1,
                        low_peak_curvature=1., minimum_slope=.02, maximum_slope=5.)
        curves = {k: dict(title=k, x=[0., 1. + i, 100.], y=[0., 1. + i, 100.], x_label="X", y_label="Y")
                  for k in ("tone", "black", "tint", "curvature", "slope", "signed", "neutral", "chromatic")}
        local = {k: dict(rms=.2, unique=.3, reach=.5, cosine=None, neighbor=None) for k in controls}
        diagnostics = dict(geometry=geometry, curves=curves,
                           derivatives=dict.fromkeys(("tone", "toning", "black", "grade"), local))
        comp = {g: dict(fixed_rms=.01, compensated_rms=None, reachable=False, pair=[2., 4.]) for g in grades}
        probes = dict(looks=dict.fromkeys(("reset", "mixed", *grades), diagnostics), tone_unique=.2,
                      tint_unique=.4, tone_reach=.6, tint_reach=.9, coverage=coverage,
                      compensation={"s10": comp, "s9p5": comp} if key == "current" else {})
        models.append(dict(id=key, name=name, fits=fits, totals=ok_report._aggregate(fits), coverage=coverage,
                           description="A test layout.", landmarks={"Tone low": 1., "Tint low": "4 EV"},
                           probes=probes, control_count=len(controls)))
        scenes["models"].append(dict(id=key, name=name))
        for frame in scenes["frames"]:
            for look in scenes["looks"]:
                edits = [dict(control=k, delta=.5, rms=.3, p95=1., changed=.02, reach=None,
                              preview=f'scenes/{frame["id"]}-{key}-{look["id"]}-{k}.png') for k in controls]
                mass = dict(below_tint=None, below_tone=.2, below_low=.1, signed=.3, negative_j=.1,
                            negative_linear_j=.2, tone_j=1., tint_j=None, low_j=10., shadow_samples=100)
                frame["rows"].append(dict(model=key, look=look["id"], coverage=mass, edits=edits))

    stats = dict(samples=180, maximum=.02, supported_max=.01, photo_p99=.0001, photo_p999=.0002,
                 thresholds={"0.001": dict(count=5, photo_fraction=.01)})
    precision = {k: dict(stats, signed=stats, nonnegative=stats) for k in losses}
    tails = dict(inverse=precision, inverse64=precision)
    parts = {label: dict(weight=w, **{k: w * v for k, v in losses.items()}) for label, w in
             (("double", 1.), ("single", 1.), ("signed", .2), ("below_minus_1e_5", .1), ("nonnegative", .8))}
    replay = dict(grades={g: dict(mode=mode, holdout=parts, validation=parts, **tails) for g, mode in grades.items()},
                  totals={split: {"balanced": parts} for split in ("holdout", "validation")}, **tails)
    return dict(models=models, replay=replay, selected=scenes["selected"], comparisons=comparisons, screen=screen,
                ranking=["m8", "toe"], scenes=scenes)


def _write_sheets(folder, data):
    def chunk(kind, value):
        return pack(">I", len(value)) + kind + value + pack(">I", zlib.crc32(kind + value))

    # A contact sheet with three columns and two rows of square cells.
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", pack(">IIBBBBB", 3, 2, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(range(10)) * 2)) + chunk(b"IEND", b""))
    (folder / "scenes").mkdir(parents=True)
    for frame in data["scenes"]["frames"]:
        for row in frame["rows"]:
            for edit in row["edits"]:
                (folder / edit["preview"]).write_bytes(png)


_BROWSER = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
 for(const url of process.argv.slice(1)){
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(/^https?:/.test(r.url())) errors.push(r.url())});
  await page.goto(url);
  assert.deepEqual(errors,[]);
  const count=selector=>page.locator(selector).count();
  const rows=id=>count('#'+id+' tbody tr');
  const {selected,ranking,display,frames,looks,expected}=await page.evaluate(()=>{
    const d=JSON.parse(document.getElementById('data').textContent);
    const g=Object.keys(d.models.current.fits)[0];
    const score=k=>d.models[k].fits[g].losses.holdout.mix;
    return {selected:d.selected,ranking:d.ranking,frames:d.scenes.frames.length,looks:d.scenes.looks.length,
            display:Object.keys(d.models.current.fits).find(k=>d.models.current.fits[k].mode==='aces'),
            expected:100*(score(d.selected??d.ranking[0]??'current')/score('current')-1)};
  });
  const modelCount=ranking.length+1,n=Math.min(2,modelCount);
  assert.equal(await rows('decision'),modelCount);
  assert.equal(await rows('usability'),modelCount);
  assert.equal(await rows('totals'),modelCount);
  assert.equal(await rows('grades'),9);
  assert.ok(await rows('screen')>=modelCount);
  assert.equal(await rows('comp-table'),9);
  assert.equal(await page.inputValue('#focus'),selected??ranking[0]??'current');
  const cells=await page.locator('#grades tbody tr').first().locator('td').allTextContents();
  assert.ok(Math.abs(parseFloat(cells.at(-1))-expected)<.00051);
  if(!selected)assert.match(await page.locator('#verdict').innerText(),/No alternative passed/);
  const waitImages=async()=>{
    await page.waitForFunction(()=>!Array.from(document.querySelectorAll('.preview')).some(b=>!b.querySelector('img')));
    assert.equal(await count('#frames figure'),n);
    assert.ok(await count('#frames img')>0);
    assert.equal(await count('#frames img')+await count('#frames .missing'),n);
    assert.doesNotMatch(await page.locator('#frames').innerText(),/Cannot open/);
    assert.ok(await page.evaluate(()=>[...document.querySelectorAll('#frames img')].every(img=>{
      const entry=img.closest('figure').querySelector('figcaption').innerText;
      const d=JSON.parse(document.getElementById('data').textContent);
      const val=id=>document.getElementById(id).value;
      const f=d.scenes.frames.find(f=>f.id===val('scene'));
      const r=f.rows.find(r=>d.models[r.model].name===entry&&r.look===val('scene-look'));
      const e=r.edits.find(e=>e.control+'|'+e.delta===val('edit'));
      return e.preview===img.getAttribute('src');
    })));
  };
  await waitImages();
  for(const id of ranking){
    await page.selectOption('#focus',id);
    assert.equal(await count('#graph polyline'),n);
    assert.equal(await rows('errors'),n*2);
    assert.equal(await rows('fractions'),n);
    assert.ok(await rows('derivatives')>0);
    await waitImages();
  }
  if(ranking.length)await page.locator('#decision button').first().click();
  await page.selectOption('#metric','oklch-plus');
  await page.selectOption('#split','uniform_validation');
  await page.selectOption('#look',display);
  for(const k of ['black','slope','tint','signed','curvature','tone'])await page.selectOption('#curve',k);
  await page.selectOption('#zoom','low');
  await page.locator('#crosshair').press('End');
  assert.equal(await page.inputValue('#crosshair'),'1000');
  if(!process.env.STUDY_HTML){
    assert.match(await page.locator('#line-readout').innerText(),/Rounded JMh · 25/);
    assert.match(await page.locator('#line-readout').innerText(),/Merged tint −8 EV · 25/);
    await page.selectOption('#edit','toning_shadows_a|0.5');
    await waitImages();
    assert.equal(await count('#frames .missing'),1);
    await page.selectOption('#edit','shadow_contrast|0.5');
  }
  for(const stage of ['tone','toning','black','grade'])await page.selectOption('#stage',stage);
  await page.click('#curves summary');
  await page.selectOption('#compensation','s9p5');
  assert.equal(await count('#dots button'),frames);
  assert.equal(await rows('all-frames'),frames);
  assert.equal(await count('#scene-look option'),looks);
  await page.click('#next');await page.selectOption('#scene-look','mixed');
  await page.selectOption('#view','2');await page.selectOption('#area','crop');
  await waitImages();
  assert.ok(await page.locator('#frames img').first().evaluate(img=>{
    const box=img.parentNode.getBoundingClientRect(),rect=img.getBoundingClientRect();
    return Math.abs(rect.width-3*box.width)<1&&Math.abs(rect.height-2*box.height)<1&&
           Math.abs(rect.right-box.right)<1&&Math.abs(rect.bottom-box.bottom)<1;
  }));
  await page.selectOption('#area','all');await page.selectOption('#view','all');
  await page.click('#prev');await waitImages();
  await page.selectOption('#mass-grade',display);
  await page.selectOption('#mass-split','holdout');
  await page.selectOption('#mass-stage','toning');
  assert.ok(await rows('intervals')>n);
  await page.selectOption('#grade',display);
  await page.fill('#filter','toning low midtones');
  assert.ok(await rows('sliders')>0);
  await page.check('#limits');
  await page.selectOption('#precision-grade',display);
  await page.selectOption('#sign','signed');
  assert.ok(await rows('thresholds')>=2);
  assert.doesNotMatch(await page.locator('body').innerText(),/undefined|NaN|Infinity|@\w+@/);
  await page.setViewportSize({width:375,height:812});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  await page.close();
 }
} finally {await browser.close();}
"""


class ShadowReportTests(unittest.TestCase):
    def test_frozen_edits_are_separate_from_the_decision(self):
        report = _fixture()
        report["ablation"] = {split: dict(stats={
            "current": {}, "reset-shadows": dict(mean=100., largest_abs=300.),
            "s9p5-compensated": dict(mean=-.25, largest_abs=2.),
        }) for split in ("train", "holdout", "validation")}
        with TemporaryDirectory() as folder:
            viewer.write(folder, report)
            summary = Path(folder, "summary.md").read_text()
            self.assertIn("Shadows −9.5 EV compensated | -0.25% | 2%", summary)
            self.assertIn("Zero Shadows tint | +100%", summary)
            self.assertIn("Merged tint −8 EV passed and ranked first", summary)

    def test_selected_and_no_winner(self):
        with TemporaryDirectory() as folder:
            for success in (True, False):
                viewer.write(folder, _fixture(success))
                summary = Path(folder, "summary.md").read_text()
                self.assertIn("Rounded JMh", summary)
                self.assertIn("+0.50%", summary)
                self.assertIn("36 × iteration limit", summary)
                self.assertIn("shadow contrast +0.5 | Rounded JMh | 4 / 4", summary)
                self.assertEqual("passed and ranked first" in summary, success)
                self.assertEqual("No alternative passed" in summary, not success)

    def test_mismatched_replays_and_scenes(self):
        report = _fixture()
        report["replay"]["grades"]["grade-0"]["validation"]["double"]["current"] *= 2.
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            viewer._models(report)
        report = _fixture()
        report["scenes"]["frames"][0]["rows"].pop()
        with self.assertRaisesRegex(ValueError, "Missing scene"):
            viewer._models(report)
        report = _fixture()
        report["scenes"]["frames"][0]["rows"][0]["edits"][0]["preview"] = "scenes/../outside.jpg"
        with self.assertRaisesRegex(ValueError, "relative preview"):
            viewer._models(report)

    def test_escaped_payload(self):
        with TemporaryDirectory() as folder:
            report = _fixture()
            report["models"][1]["description"] = "</script><i>unexpected</i>"
            viewer.write(folder, report)
            page = Path(folder, "index.html").read_text()
            self.assertNotIn(report["models"][1]["description"], page)
            embedded = page.split('type="application/json">')[1].split("</script>")[0]
            self.assertEqual(json.loads(embedded)["selected"], "m8")

    def test_browser(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            if "STUDY_HTML" in env:
                urls = [Path(env["STUDY_HTML"]).resolve().as_uri()]
            else:
                urls = []
                for success in (True, False):
                    path = folder / str(success)
                    data = _fixture(success)
                    _write_sheets(path, data)
                    viewer.write(path, data)
                    urls.append((path / "index.html").as_uri())
            subprocess.run([env["NODE"], "--input-type=module", "-e", _BROWSER, *urls],
                           env=env, timeout=120, check=True)


if __name__ == "__main__":
    unittest.main()
