"""Offline JMh rounding report, including unsuccessful rounds and real Buck artifacts."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

from color_tools.perceptual_grade_lut_fit import jmh_report, ok_report, pg01_spec as spec


def fixture(success=True):
    grades = {f"grade-{i}": "xyz" if i < 2 else "aces" for i in range(9)}
    keys = ("pg", "free", "fixed", "round-1", "round-2")
    losses = dict(zip(keys, (.25, .18, .2, .201, .21), strict=True))
    competition = {}
    layouts = []
    for i, key in enumerate(keys):
        passed = success and key == "round-1"
        competition[key] = dict(mean=.5 if passed else 5., worst=1. if passed else 15., worst_grade="grade-1",
                                grade_hits=1, blocked=0, output_hits=0, near=1, eligible=passed,
                                reasons=[] if passed else ["Worst > 10%"])
        fits = []
        for grade, mode in grades.items():
            controls = {k: spec.DEFAULTS[k] for k in (spec.GRADE_NAMES if mode == "xyz" else spec.CONTROL_NAMES)}
            status = {k: dict(room=[.25, .75], status="endpoint" if k == "shadow_contrast" else "interior")
                      for k in controls}
            scores = {s: dict.fromkeys(ok_report._METRICS, losses[key]) for s in ok_report._SPLITS}
            fits.append(dict(grade=grade, mode=mode, steps=500, controls=controls, travel_status=status,
                             losses=scores, hits=["shadow_contrast"],
                             optimizer=dict(fit=dict(work=[dict(termination="iteration limit")] * 4),
                                            linear=dict(fallback=None)),
                             inverse=[dict(samples=10, error=1.e-10, failures=0, supported_failures=0)] * 2))
        landmarks = {f"anchor-{j}": dict(native=j + .1, nits=j + .2 if j != 8 else None,
                                           ev=j + .3 if j != 8 else None) for j in range(14)}
        probe = dict(x=[0., .5, 1.], y=[0., i + .1, .5], x_label="X", y_label="Y")
        cost = dict(median_ms=2., flops=123., transcendentals=45.)
        behavior = dict(controls=spec.DEFAULTS, failures=[], reset_error=0., inverse_error=1.e-12,
                        reverse_error=1.e-11, table_bytes=2048, curves=dict(First=probe, Second=probe),
                        responses={k: dict(rms=.02, cosine=.8, neighbor="exposure") for k in spec.CONTROL_NAMES},
                        cost=dict(open=cost, inverse=cost, output=cost),
                        gamuts=dict(ap1=dict(negative=0, chroma_reversals=0, minimum=.01)))
        layouts.append(dict(id=key, name=key, landmarks=landmarks, fits=fits, behavior=behavior,
                            totals=ok_report._aggregate(fits), fine=["anchor-1"], refined=[], special=[],
                            regional=dict(widths=[.25]*4, valid=True, peak_curvature=48.,
                                          max_overshoot=0., max_decrease=0., max_wrong_bend=0., c2_error=1.e-16)))

    def stats(n):
        thresholds = {k: dict(count=1, photo_fraction=1.e-12) for k in ("0.0001", "0.001", "0.01")}
        return dict(samples=n, maximum=.02, supported_max=.01, photo_p99=.0001, photo_p999=.0002,
                    thresholds=thresholds)

    def precision(size):
        return {k: dict(stats(size), signed=stats(size // 10), nonnegative=stats(size * 9 // 10)) for k in keys}

    probes = dict(inverse=precision(180), inverse64=precision(180))
    parts = {label: dict(weight=w, **{k: w * v for k, v in losses.items()}) for label, w in
             (("double", 1.), ("single", 1.), ("signed", .2), ("below_minus_1e_5", .1), ("nonnegative", .8))}
    replay = dict(grades={g: dict(mode=mode, holdout=parts, validation=parts, **probes) for g, mode in grades.items()},
                  totals={split: {"balanced": parts, "Open XYZ": parts, "Display": parts, "Equal grades": parts}
                          for split in ("holdout", "validation")}, **probes)
    seeds = [dict(seed=i, converged=False, stop="Maximum iterations", boundaries=[], ratio=.3, iterations=300)
             for i in range(4)]
    selected = "round-1" if success else None
    sensitivity = [dict(index=1, name="anchor-1", direction=-1, value=9., nits=100., change=.1,
                        grades={k: i / 10. for i, k in enumerate(grades)})] if success else []
    return dict(models=layouts, replay=replay, sensitivity=sensitivity, selected=selected,
                placements={k: dict(seeds=seeds, seed=0, best=seeds[0]) for k in ("free", "fixed")},
                comparisons=competition, ranking=["round-1", "round-2"])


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
  const {selected,ranking,modelCount,display,curve,curves,expected}=await page.evaluate(()=>{
    const d=JSON.parse(document.getElementById('data').textContent);
    const key=d.selected??d.ranking[0]??'fixed';
    const g=Object.keys(d.models.fixed.fits)[0], value=i=>d.models[i].fits[g].losses.holdout.mix;
    const curves=Object.keys(d.models.fixed.behavior.curves);
    return {selected:d.selected,ranking:d.ranking,modelCount:Object.keys(d.models).length,
            display:Object.keys(d.models.fixed.fits).find(k=>d.models.fixed.fits[k].mode==='aces'),
            curve:curves.at(-1),curves:curves.length,expected:d.references.map(i=>100*(value(key)/value(i)-1))};
  });
  assert.equal(await rows('decision'),ranking.length);
  assert.equal(await rows('totals'),modelCount);
  assert.equal(await rows('grades'),9);
  assert.equal(await rows('landmarks'),14);
  assert.equal(await rows('placement'),8);
  assert.equal(await rows('checks'),modelCount);
  assert.equal(await rows('sliders'),64);
  assert.equal(await page.inputValue('#focus'),selected??ranking[0]??'fixed');
  const cells=await page.locator('#grades tbody tr').first().locator('td').allTextContents();
  expected.forEach((v,i)=>assert.ok(Math.abs(parseFloat(cells[i+2])-v)<.00051));
  if(selected){
    assert.ok(await rows('sensitivity')>0);
    await page.selectOption('#sweep-grade',display);
  }else{
    assert.match(await page.locator('#verdict').innerText(),/No rounded layout qualified/);
    assert.ok(await page.locator('#sensitivity').isHidden());
  }
  for(const id of [...ranking,'pg','free','fixed']){
    await page.selectOption('#focus',id);
    const shown=ranking.includes(id)?4:3;
    assert.equal(await count('#probe polyline'),shown);
    assert.equal(await count('#sliders th'),shown+1);
    assert.equal(await rows('roundtrip'),2*shown);
    assert.equal(await count('#parts th'),shown+3);
  }
  await page.selectOption('#metric','oklch-plus');
  await page.selectOption('#split','uniform_validation');
  await page.selectOption('#group','xyz');
  assert.equal(await rows('grades'),2);
  await page.selectOption('#group','equal');
  assert.equal(await rows('grades'),9);
  await page.selectOption('#units','native');
  await page.selectOption('#curve',curve);
  assert.equal(await count('#curve option'),curves);
  await page.locator('#legend input').first().uncheck();
  assert.equal(await count('#probe polyline'),2);
  await page.locator('#cursor').press('End');
  await page.selectOption('#grade',display);
  await page.fill('#filter','shadow contrast');
  assert.equal(await rows('sliders'),1);
  for(const f of ['cosine','probe','rms','travel','status','controls'])await page.selectOption('#field',f);
  await page.check('#pressure');
  await page.selectOption('#population',display);
  await page.selectOption('#sample',display);
  await page.selectOption('#sign','signed');
  assert.equal(await rows('parts'),10);
  assert.ok(await rows('thresholds')>=6);
  assert.doesNotMatch(await page.locator('body').innerText(),/undefined|NaN|Infinity|@\w+@/);
  await page.setViewportSize({width:375,height:812});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  await page.close();
 }
} finally {await browser.close();}
"""


class RoundingReportTests(unittest.TestCase):
    def test_separate_reference_changes_and_no_winner(self):
        with TemporaryDirectory() as folder:
            for success in (True, False):
                data = fixture(success)
                jmh_report.write(folder, data)
                summary = Path(folder, "summary.md").read_text()
                self.assertIn("+0.50% / +0.50% | +11.67% / +11.67% | -19.60% / -19.60%", summary)
                self.assertIn("1e-10%", summary)
                self.assertIn("36 × iteration limit", summary)
                self.assertEqual("No rounded layout qualified" in summary, not success)
                self.assertEqual("No layout was selected" in summary, not success)

    def test_rejects_stale_replay(self):
        data = fixture()
        data["replay"]["grades"]["grade-0"]["validation"]["double"]["fixed"] *= 2.
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            jmh_report._matched(data)

    def test_escaped_payload(self):
        with TemporaryDirectory() as folder:
            data = fixture()
            data["models"][-2]["name"] = "</script><i>replacement</i>"
            jmh_report.write(folder, data)
            page = Path(folder, "index.html").read_text()
            self.assertNotIn(data["models"][-2]["name"], page)
            embedded = page.split('type="application/json">')[1].split("</script>")[0]
            self.assertEqual(json.loads(embedded)["selected"], "round-1")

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
                    jmh_report.write(path, fixture(success))
                    urls.append((path / "index.html").as_uri())
            subprocess.run([env["NODE"], "--input-type=module", "-e", _BROWSER, *urls],
                           env=env, timeout=120, check=True)


if __name__ == "__main__":
    unittest.main()
