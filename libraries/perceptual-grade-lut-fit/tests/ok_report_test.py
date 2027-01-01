"""Regression checks for independent probes and the offline working-space comparisons."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from xml.sax.saxutils import escape

import numpy as np

from color_tools.perceptual_grade_lut_fit import ok_behavior, ok_model, ok_report, ok_study, pg01_spec


_BROWSER = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(/^https?:/.test(r.url())) errors.push(r.url())});
  await page.goto(process.argv[1]);
  assert.deepEqual(errors,[]);
  const actual=process.argv[2]==='study', refits=actual||process.argv[2]==='refits', modelCount=refits?3:6;
  const count=selector=>page.locator(selector).count();
  assert.equal(await count('#totals tbody tr'),modelCount);
  assert.equal(await count('#grades tbody tr'),9);
  assert.equal(await count('#landmarks tbody tr'),14);
  assert.equal(await count('#sliders tbody tr'),64);
  assert.equal(await count('#graph polyline'),modelCount);
  const checks=await page.locator('#checks tbody tr').last().innerText();
  if(actual){
    assert.match(checks,/PG 0\.1 JMh.*\/ 2,949,120/);
    assert.equal(await count('#gamut tbody tr'),3);
    assert.equal(await count('#cost tbody tr'),9);
  }else assert.match(checks,/1 \/ 1,800/);
  await page.locator('#legend input').first().uncheck();
  assert.equal(await count('#graph polyline'),modelCount-1);
  await page.click('#all');
  await page.selectOption('#curve',{index:1});
  assert.equal(await count('#graph polyline'),modelCount);
  await page.locator('#cursor').press('End');
  const value=await page.locator('#values tbody td').last().textContent();
  if(actual) assert.ok(Number.isFinite(Number(value)));
  else assert.equal(value,'0.25');
  await page.selectOption('#group','xyz');
  assert.equal(await count('#grades tbody tr'),2);
  if(refits){
    assert.equal(await page.inputValue('#steps'),'250');
    assert.equal(await count('#steps option'),1);
    assert.equal(await count('#tails'),0);
    await page.selectOption('#group','equal');
    assert.equal(await count('#grades tbody tr'),9);
    assert.equal(await count('#contributions tbody tr'),10);
    assert.equal(await count('#roundtrip tbody tr'),6);
    assert.equal(await count('#thresholds tbody tr'),7);
    const grade=await page.locator('#grade option').nth(3).textContent();
    await page.selectOption('#population',grade);
    await page.selectOption('#sample',grade);
    await page.selectOption('#sign','signed');
    assert.match(await page.locator('#roundtrip tbody tr').last().innerText(),
      actual?/float32.*PG 0\.1 JMh/:/float32.*jmh-refit.*20\b/);
    assert.match(await page.locator('#thresholds tbody tr').first().innerText(),/2e-08/);
  }else{
    assert.equal(await count('#tails tbody tr'),9);
    await page.selectOption('#steps','25');
    assert.match(await page.locator('#checks tbody tr').last().innerText(),/0 \/ 1,800/);
  }
  await page.selectOption('#split','uniform_validation');
  await page.selectOption('#metric','oklch-plus');
  await page.selectOption('#units','ev');
  await page.fill('#filter','shadow contrast');
  assert.equal(await count('#sliders tbody tr'),1);
  for (const mode of ['cosine','probe','controls','travel']) await page.selectOption('#field',mode);
  await page.selectOption('#grade',{index:5});
  const travel=await page.locator('#sliders tbody td').last().textContent();
  if(actual) assert.match(travel,/\d+\.\d+% \/ \d+\.\d+%/);
  else assert.equal(travel,'25.00% / 75.00%');
  assert.doesNotMatch(await page.locator('body').innerText(),/undefined|NaN|Infinity/);
  await page.setViewportSize({width:375,height:812});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
} finally {await browser.close();}
"""


def report():
    models = []
    costs = dict(median_ms=.1, flops=200., transcendentals=4.)
    behavior = dict(failures=[], gamuts={}, cost=dict(open=costs, inverse=costs, output=costs),
                    reset_error=0., inverse_error=0., reverse_error=0., table_bytes=1024)
    for index, key in enumerate(ok_report._IDS):
        fits = []
        for steps in ok_report._BUDGETS:
            for i in range(9):
                value = (.4 if i < 2 else .2) * (1. - .1 * index)
                fits.append(dict(steps=steps, mode="xyz" if i < 2 else "aces", grade=f"grade-{i}",
                                 losses={s: dict.fromkeys(ok_report._METRICS, value) for s in ok_report._SPLITS},
                                 hits=[], inverse_error=0., inverse=[
                                     dict(error=0., samples=100, failures=0, supported_failures=0,
                                          nonnegative_failures=0, photo_fraction=0.) for _ in range(2)]))
        landmarks = {str(i): dict(native=i, nits=i, ev=i) for i in range(14)}
        models.append(dict(id=key, space=key.rsplit("-", 1)[0], name=key, fits=fits, behavior=behavior,
                           landmarks=landmarks))
    return dict(models=models)


def miss(fit, chart):
    fit["inverse_error"] = 2.1e-8
    fit["inverse"][chart].update(error=fit["inverse_error"], failures=1)


def refits():
    models = report()["models"][3:]
    models[-1].update(id="jmh-refit", space="jmh", name="jmh-refit")
    for m in models:
        m["fits"] = [dict(f, steps=250) for f in m["fits"] if f["steps"] == 100]
        for fit in m["fits"]:
            fit["optimizer"] = dict(fit=dict(work=[dict(termination="iteration limit")] * 2),
                                    linear=dict(fallback=None))
    spaces = [m["space"] for m in models]

    def precision(count, double):
        thresholds = ["0.0001", "0.001", "0.01"]
        if double:
            thresholds.insert(0, "2e-08")
        return dict(samples=count, photo_p99=1.e-8, photo_p999=1.e-7, supported_max=1.e-6,
                    maximum=1.e-6, thresholds={t: dict(count=0, photo_fraction=0.) for t in thresholds})

    def probes(n):
        return {key: {s: dict(precision(n, double), signed=precision(n // 10, double),
                             nonnegative=precision(n * 9 // 10, double)) for s in spaces}
                for key, double in (("inverse", False), ("inverse64", True))}

    parts = {k: {s: weight * .2 for s in spaces} | dict(weight=weight)
             for k, weight in (("single", 1.), ("double", 1.), ("nonnegative", .7),
                               ("signed", .3), ("below_minus_1e_5", .15))}
    groups = {"balanced": parts, "Open XYZ": parts, "Display": parts, "Equal grades": parts}
    totals = dict(holdout=groups, validation=groups)
    grades = {f["grade"]: dict(holdout=parts, validation=parts, **probes(200)) for f in models[0]["fits"]}
    replay = dict(totals=totals, grades=grades, **probes(1800))
    audit = dict(gamuts=dict(ap1=dict(max_loss=.002, p99_loss=.0001, worst_hue=42.)))
    return dict(format="pg01-jmh-v1", models=models, replay=replay, audit=dict(oklch=audit, jmh=audit))


class ReportTests(unittest.TestCase):
    def test_small_positive_weight_is_distinct_from_zero(self):
        self.assertEqual(ok_report._percentage(None), "—")
        self.assertEqual(ok_report._percentage(0.), "0.0000000%")
        self.assertEqual(ok_report._percentage(8.e-11), "8e-09%")

    def test_three_refits_rank_independently_of_finite_inverse_errors(self):
        data = refits()
        for fit in data["models"][2]["fits"]:
            fit["losses"]["validation"]["mix"] = 1.
        miss(data["models"][2]["fits"][0], 0)
        data["models"].reverse()
        models = ok_report.summarize_refits(data)
        self.assertEqual(tuple(m["id"] for m in models), ok_report._REFITS)
        self.assertEqual(models[2]["inverse_counts"][250]["failures"], 1)
        self.assertAlmostEqual(models[2]["totals"][250]["both"]["holdout"]["mix"], .15)
        self.assertAlmostEqual(models[2]["totals"][250]["equal"]["holdout"]["mix"], 1.1 / 9.)
        result = ok_report.refit_result(models)
        self.assertLess(result.index("jmh-refit"), result.index("cam-refit"))
        self.assertGreater(result.rindex("jmh-refit"), result.rindex("cam-refit"))
        data["models"] = models
        with tempfile.TemporaryDirectory() as folder:
            ok_report.write(folder, data)
            text = Path(folder, "summary.md").read_text()
            for phrase in ("native colorfulness M", "float32", "2e-08", "Signed AP1", "Equal grades", "JMh | ap1",
                           "18 × iteration limit"):
                self.assertIn(phrase, text)
            self.assertNotIn("100-step", text)

    def test_three_refits_require_complete_matched_grades_and_budget(self):
        data = refits()
        data["models"][1]["fits"][0]["steps"] = 100
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            ok_report.summarize_refits(data)
        data = refits()
        data["models"][1]["space"] = "cam"
        with self.assertRaisesRegex(ValueError, "matched layout"):
            ok_report.summarize_refits(data)

    def test_equal_group_weights_and_order(self):
        data = report()
        data["models"].reverse()
        models = ok_report._summarize(data)
        self.assertEqual(models[0]["id"], "cam-fixed")
        self.assertAlmostEqual(models[0]["totals"][100]["both"]["holdout"]["mix"], .3)
        self.assertIn("oklch-plus-refit merits", ok_report._result(models))

    def test_gate_and_independent_veto(self):
        data = report()
        for f in data["models"][-1]["fits"]:
            f["losses"]["validation"]["mix"] = 1.
        self.assertIn("did not repeat", ok_report._result(ok_report._summarize(data)))
        miss(data["models"][-1]["fits"][0], 0)
        self.assertIn("oklch-refit merits", ok_report._result(ok_report._summarize(data)))
        miss(data["models"][3]["fits"][0], 0)
        self.assertIn("reference check failures", ok_report._result(ok_report._summarize(data)))

    def test_validation_miss_cannot_promote_the_runner_up(self):
        data = report()
        miss(data["models"][-1]["fits"][-1], 1)
        models = ok_report._summarize(data)
        self.assertIn("failed the independent validation inverse check", ok_report._result(models))
        self.assertEqual(models[-1]["inverse_counts"][100]["failures"], 1)
        self.assertEqual(models[-1]["inverse_counts"][25]["failures"], 0)
        self.assertEqual(models[-1]["inverse_counts"][100]["samples"], 1800)

    def test_black_landmark_and_linear_safety(self):
        for space in ("cam", "oklch", "oklch-plus", "jmh"):
            layout = list(ok_model.fixed_layout(space))
            layout[9] = 0.
            black = ok_study.landmarks(ok_model.design(space, layout))["Regional low"]
            self.assertEqual(black["nits"], 0.)
            self.assertIsNone(black["ev"])
        settings = [.5] * 9
        search = dict(space="oklch", best=dict(units=[settings]))
        ok_study.check_placement(search)
        settings[5] = 0.  # Spread −100% collapses one axis.
        with self.assertRaisesRegex(ValueError, "Unsafe Linear"):
            ok_study.check_placement(search)

    def test_mismatched_grades_rejected(self):
        data = report()
        data["models"][0]["fits"][0] = data["models"][0]["fits"][1]
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            ok_report._summarize(data)

    def test_offline_files_escape_embedded_data(self):
        data = report()
        data["models"][-1]["name"] = "</script><script>alert(1)</script>"
        data["models"][3]["boundaries"] = ["Tone Highlights maximum"]
        data["audit"] = dict(gamuts=dict(rec709=dict(max_loss=.05, p99_loss=.0001, worst_hue=264.)))
        with tempfile.TemporaryDirectory() as folder:
            ok_report.write(folder, data)
            page = Path(folder, "index.html").read_text()
            self.assertNotIn(data["models"][-1]["name"], page)
            self.assertNotIn("fetch(", page)
            embedded = page.split('type="application/json">')[1].split("</script>")[0]
            self.assertEqual(json.loads(embedded)[-1]["name"], data["models"][-1]["name"])
            summary = Path(folder, "summary.md").read_text()
            for detail in ("Uniform validation", "Tone Highlights maximum", "264.0000°", "5.00000%"):
                self.assertIn(detail, summary)

    def test_offline_interactions(self):
        if "STUDY_HTML" in os.environ:
            with tempfile.TemporaryDirectory(dir="/tmp") as home:
                self._open(home, Path(os.environ["STUDY_HTML"]).resolve(), "study")
            return
        for fixture in (report, refits):
            with self.subTest(fixture=fixture.__name__):
                self._browser(fixture)

    def _browser(self, fixture):
        data = fixture()
        miss(data["models"][-1]["fits"][-1], 1)
        curve = dict(x=[0., 1.], y=[.12, .25], x_label="Hue", y_label="Shift")
        for m in data["models"]:
            responses = {k: dict(rms=.2, neighbor=None, cosine=0.) for k in pg01_spec.DEFAULTS}
            m["behavior"].update(controls=pg01_spec.DEFAULTS, responses=responses, tone_monotone=True,
                                 response_samples=250, curves=dict(First=curve, Second=curve))
            for f in m["fits"]:
                f.update(controls=pg01_spec.DEFAULTS, travel={k: [.25, .75] for k in pg01_spec.DEFAULTS})
        with tempfile.TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            ok_report.write(folder, data)
            self._open(home, folder / "index.html", fixture.__name__)

    def _open(self, home, page, mode):
        fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
        config = Path(home) / "fonts.conf"
        config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{home}</cachedir></fontconfig>")
        env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                   FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
        subprocess.run([env["NODE"], "--input-type=module", "-e", _BROWSER,
                        page.as_uri(), mode], env=env, timeout=120, check=True)

    def test_probes(self):
        for space in ("cam", "oklch", "oklch-plus", "jmh"):
            with self.subTest(space=space):
                d = ok_model.design(space)
                result = ok_behavior.measure(d)
                ok_study.check_behavior(d, result)
                json.dumps(result, allow_nan=False)
                self.assertEqual(set(result["responses"]), set(pg01_spec.CONTROL_NAMES))
                self.assertEqual(set(result["gamuts"]), {"rec709", "rec2020", "ap1"})
                self.assertLessEqual(result["reset_error"], 2.e-8)
                self.assertEqual("forward then inverse" in result["failures"], result["inverse_error"] > 2.e-8)
                self.assertEqual("inverse then forward" in result["failures"], result["reverse_error"] > 2.e-8)
                self.assertTrue(all(not row["negative"] and not row["chroma_reversals"]
                                    for row in result["gamuts"].values()))
                self.assertGreaterEqual(result["worst"]["forward"]["ulp_spread"], 0.)
                self.assertTrue(result["tone_monotone"])
                self.assertGreater(result["cost"]["open"]["flops"], 0.)
                for control, row in result["responses"].items():
                    self.assertGreater(row["rms"], 0., control)
                    self.assertLessEqual(abs(row["cosine"]), 1. + 1.e-12)
                for curve in result["curves"].values():
                    self.assertTrue(np.all(np.diff(curve["x"]) > 0.))
                    self.assertEqual(len(curve["x"]), len(curve["y"]))


if __name__ == "__main__":
    unittest.main()
