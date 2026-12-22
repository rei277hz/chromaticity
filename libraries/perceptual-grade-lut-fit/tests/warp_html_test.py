"""Verify the offline Warp explorer in the same pinned Chromium used by the fit reports."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

from color_tools.perceptual_grade_lut_fit import warp_html


def fixture():
    weights = {"cpu": {"arithmetic": 1, "pow": 4}, "gpu": {"arithmetic": 1, "pow": 2}}
    views = {k: ["split"] for k in ("gpu_display", "cpu_open", "gpu_open")}
    views["cpu_display"] = ["split", "lean"]
    data = {"weights": weights, "pareto": views, "reference": "split", "refined": True,
            "targets": {}, "designs": {}, "costs": {}, "ranking": []}
    for code, loss in (("split", 1.), ("lean", 1.08), ("broken", .75)):
        failed = code == "broken"
        data["designs"][code] = {"order": "TDBLHUCSE", "label": "</script><b>Unsafe</b>", "parent": None,
                                 "controls": {"xyz": 62, "aces": 69}}
        checks = [{"grade": "open", "training": "photo", "stages": ["hue"]}] if failed else []
        scores = {w: {w: {"worst_grade": "open", "worst_change_pct": 100 * (loss - 1.)}}
                  for w in ("photo", "uniform")}
        data["ranking"].append({"code": code, "passed": not failed, "failures": checks,
                                "holdout": {**scores, "joint_change_pct": 100 * (loss - 1.),
                                            "worst_diagonal_grade_pct": 100 * (loss - 1.)}})
        base = {"arithmetic": 40, "pow": 40}
        lean = {"arithmetic": 90, "pow": 10}
        data["costs"][code] = {
            path: {"counts": lean if code == "lean" and path != "inverse" else base, "setup": {"counts": base}}
            for path in ("display", "open", "inverse")}
        for grade, mode in (("open", "xyz"), ("ev0-2383fix", "aces")):
            target = data["targets"].setdefault(grade, {"mode": mode, "orders": {}})
            pair = target["orders"][code] = {}
            for i, objective in enumerate(("photo", "uniform")):
                metrics = {w: {"loss": loss * (1 + i + j), "mean_delta_e": .8, "p95_delta_e": 1.2}
                           for j, w in enumerate(("photo", "uniform"))}
                pair[objective] = {"curves": {"Hue rate": [[0., 180., 360.], [1., loss + i, 1.]]},
                                   "fit": metrics, "holdout": metrics, "validation": metrics,
                                   "settings": {"excluded-field": 1.}}
    return data


_CHECK = r"""
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const {chromium} = await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser = await chromium.launch({executablePath: resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror', error=>errors.push(error));
  await page.goto(process.argv[1]);
  await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const set=(id,value)=>{get(id).value=value;get(id).dispatchEvent(new Event('change'))};
    const d=JSON.parse(get('study').textContent);
    const check=(ok,text)=>{if(!ok) throw Error(text)};
    const front=()=>[...get('ranking').querySelectorAll('tr[data-front=true] button')].map(n=>n.textContent);
    for(const [key,expected] of Object.entries(d.pareto)) {
      const [device,path]=key.split('_');
      set('device',device);
      set('path',path);
      check(front().join()===expected.join(),'Wrong frontier for '+key);
      check(document.querySelectorAll('#scatter [data-code]').length===get('model').length,'Missing models');
      check(get('totals').rows.length===4,'Missing cost views');
    }
    set('device','cpu');
    set('path','display');
    if('lean' in d.models) {
      get('scatter').querySelector('[data-code=lean]').dispatchEvent(new Event('click'));
      check(get('model').value==='lean' && get('savings').textContent==='+35.00%','Wrong model or cost');
      get('half').click();
      check(get('status').textContent==='Over limit','Grade guard ignored weight change');
      get('reset').click();
      check(front().includes('lean'),'Reset ignored');
      const pow=get('weights').querySelector('input[data-weight=pow]');
      pow.value=2;
      pow.dispatchEvent(new Event('input'));
      check(!front().includes('lean'),'Custom slider ignored');
      set('model','broken');
      check(get('reason').textContent.includes('hue'),'Missing failure details');
    }
    get('baseline').click();
    check(get('model').value===d.reference,'Wrong baseline');
    check(get('grades').rows.length===Object.keys(d.grades).length,'Missing grade');
    for(const grade of Object.keys(d.grades)) {
      set('grade',grade);
      for(const item of get('pair').options) {
        set('pair',item.value);
        const train=item.value.split('-')[0];
        const curves=d.models[d.reference].grades[grade][train].curves;
        check(get('curves').querySelectorAll('polyline').length===2*Object.keys(curves).length,'Missing curves');
        check(get('fitted').textContent.includes(train),'Stale objective');
      }
    }
    for(const item of get('part').options) set('part',item.value);
    get('cursor').value=0;
    get('cursor').dispatchEvent(new Event('input'));
    check(get('angle').value==='0°','Stale hue sample');
    check(!/NaN|Infinity|undefined/.test(document.querySelector('main').innerHTML),'Invalid plot');
  });
  await page.setViewportSize({width:375,height:812});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)) throw Error('Page overflows on mobile');
  if(errors.length) throw errors[0];
} finally {
  await browser.close();
}
"""


class WarpHtmlTest(unittest.TestCase):
    def test_safe_payload_and_axis(self):
        data = fixture()
        page = warp_html.html(data)
        self.assertNotIn("excluded-field", page)
        self.assertNotIn("<b>Unsafe", page)
        raw = page.split('id="study">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(raw)["models"]["lean"]["label"], data["designs"]["lean"]["label"])
        data["targets"]["open"]["orders"]["lean"]["photo"]["curves"]["Hue rate"][0][1] = 12.
        with self.assertRaisesRegex(ValueError, "hue axis"):
            warp_html.html(data)

    def test_browser(self):
        with TemporaryDirectory(dir="/tmp") as directory:
            folder = Path(directory)
            config = folder / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=directory, TMP=directory, TEMP=directory, HOME=directory)
            if "WARP_REPORT" in os.environ:
                page = Path(os.environ["WARP_REPORT"]).resolve()
            else:
                page = folder / "index.html"
                page.write_text(warp_html.html(fixture()), encoding="utf-8")
            subprocess.run([os.environ["NODE"], "--input-type=module", "-e", _CHECK, page.as_uri()],
                           env=env, timeout=90, check=True)
