"""Offline behavior of the one-pass Toning explorer with fixtures and frozen reports."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

from color_tools.perceptual_grade_lut_fit import balance_html


def fixture():
    pixels = {"preview": 512 * 512, "hd": 1920 * 1080, "4k": 3840 * 2160}
    data = {"reference": "f9-044", "refined": True, "ranking": [], "designs": {}, "targets": {},
            "costs": {}, "next": [], "reasons": {}, "pixels": pixels,
            "tone": {"code": "lean", "implementation": "inverse-table", "cells": 512},
            "family_recommendations": {"exact": {"balanced": "f9-044"}, "integrated": {"balanced": "lean"}},
            "recommendations": {"best": "f9-044", "balanced": "lean", "simplest": "lean"}}
    for code, loss in (("f9-044", 1.), ("lean", 1.02), ("broken", 1.04), ("split", 2.)):
        lean, failed = code == "lean", code == "broken"
        integrated = lean or failed
        jumps = [.5, -.5] if integrated else [0., 0.]
        work = 80 if lean else 100
        views = {}
        for device in ("cpu", "gpu"):
            for path in ("display", "open"):
                base = work * (1 if path == "display" else 2)
                views[device + "_" + path] = {
                    "cost": base, "limit_pct": 5, "setup": 100000,
                    "amortized": {k: base + 100000 / count for k, count in pixels.items()},
                    "lookup_sensitivity": {"half": {"savings_pct": 100 - work}, "double": {"savings_pct": 100 - work}},
                    "savings_pct": 100 - work, "eligible": not failed}
        data["designs"][code] = {"order": "XTBNSCE", "hue": "linear" if integrated else "rational",
                                 "tone_family": "integrated" if integrated else "exact",
                                 "fit_key": "shared" if integrated else code,
                                 "implementation": "inverse-table" if lean else "paired-table" if failed else "exact",
                                 "edits": ["drop-black"] if integrated else [], "locations": list(range(11)),
                                 "controls": {"xyz": 1 if integrated else 2, "aces": 1 if integrated else 2}}
        if integrated:
            reads = {k: 2 if failed or k == "inverse" else 0 for k in ("display", "open", "inverse")}
            data["designs"][code]["table"] = {
                "cells": 512, "bytes": 4096, "setup": {"cpu": 45000, "gpu": 32000},
                "reads": reads, "packed_fetches": reads, "dependent_reads": reads,
                "fp32_error": 1.e-4 if failed else 1.e-7, "elasticity_error": 1.e-8,
                "tested_cells": [128, 256, 512], "passed": not failed,
                "quintic": {"cells": 256, "bytes": 8192, "forward": 2.e-8, "cpu": 110, "gpu": 140,
                            "passed": True}}
        lookup = {name: 1.e-4 if failed else 0. for name in (
            "max_delta_e", "mean_delta_e", "validation_max_delta_e", "validation_mean_delta_e")}
        penalty = {k: 2. if failed else 0. for k in ("joint_change_pct", "worst_diagonal_grade_pct")}
        stage = {"cpu": work, "gpu": work, "operations": work}
        data["costs"][code] = {k: {"stages": {"X": stage}} for k in ("display", "open", "inverse")}
        failures = [{"grade": "ev0-2383fix", "training": "uniform", "stages": ["tone"]}] if failed else []
        change = 100. * (loss - 1.)
        scores = {w: {w: {"mean_change_pct": change, "worst_change_pct": change,
                           "worst_grade": "ev0-2383fix"}} for w in ("photo", "uniform")}
        scores.update(joint_change_pct=change, worst_diagonal_grade_pct=change)
        if code != "split":
            data["ranking"].append({"code": code, "holdout": scores, "fit": scores, "validation": scores,
                                    "approximation": dict.fromkeys(("fit", "holdout", "validation"), penalty)
                                    if integrated else None, "lookup": lookup if integrated else None,
                                    "break_even_pixels": {"cpu": None, "gpu": 824} if failed else None,
                                    "failures": failures, "eligible": not failed, "passed": not failed,
                                    "views": views, "max_slope_jump": max(jumps)})
        for grade, mode in (("ev0-rgc-5219", "xyz"), ("ev0-2383fix", "aces")):
            item = data["targets"].setdefault(grade, {"mode": mode, "orders": {}})
            orders = item["orders"][code] = {}
            for i, training in enumerate(("photo", "uniform")):
                metrics = {w: {"loss": loss * (1 + i + j), "mean_delta_e": .7, "p95_delta_e": 1.5}
                           for j, w in enumerate(("photo", "uniform"))}
                orders[training] = {
                    "fit": metrics, "holdout": metrics, "validation": metrics,
                    "screens": {"hue_density": {"knot_degrees": [30, 60], "slope_jumps": jumps},
                                "open_roundtrip": {"max_error": 1.e-9, "tolerance": 1.e-8, "passed": True}},
                    "lookup": lookup if integrated else None,
                    "settings": {"tone": 1.} if integrated else {"tone": 1., "</script><b>Unsafe</b>": 1.},
                    "curves": {"Hue rate": [[0., 180., 360.], [1., loss + i, 1.]]},
                    "unit": ["raw-trial"], "starts": ["raw-start"],
                    "validation_regions": {"signed_ap1": {"pixels": 100, "mass": 1.,
                                                           "contribution": metrics[training]["loss"]}},
                }
    return data


_CHECK = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',error=>errors.push(error));
  await page.goto(process.argv[1]);
  await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const set=(id,value)=>{get(id).value=value;get(id).dispatchEvent(new Event('change'))};
    const d=JSON.parse(get('study').textContent);
    const check=(ok,text)=>{if(!ok)throw Error(text)};
    const active=()=>get('ranking').querySelector('.active').dataset.code;
    check(active()===(d.recommendations.balanced||d.reference),'Wrong initial choice');
    check(get('ranking').rows.length===Object.keys(d.models).length,'Missing finalist');
    check(get('grades').rows.length===Object.keys(d.grades).length,'Missing grade');
    check(get('picks').children.length===4,'Missing Tone recommendation');
    for(const option of get('filter').options){
      if(option.disabled)continue;
      set('filter',option.value);
      const expected=Object.values(d.models).filter(m=>!option.value||
        [m.design.tone_family,m.design.implementation].includes(option.value)).length;
      check(get('ranking').rows.length===expected,'Wrong Tone filter');
    }
    set('filter','');
    for(const button of get('picks').children){
      if(button.disabled)continue;
      button.click();
      check(active()===button.dataset.code,'Wrong recommendation');
      check(d.models[active()].eligible,'Recommended an excluded model');
    }
    for(const k of Object.keys(d.models)){
      [...get('ranking').rows].find(r=>r.dataset.code===k).querySelector('button').click();
      check(active()===k,'Model selection lost');
      check(get('locations').rows.length===11,'Missing design constants');
      const fit=d.models[k].grades[get('grade').value].photo;
      const design=d.models[k].design;
      check(get('tableInfo').hidden===(design.tone_family==='exact'),'Wrong Tone details');
      if(design.table){
        check(get('reads').rows.length===3&&get('penalty').rows.length===2,'Missing table evidence');
        check(get('precision').textContent.includes(design.table.passed?'Passed':'Failed'),'Table guard');
        if(!design.table.passed)check(!d.models[k].eligible,'Failed table still eligible');
      }
      check(get('amortized').rows.length===4,'Missing amortized costs');
      check(get('lookupWeights').rows.length===4,'Missing read cost sensitivity');
      check(get('amortized').rows[0].cells[2].textContent===d.models[k].views.cpu_display.amortized.preview.toFixed(3),
        'Preview cost');
      check(get('knots').rows.length===fit.jumps.length,'Stale knot count');
      check(get('controls').textContent.startsWith(Object.keys(fit.settings).length+' '),'Stale controls');
      for(const option of get('view').options){
        set('view',option.value);
        const device=option.value.split('_')[0];
        const sum=[...get('stages').rows].reduce((n,r)=>
          n+Number(r.cells[device==='cpu'?2:3].textContent.replaceAll(',','')),0);
        check(sum===d.models[k].views[option.value].cost,'Incorrect stage sum for '+k+' / '+option.value);
      }
    }
    for(const p of d.parts)set('part',p);
    for(const option of get('sort').options)set('sort',option.value);
    get('baseline').click();
    check(active()===d.reference,'Baseline ignored');
    for(const grade of Object.keys(d.grades)){
      set('grade',grade);
      for(const option of get('pair').options){
        const [train,score]=option.value.split('-');
        set('pair',option.value);
        const fit=d.models[d.reference].grades[grade][train];
        check(get('grades').querySelector('tr.active').cells[2].textContent===
          fit[get('part').value][score][0].toFixed(4),'Stale loss');
        check(get('regionNote').textContent.includes(train+' weights'),'Wrong regional weighting');
        check(get('regions').rows.length===Object.keys(fit.regions).length,'Missing region');
        check(get('regionTotal').textContent.includes('0.00%'),'Reference delta should be zero');
      }
    }
    for(const option of get('curve').options){
      set('curve',option.value);
      check(get('plot').querySelectorAll('polyline').length===2,'Missing response');
    }
    get('cursor').value=0;
    get('cursor').dispatchEvent(new Event('input'));
    check(get('angle').value==='0°','Cursor ignored');
    if(d.models.lean){
      get('ranking').querySelector('[data-code=lean]').cells[7].querySelector('button').click();
      check(get('grade').value==='ev0-2383fix'&&get('pair').value==='photo-photo','Wrong worst comparison');
      check(!get('pipeline').textContent.includes('Black Level'),'Dropped stage still active');
      check(get('jump').textContent.includes('0.5000'),'Wrong slope jump');
      check(get('regionTotal').textContent.includes('+2.00%'),'Incorrect weighted region comparison');
      check(get('grades').querySelector('tr.active').cells[4].textContent==='-49.00%','Incorrect historical loss');
      get('peer').click();
      check(active()==='broken'&&get('precision').textContent.includes('Failed'),'Wrong paired implementation');
      check(get('breakEven').textContent.includes('824 pixels'),'Break-even count');
      check(get('penalty').rows[0].cells[1].textContent==='+2.00000%','Lookup penalty');
      check(get('setup').textContent.includes('45,000'),'Missing setup cost');
      check(get('reason').textContent.includes('tone'),'Missing failed screen');
    }
    check(!/NaN|Infinity|undefined/.test(document.querySelector('main').innerHTML),'Invalid output');
    check(!document.querySelector('#settings b'),'Control label executed as HTML');
  });
  await page.setViewportSize({width:375,height:812});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)) throw Error('Horizontal page overflow');
  if(errors.length) throw errors[0];
} finally {
  await browser.close();
}
"""


class BalanceHtmlTest(unittest.TestCase):
    def test_isolated_payload(self):
        data = fixture()
        page = balance_html.html(data)
        for excluded in ("raw-trial", "raw-start", "<b>Unsafe"):
            self.assertNotIn(excluded, page)
        raw = page.split('id="study" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertIn("</script><b>Unsafe</b>", json.loads(raw)["models"]["f9-044"]["grades"]
                      ["ev0-rgc-5219"]["photo"]["settings"])
        data["targets"]["ev0-2383fix"]["orders"]["lean"]["photo"]["curves"]["Hue rate"][0][1] = 45.
        with self.assertRaisesRegex(ValueError, "Hue axis"):
            balance_html.html(data)

    def test_browser(self):
        with TemporaryDirectory(dir="/tmp") as directory:
            folder = Path(directory)
            config = folder / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=directory, TMP=directory, TEMP=directory, HOME=directory)
            if "BALANCE_REPORT" in os.environ:
                page = Path(os.environ["BALANCE_REPORT"]).resolve()
            else:
                page = folder / "index.html"
                page.write_text(balance_html.html(fixture()), encoding="utf-8")
            subprocess.run([os.environ["NODE"], "--input-type=module", "-e", _CHECK, page.as_uri()],
                           env=env, timeout=90, check=True)
