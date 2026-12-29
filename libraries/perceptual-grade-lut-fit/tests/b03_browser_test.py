"""Offline interactions and agreement with the FP64 B03 replay."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape


def _fixture():
    from dataclasses import replace

    from color_tools.perceptual_grade_lut_fit import (
        b02_model, b03_html, b03_model, b03_replay, b03_report, f9_model,
    )

    models, orders = {}, {}
    examples = ((1, 5), (3, 6), (4, 7), (5, 8), (9, 5), (10, 8))
    designs = [(b02_model.REFERENCE, b02_model.A02_1000)]
    for t, c in ((4, 4), (4, 5), (3, 6)):
        d = b02_model.Design(t, c, "early")
        designs.append((d.key, d))
    for d in b03_model.candidates():
        if (d.family, d.color) in examples:
            d = replace(d, saturation=(.08, .21, .364, .622, .93))
            designs.append((d.key, d))
    for code, d in designs:
        candidate = isinstance(d, b03_model.Design)
        theta = d.reset.copy()
        theta[9:12] = [1.5, 38., 1750.]
        names = d.names()
        for i, name in enumerate(names):
            if name in ("shadow_contrast", "midtone_contrast", "white_contrast", "tone_tangent_stops"):
                theta[i] = 1.35
            elif name.endswith("_color") or name == "color_balance":
                theta[i] = -.42 if name == "midtone_color" else .67
            elif name == "saturation_stops":
                theta[i] = .32
            elif name == "saturation_contrast":
                theta[i] = 1.48
        settings = {k: float(v) for k, v, use in zip(names, f9_model.physical(theta, d), d.mask("xyz"), strict=True)
                    if use}
        settings["</script><i>injected</i>"] = 42.
        scores = {k: dict(joint_change_pct=-.3, worst_diagonal_grade_pct=2.) for k in ("fit", "holdout", "validation")}
        models[code] = dict(design=d.fields(), landmarks=b03_report.landmarks(d), passed_fits=18, quality=.6,
                            scores=scores, control_count=len(b03_replay.controls(d)[0]), eligible=candidate)
        curves = b03_replay.curves(d, theta)
        orders[code] = {w: dict(settings=settings, curves=curves, hits=[], screens={}, passed=True,
                                profile=dict(passed=True, tone_inflections=[0, 1, 1, 0]),
                                **{k: {w: dict(loss=1.25)} for k in scores}) for w in ("photo", "uniform")}
    return b03_html.html(dict(models=models, ranking=list(models), best="B03-T10-C8-early", simpler="B03-T3-C6-early",
                              reference=b02_model.REFERENCE, targets={"ev0-rgc-8547": dict(orders=orders)}))


_CHECK = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
try {
  const page=await browser.newPage({offline:true,viewport:{width:1440,height:960}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e));
  page.on('request',r=>{if(/^https?:/.test(r.url())) errors.push(Error('External request'))});
  await page.goto(process.argv[1]);
  if (errors.length) throw errors[0];
  await page.evaluate(full=>{
    const check=(ok,msg)=>{if (!ok) throw Error(msg)};
    const close=(x,y,key)=>check(Math.abs(x-y)<=2e-7*(1+Math.abs(y)),key+' got '+x+' expected '+y);
    const set=(id,v)=>{$(id).value=v;$(id).dispatchEvent(new Event('change'))};
    check(!$('workbench').hidden&&!document.querySelector('i'),'Missing or unsafe preview');
    check($('model').length===(full?24:6)&&$('grade').length===(full?9:1),'Missing grade or candidate');
    check($('compare').length===candidates.length+3,'Missing references');
    check($('ranking').children.length===candidates.length+4,'Incomplete ranking');
    for (const code of candidates) {
      set('model',code);
      check($('excluded').hidden===models[code].eligible,'Missing eligibility warning');
      check($('appearance').querySelectorAll('[data-knot]').length===5,'Missing saturation markers');
      check($('appearance').querySelectorAll('[data-tone]').length===5,'Missing Tone markers');
      check($('bands').querySelectorAll('tr').length===6,'Missing landmark coordinates');
      check($('grades').querySelectorAll('tr').length===1+2*$('grade').length,'Incomplete per-grade results');
      for (const name of Object.keys(study.targets)) {
        for (const w of ['photo','uniform']) {
          const row=fit(code,name,w),series=row.curves;
          const t=toneModel(design,row.settings),c=colorModel(design,row.settings);
          const key=[code,name,w].join(' ');
          series.input.forEach((x,i)=>{
            const [y,s]=t.at(x);
            close(y,series.output[i],key+' Tone');
            close(s,series.slope[i],key+' slope');
          });
          series.guides.v.forEach((v,i)=>{
            for(let j=0;j<3;j++) close(c.guide(j,v),series.guides.x[j][i],key+' guide '+j);
          });
          for (const v of design.saturation) {
            check(series.guides.v.some(x=>Math.abs(x-v)<1e-10),key+' missing anchor');
          }
        }
      }
      const before=$('comparison').textContent;
      $('neutral').click();
      for (const h of [0,1,25,77,100,160]) close(tone.at(h)[0],h,'neutral');
      for (const i of [0,1,2]) close(color.guide(i,.35),.25*(i+1),'neutral guide');
      change('shadow_color',.6);
      close(color.guide(1,0),.65,'shadow');
      close(color.guide(1,1),.5,'highlight independence');
      close(color.guide(1,design.saturation[2]),.5,'midpoint independence');
      change('highlight_color',.6);
      close(color.guide(1,1),.65,'highlight');
      for (const key of controls) {
        const slider=$(key);
        slider.value=Number(slider.min)*.35+Number(slider.max)*.65;
        slider.dispatchEvent(new Event('input'));
        check($('state').classList.contains('edited'),'Edit not identified');
        check(!/NaN|Infinity|undefined/.test($('workbench').innerText),'Invalid number after edit');
      }
      check($('comparison').textContent===before,'Preview overwrote scores');
      $('restore').click();
      check(!$('state').classList.contains('edited'),'Restore failed');
    }
    for (const g of Object.keys(study.targets)) set('grade',g);
    for (const ref of ['B02-T4-C5-early','B02-T3-C6-early',candidates[0]]) set('compare',ref);
    set('weights','uniform');
    $('toneTicks').click();
    check(!$('appearance').querySelector('[data-tone]'),'Tone overlay stayed on');
    set('model','B03-T10-C8-early');
    $('neutral').click();
    change('input_shadows_nits',.1);
    change('input_midtones_nits',70.);
    change('input_highlights_nits',1750.);
    set('zoom','auto');
  },Boolean(process.env.B03_HTML));
  async function drag(selector) {
    const handle=page.locator(selector);
    await handle.scrollIntoViewIfNeeded();
    const [x,y]=await handle.evaluate(node=>{
      const p=node.tagName==='polyline'?node.getPointAtLength(.4*node.getTotalLength()):
        new DOMPoint(node.cx.baseVal.value,node.cy.baseVal.value);
      const s=p.matrixTransform(node.getScreenCTM());
      if(document.elementFromPoint(s.x,s.y)!==node) throw Error('Missed '+node.dataset.handle);
      return [s.x,s.y];
    });
    await page.mouse.move(x,y);
    if(selector.includes('guide')&&!await page.locator('#colorControls .targeted').count())
      throw Error('No active guide cue');
    await page.mouse.down();
    await page.mouse.move(x+10,y,{steps:4});
    await page.mouse.up();
  }
  await drag('[data-handle=input_midtones_nits]');
  await drag('[data-guide="1"]');
  if(!await page.evaluate(()=>settings.input_midtones_nits>70&&bands.some(k=>settings[k]>0)))
    throw Error('Drag did not change the settings');
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class B03BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            if "B03_HTML" in env:
                html = Path(env["B03_HTML"]).resolve()
            else:
                html = folder / "index.html"
                html.write_text(_fixture(), encoding="utf-8")
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
