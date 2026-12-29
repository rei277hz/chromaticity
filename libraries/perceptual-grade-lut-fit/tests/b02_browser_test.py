"""Offline Chromium interaction and FP64 parity for every B02 Tone and color law."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape


def _probe(design, theta):
    """A reference sample at both possible color stages, before Compression."""
    from dataclasses import replace

    import jax.numpy as jnp

    from color_tools.perceptual_grade_lut_fit import alt_order_knots, b02_model, stages, tone

    a = jnp.pi / 6.
    c = stages._decode_saturation(.5)
    p = jnp.array([[1., c * jnp.cos(a), c * jnp.sin(a)]]) * tone.ray_gain(1., 66.*c, 45., False)
    knots = alt_order_knots.knots(design.locations)
    effective = b02_model.settings(theta, knots, design)
    result = {}
    for order in (("early", "late") if design.color else ("none",)):
        d = replace(design, stage=order)
        points = p
        for token in d.order:
            if token == "C":
                break
            if token != "X":
                points = b02_model.advance(token, effective, points, knots, d)
        result[order] = points[0].tolist()
    return result


def _fixture():
    from dataclasses import replace

    import numpy as np

    from color_tools.perceptual_grade_lut_fit import (
        b01_model, b01_report, b02_html, b02_model, b02_replay, f9_model,
    )

    models, orders = {}, {}
    loc = list(b01_model.FIXED.locations)
    loc[1], loc[7], loc[10] = 49.2, 141.6, .43
    designs = [("A02-1000", b02_model.A02_1000), ("B01-Continuous", replace(b01_model.FIXED, locations=loc))]
    for i, color in enumerate((0, 1, 6, 3, 4, 5, 2, 5), 1):
        d = b02_model.Design(i, color, ("early" if i % 2 else "late") if color else "none", tuple(loc))
        designs.append((d.key, d))
    splits = ("fit", "holdout", "validation")
    for code, d in designs:
        candidate = isinstance(d, b02_model.Design)
        active = d.mask("xyz")
        theta = d.reset.copy()
        theta[9:12] = [2.15, 28., 521.]
        for k, name in enumerate(d.names()):
            if name in ("shadow_contrast", "midtone_contrast", "white_contrast", "tone_tangent_stops",
                        "lower_bend", "upper_bend"):
                theta[k] = -.7 if name.startswith("upper") else 1.43
            elif name.endswith("_color") or name == "color_balance":
                theta[k] = .51 if name != "highlight_color" else -.43
            elif name.startswith("toning_"):
                theta[k] = .3 * np.cos(k)
            elif name == "merged_black_level":
                theta[k] = 2.
            elif name == "saturation_stops":
                theta[k] = .27
            elif name == "saturation_contrast":
                theta[k] = 1.43
        scores = {k: dict(joint_change_pct=-.1, worst_diagonal_grade_pct=.1) for k in splits}
        models[code] = dict(design=d.fields(), tone=f"T{d.family}" if candidate else code[:3],
                            color=f"C{d.color}" if candidate else "Follow", order=d.stage if candidate else "early",
                            passed_fits=18, landmarks=b01_report.landmarks(d), scores=scores, quality=.5,
                            control_count=6, eligible=candidate)
        settings = {k: float(x) for k, x, use in zip(d.names(), f9_model.physical(theta, d), active, strict=True) if use}
        settings["</script><i>injected</i>"] = 2.
        curves = b02_replay.curves(d, theta)
        if candidate:
            curves["probe"] = _probe(d, theta)
        orders[code] = {w: dict(settings=settings, curves=curves, hits=[], passed=True, screens={},
                                profile=b02_replay.profile_check(**curves["guides"]),
                                diagnostics=dict(controls={}),
                                **{k: {w: dict(loss=1.25)} for k in splits}) for w in ("photo", "uniform")}
    selection = dict(placements=[dict(code=d.key, ratio=1.25) for d in b02_model.candidates()])
    return b02_html.html(dict(models=models, ranking=list(models), recommendation=None,
                              selection=selection,
                              targets={"ev0-rgc-8547": dict(orders=orders)}))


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
    const close=(actual,want,where)=>check(Math.abs(actual-want)<=2e-7*(1+Math.abs(want)),
                                           where+' got '+actual+' expected '+want);
    const set=(id,value)=>{$(id).value=value;$(id).dispatchEvent(new Event('change'))};
    check(!$('workbench').hidden&&!document.querySelector('i'),'Missing or unsafe preview');
    check($('model').length===(full?16:8)&&$('grade').length===(full?9:1),'Missing grade or candidate');
    check($('placements').textContent.split('%').length===99,'Incomplete design search');
    check($('placements').textContent.split('★').length===1+candidates.length,'Incomplete selection');
    for (const code of candidates) {
      set('model',code);
      const d=study.models[code].design;
      check($('excluded').hidden===study.models[code].eligible,'Missing candidate eligibility warning');
      for (const [name,t] of Object.entries(study.targets)) {
        for (const w of ['photo','uniform']) {
          const fit=t.orders[code][w],m=makeModel(d,fit.settings),series=fit.curves;
          const key=[code,name,w].join(' ');
          series.input.forEach((x,i)=>{
            const [y,s]=m.tone.at(x);
            close(y,series.output[i],key+' Tone');
            close(s,series.slope[i],key+' slope');
            close(x?x*s/y:1,series.elasticity[i],key+' contrast');
          });
          series.guides.v.forEach((v,i)=>{
            for(let j=0;j<3;j++) close(m.color.guide(j,v),series.guides.x[j][i],key+' guide '+j);
          });
          for(const [order,result] of Object.entries(series.probe||{})){
            probeOutput(m,45,.5,Math.PI/6,order).forEach((x,i)=>close(x,result[i],key+' probe '+order));
          }
        }
      }
      check($('comparison').querySelectorAll('tr').length===4,'Missing comparisons');
      check($('profiles').querySelectorAll('tr').length===4,'Missing guide geometry checks');
      check($('positions').querySelectorAll('tr').length===12,'Missing full precision landmarks');
      check($('grades').querySelectorAll('tr').length===1+2*$('grade').length,'Per-grade results incomplete');
      if (d.color) {
        set('order',d.stage==='early'?'late':'early');
        check($('probe').querySelector('.chosen').dataset.order!==d.stage,'Stale stage');
      }
      $('neutral').click();
      for(const h of [0,1,25,77,100,150]) close(model.tone.at(h)[0],h,'neutral');
      for(const i of [0,1,2]) close(model.color.guide(i,.35),.25*(i+1),'neutral guide');
      for(const key of controls) {
        const slider=$(key);
        slider.value=String(Number(slider.min)*.35+Number(slider.max)*.65);
        slider.dispatchEvent(new Event('input'));
        check($('state').classList.contains('edited'),'Edit not identified');
        check(!/NaN|Infinity|undefined/.test($('workbench').innerText),'Invalid number after edit');
      }
      $('restore').click();
      check(!$('state').classList.contains('edited'),'Restore failed');
    }
    set('weights','uniform');
    for (const grade of Object.keys(study.targets)) set('grade',grade);
    set('control','shadow_contrast');
    check($('isolate').checked&&$('tone').querySelector('polyline[stroke-dasharray="5 4"]'),'No influence overlay');
    $('isolate').click();
    // Use a known interior fit and zoom so every interactive handle has travel.
    const choice=candidates.find(k=>study.models[k].design.family===8);
    set('model',choice);
    $('neutral').click();
    // Fitted anchors can be nearly coincident. Give the source handles
    // room before testing drag travel under any legal fitted layout.
    if(full) {
      change('input_shadows_nits',.1);
      change('input_midtones_nits',70.);
      change('input_highlights_nits',1750.);
    }
    set('zoom',full?'auto':'full');
  },Boolean(process.env.B02_HTML));
  async function drag(selector,dx,dy) {
    const handle=page.locator(selector).first();
    await handle.scrollIntoViewIfNeeded();
    const [x,y]=await handle.evaluate(node=>{
      const p=node.tagName==='path'?node.getPointAtLength(.38*node.getTotalLength()):new DOMPoint();
      const s=p.matrixTransform(node.getScreenCTM());
      const hit=document.elementFromPoint(s.x,s.y)?.closest('[data-handle]');
      if(hit!==node) throw Error('Missed '+node.dataset.handle+' with '+hit?.dataset.handle);
      return [s.x,s.y];
    });
    await page.mouse.move(x,y);
    if(selector.includes('guide')&&!await page.locator('#colorControls .targeted').count())
      throw Error('No active guide cue');
    await page.mouse.down();
    await page.mouse.move(x+dx,y+dy,{steps:4});
    await page.mouse.up();
  }
  const initial=await page.evaluate(()=>settings.input_midtones_nits);
  await drag('[data-handle=input_midtones_nits]',8,0);
  await drag('[data-handle=shadow_contrast]',0,-20);
  await drag('[data-handle=upper_bend]',0,-8);
  await page.evaluate(initial=>{
    if (!(settings.input_midtones_nits>initial&&settings.shadow_contrast>0&&settings.upper_bend>0))
      throw Error('Tone drag failed');
    $('model').value=candidates.find(k=>study.models[k].design.color===6);
    $('model').dispatchEvent(new Event('change'));
    $('neutral').click();
  },initial);
  await drag('[data-handle=guide]',10,0);
  if (!await page.evaluate(()=>colors[design.color].some(k=>settings[k]>0))) throw Error('Color drag failed');
  await page.setViewportSize({width:375,height:812});
  if (!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if (errors.length) throw errors[0];
} finally {await browser.close()}
"""


class B02BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            if "B02_HTML" in env:
                html = Path(env["B02_HTML"]).resolve()
            else:
                html = folder / "index.html"
                html.write_text(_fixture(), encoding="utf-8")
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
