"""B04 offline editing, control masks and independent FP64 replay parity."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape


def _fixture():
    from dataclasses import replace

    from color_tools.perceptual_grade_lut_fit import (
        b02_model, b03_model, b04_html, b04_model, b04_replay, b04_report, f9_model,
    )

    references = b04_model.REFERENCES
    models, orders = {}, {}
    designs = [b02_model.A02_1000, b03_model.Design(9, 8), b03_model.Design(4, 6), b03_model.Design(10, 8)]
    finalists = []
    for r, (t, g) in enumerate(((3, 0), (9, 7), (11, 3), (12, 4), (13, 8), (14, 9), (9, 5))):
        levels = (.06, .17, .37, .72, .93)
        if g in (5, 7):
            levels = (0., .22, .44, .72, 1.)
        finalists.append(b04_model.Design(t, 7 if r == 2 else 8, geometry=g, response=r,
                                          saturation=levels, skew={4: 1., 5: -1., 6: -.28}.get(r, 0.)))
    guards = [replace(finalists[4], hue_gap=gap) for gap in (.001, .01)]
    designs.extend(finalists + guards)
    for i, d in enumerate(designs):
        code = d.key if i else references[0]
        theta = d.reset.copy()
        theta[9:12] = [1.5, 38., 1750.]
        names, active = d.names(), d.mask("xyz")
        for j, name in enumerate(names):
            if not active[j]:
                continue
            if name in ("shadow_contrast", "midtone_contrast", "white_contrast"):
                theta[j] = 1.32
            elif name.endswith("_color"):
                theta[j] = -.54 if name == "midtone_color" else .72
            elif name == "saturation_stops":
                theta[j] = .28
            elif name == "saturation_contrast":
                theta[j] = 1.42
        settings = {k: float(v) for k, v, use in zip(names, f9_model.physical(theta, d), active, strict=True) if use}
        settings["</script><i>injected</i>"] = 42.
        scores = {k: dict(joint_change_pct=-.3) for k in ("fit", "holdout", "validation")}
        count = len(b04_replay.controls(d)[0])
        curves = b04_replay.curves(d, theta)
        profile = b04_replay.profile_check(d, curves)
        models[code] = dict(design=d.fields(), landmarks=b04_report.landmarks(d), passed_fits=18,
                            scores=scores, vs_t9=scores, control_count=count, shape=profile if i else None,
                            panel_count=count + 1 + int("saturation_stops" in settings), eligible=d in finalists)
        orders[code] = {w: dict(settings=settings, curves=curves, hits=[], screens={}, passed=True, profile=profile,
                                **{k: {w: dict(loss=1.25)} for k in scores}) for w in ("photo", "uniform")}
    placements = [dict(code=d.key, ratio=.96) for d in finalists]
    screen = [dict(code=b04_model.code(t, g, 0), ratio=1. + g * .01)
              for t in b04_model.FAMILIES for g in range(10)]
    screen.extend(dict(code=b04_model.code(t, g, r), ratio=.99)
                  for t, g in ((9, 7), (11, 3), (12, 4), (13, 8)) for r in range(1, 7))
    return b04_html.html(dict(models=models, ranking=list(models), best=finalists[4].key, simpler=finalists[1].key,
                              robust=finalists[3].key, smoothest=finalists[5].key, budget=b04_model.BUDGET,
                              references=references, reference=references[0], guards=[g.key for g in guards],
                              selection=dict(screen=screen, placements=placements),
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
    const close=(x,y,key)=>check(Math.abs(x-y)<=2e-7*(1+Math.abs(y)),key+' got '+x+' expected '+y);
    const set=(id,v)=>{$(id).value=v;$(id).dispatchEvent(new Event('change'))};
    check(!$('workbench').hidden&&!document.querySelector('i'),'Missing or unsafe preview');
    check($('model').length===(full?6:7)&&$('grade').length===(full?9:1),'Missing finalist or grade');
    check($('compare').value==='B03-T9-C8-early','Wrong default comparison');
    check($('compare').length===study.ranking.length-1,'Missing comparisons');
    check($('ranking').children.length===study.ranking.length,'Incomplete ranking');
    check(document.querySelectorAll('td[title^="B04-T"]').length===60+28,'Incomplete training matrices');
    check(candidates.every(c=>c.startsWith('B04-')&&!c.includes('-H')),'Guard or reference in contest');
    for (const code of candidates) {
      set('model',code);
      check(controls.length===models[code].panel_count,'Control count');
      check(Boolean($('saturation_stops'))===(design.response!==1),'Global saturation mismatch');
      check(Boolean($('midtone_color'))===(design.response!==2),'Midtone saturation mismatch');
      close(Number($('shadow_color').max),design.response===3 ? .97 : .9,'Regional limit');
      check($('gapNote').innerText.includes(number(100*models[code].gap)+'%'),'Spacing constraint');
      check($('appearance').querySelectorAll('[data-knot]').length===5,'Missing saturation markers');
      check($('response').querySelectorAll('circle').length===3,'Missing response probes');
      for (const name of Object.keys(study.targets)) for (const w of ['photo','uniform']) {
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
      }
      const before=$('comparison').textContent;
      $('neutral').click();
      for (const h of [0,1,25,77,100,160]) close(tone.at(h)[0],h,'neutral');
      for (const i of [0,1,2]) close(color.guide(i,.35),.25*(i+1),'neutral guide');
      change('shadow_color',.6);
      change('highlight_color',-.7);
      const knots=design.saturation;
      close(color.guide(1,0),.5+.15/(1+.5*Math.abs(design.skew)),'shadow');
      close(color.guide(1,knots[2]),.5,'independence');
      for (const v of knots) close(guideCurvature(v),0,'curvature at knot');
      for (let i=0;i<4;i++) {
        const v=(knots[i]+knots[i+1])/2,h=(knots[i+1]-knots[i])/1000;
        const a=color.guide(1,v-h),b=color.guide(1,v),c=color.guide(1,v+h);
        const numeric=(a-2*b+c)/(h*h*Math.hypot(1,(c-a)/(2*h))**3);
        check(Math.abs(guideCurvature(v)-numeric)<.00005*(1+Math.abs(numeric)),code+' curvature');
      }
      check($('comparison').textContent===before,'Edits overwrote saved scores');
      $('restore').click();
      check(!$('state').classList.contains('edited'),'Restore failed');
    }
    for (const c of study.ranking) if (c!==study.reference) set('compare',c);
    set('weights','uniform');
    set('model',study.best??candidates[0]);
    $('neutral').click();
  },Boolean(process.env.B04_HTML));
  const svg=page.locator('#appearance');
  await svg.scrollIntoViewIfNeeded();
  const [x,y,dx,v]=await svg.evaluate(node=>{
    const M=node.getScreenCTM();
    const v=(design.saturation[0]+design.saturation[1])/2;
    const pt=new DOMPoint(left+side/2,topEdge+side*(1-v)).matrixTransform(M);
    return [pt.x,pt.y,M.a*side*.03,v];
  });
  await page.mouse.move(x,y);
  await page.mouse.down();
  await page.mouse.move(x+dx,y,{steps:4});
  await page.mouse.up();
  if(!await page.evaluate(v=>Math.abs(color.guide(1,v)-.53)<.006&&settings.shadow_color>0,v))
    throw Error('Guide did not follow the pointer');
  await page.setViewportSize({width:375,height:812});
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)) throw Error('Mobile overflow');
  if(errors.length) throw errors[0];
} finally {await browser.close()}
"""


class B04BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as home:
            folder = Path(home)
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config = folder / "fonts.conf"
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=home, TMP=home, TEMP=home, HOME=home)
            if "B04_HTML" in env:
                html = Path(env["B04_HTML"]).resolve()
            else:
                html = folder / "index.html"
                html.write_text(_fixture(), encoding="utf-8")
            subprocess.run([env["NODE"], "--input-type=module", "-e", _CHECK, html.as_uri()],
                           env=env, timeout=120, check=True)
