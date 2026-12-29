"""Exercise both offline fit studies and every view of their published files."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

from color_tools.perceptual_grade_lut_fit import f9_html


def fixtures():
    from color_tools.perceptual_grade_lut_fit import control_landmarks, f9_model

    data = dict(reference="f9-044", targets={}, ranking=[], designs={}, costs={},
                recommendations=dict(balanced="R01", best="R01", simplest="R01"),
                screen=[dict(name="Toning power", change=-1., worst=2.)],
                placements=[dict(name="Initial", expanded=False, ratio=.991, iterations=100, converged=False,
                                 boundaries=[], shapes=f9_model.SHAPES, locations=f9_model.LOCATIONS, stop="Limit")])
    for code, design in (("f9-044", f9_model.BASELINE), ("R01", f9_model.Design(black="rational", shapes=(1., 1., 2.)))):
        chosen = code == "R01"
        data["designs"][code] = design.fields()
        profile = dict(operations=90, cpu=150, gpu=100)
        data["costs"][code] = {name: {"stages": {"T": profile}} for name in ("open", "inverse", "display")}
        views = {k: {"cost": profile[k.split("_")[0]] * (1 + k.endswith("open"))} for k in f9_html.VIEWS}
        scores = dict(joint_change_pct=-1. if chosen else 0., worst_diagonal_grade_pct=0.,
                      mean_delta_e_squared=(1. - .01 * chosen) * 1.5 + .5)
        data["ranking"].append(dict(code=code, safe=True, eligible=chosen, role="Grouped" if chosen else "Reference",
                                    constants=10, branches=2, boundaries=[], failures=[], views=views,
                                    holdout=scores, validation=scores,
                                    neighbors=[dict(index=0, lower=1.002, upper=1.01)] if chosen else [],
                                    ablations={"tangent": dict(code="f9-044", holdout=-1., validation=-1.)} if chosen else {}))
        for name in ("ev0-rgc-5219", "ev0-2383fix"):
            grade = data["targets"].setdefault(name, {"mode": "aces" if name.endswith("fix") else "xyz", "orders": {}})
            fits = grade["orders"][code] = {}
            for i, objective in enumerate(f9_html.PAIRS):
                loss = (1. - .01 * chosen) * (i + 1.)
                settings = {k: float(v) for k, v, active in zip(design.names(), design.reset,
                                                               design.mask(grade["mode"]), strict=True) if active}
                settings.update(input_shadows_nits=3. + i, input_midtones_nits=40., merged_black_level=5. + i,
                                toning_midtones_b=-2., saturation_knee=.5, saturation_contrast=1.5,
                                sqrt_chroma_compression_strength=1., compression_slope=.2)
                settings["</script><b>Probe</b>"] = 3.
                scores = {w: dict(loss=loss + j, mean_delta_e=.7, p95_delta_e=1.3) for j, w in enumerate(f9_html.PAIRS)}
                fits[objective] = dict(fit=scores, holdout=scores, validation=scores, settings=settings, hits=[],
                                       prefix_loss=loss+1., start=0, starts=[dict(stop="limit", iterations=1500)],
                                       screens=dict(open_roundtrip=dict(passed=True, max_error=1.e-12)),
                                       validation_regions={"hdr": dict(pixels=19, mass=.1, contribution=.1 * loss)})
    # Include the publication path even without private input images. The
    # standalone fixture has a recommendation. The second fixture has none.
    data.update(chart="fit", validation_chart="independent")
    transitions = dict(chart="fit", validation_chart="independent", placements=[], ranking=[])
    for code, law in (("f9-044", lambda x: min((x/70.)**2, 1.)),
                      ("smooth", lambda x: x**2/(x**2+40.**2))):
        transitions["ranking"].append(dict(code=code, a=70. if code == "f9-044" else 40.,
                                           response={str(x): law(x) for x in range(201)},
                                           holdout=data["ranking"][0]["holdout"], views=views, failures=[],
                                           validation=data["ranking"][0]["validation"], highlight_change_pct=1.))
    data["recommendations"]["retained"] = "R01"
    data["leaders"] = dict(holdout="R01", validation="R01")
    page = f9_html.html(data, transitions=transitions)
    final = deepcopy(data)
    data["recommendations"] = dict.fromkeys(data["recommendations"])
    data["leaders"] = dict(holdout=None, validation=None)
    data["ranking"][1].update(safe=False, eligible=False, boundaries=["shadow_transition"], failures=["Boundary hit"])
    history = """<!doctype html><script id="study" type="application/json">{"label":"F9's explorer"}</script>
<p id="preview">Tone comparison</p><div id="explorer">
<table><tbody id="ranking"><tr><td>F9-044</td></tr></tbody></table>
<svg id="tonePlot"><polyline points="0,0 1,1"/><polyline points="0,1 1,2"/></svg></div>"""
    yield page, f9_html.combined(history, f9_html.html(data, transitions=transitions))

    # The selected incumbent also represents the shared ±4 refinement.
    # Keep a separate benchmark to test direct, non-F9 comparisons.
    locations = list(f9_model.LOCATIONS)
    locations[7] = locations[8] = control_landmarks.neutral(203. * 2.**2.5)
    final["designs"]["A02"] = f9_model.Design(locations=locations, ties=("highlights",), black="rational",
                                               shapes=(1., 1., 1.), ranges=("tangent",)).fields()
    final["costs"]["A02"] = final["costs"]["R01"]
    for grade in final["targets"].values():
        grade["orders"]["A02"] = deepcopy(grade["orders"]["R01"])
        for fit in grade["orders"]["A02"].values():
            fit["settings"]["tone_tangent_stops"] = 3.
            fit["holdout"]["photo"]["loss"] = .96
    final["ranking"].append(dict(final["ranking"][1], code="A02"))
    for entry, kind in zip(final["ranking"], ("benchmark", "benchmark", "incumbent"), strict=True):
        entry.update(kind=kind, eligible=False, tangent=4 if kind == "incumbent" else 2,
                     regions={"uniform": dict(signed_pp=.2, other_pp=-.1, other_change_pct=None)})
        for weight in f9_html.PAIRS:
            entry["validation"][weight] = {weight: {"mean_change_pct": .1}}
    final["ranking"][-1]["failures"] = ["512 mean exceeds 1%"]
    final.update(recommendations=dict(best=None, balanced=None, simplest=None, retained="A02"),
                 leaders=dict(holdout="A02", validation="A02"), raw_leaders=dict(holdout="A02", validation="A02"),
                 aliases={"A02-S4": "A02"}, comparisons=[dict(kind="benchmark", code="A02", other="R01",
                                                             holdout=-1., validation=.5)],
                 short=[dict(code="A02-S4", change=-2., worst=1., savings=.9)],
                 rejected=[dict(name="A02-I2", reason="Boundary")])
    result = f9_html.html(final, a02=True)
    yield result, f9_html.combined(history, result, page)


_BROWSER = r"""
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});
const check=(ok,text)=>{if(!ok)throw Error(text)};
const errors=[];
async function load(path,options={}){
  const p=await browser.newPage({offline:true,...options});
  p.on('pageerror',error=>errors.push(error));
  p.on('request',request=>{if(/^https?:/.test(request.url()))errors.push(Error('External request'));});
  await p.addInitScript(()=>{
    const append=Element.prototype.append;
    Element.prototype.append=function(...items){
      for(const element of items)element.nodeName.toLowerCase();
      return append.apply(this,items);
    };
  });
  await p.goto(path);
  return p;
}
"""

_B01_CHECK = _BROWSER + r"""
try{
  const url=process.argv[1],mobile={viewport:{width:375,height:812}};
  const preview=await load(url,{...mobile,javaScriptEnabled:false});
  check(await preview.locator('details[open]').count()===2,'Missing results without JavaScript');
  check(await preview.locator('details').nth(1).locator('tr').count()===12,'Missing constants or lift cap');
  await preview.close();
  const p=await load(url,mobile);
  await p.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const check=(ok,text)=>{if(!ok)throw Error(text)};
    const study=JSON.parse(get('study').textContent);
    check(get('grade').length===9,'Missing grade');
    check(document.documentElement.scrollWidth<=innerWidth,'Overflow on a narrow screen');
    const set=(id,value)=>{get(id).value=value;get(id).dispatchEvent(new Event('change'))};
    for(const [name,grade] of Object.entries(study.targets)){
      set('grade',name);
      for(const w of ['photo','uniform']){
        set('weights',w);
        for(const field of ['stops','response']){
          set('follow',field);
          for(const id of ['tone','response','original','placed']){
            const lines=[...get(id).querySelectorAll('polyline')];
            check(lines.length===(id==='tone'||id==='response'?3:5),'Missing curves in '+id);
            check(lines.every(l=>l.getTotalLength()>0&&!/NaN|Infinity|undefined/.test(l.outerHTML)),
                  'Invalid points in '+id);
          }
          check(get('response').querySelectorAll('circle').length===15,'Missing Follow landmarks');
          const rows=get('values').querySelectorAll('tr');
          check(rows.length===4,'Missing score rows');
          for(const row of [...rows].slice(1)){
            const fit=grade.orders[row.cells[0].textContent][w];
            check(row.textContent.includes(fit.validation[w].loss.toFixed(5)),'Stale validation score');
          }
        }
      }
    }
  });
  if(errors.length)throw errors[0];
}finally{await browser.close()}
"""

_CHECK = _BROWSER + r"""
try{
  const mobile={viewport:{width:375,height:812}};
  const staticPage=await load(process.argv[2]||process.argv[1],{...mobile,javaScriptEnabled:false});
  check(await staticPage.locator('#preview').isVisible(),'No preview');
  check(await staticPage.locator('#preview polyline').count()===4,'Missing preview curves');
  check(await staticPage.locator('#staticLandmarks tr').count()===11,'Missing landmark snapshot');
  check(await staticPage.locator('#ranking tr').count()>0,'Missing ranking');
  check(await staticPage.locator('#placements tr').count()>0,'Missing placement');
  const a02=await staticPage.locator('#variants').count()===1;
  if(a02){
    check((await staticPage.locator('header p').textContent()).includes('+2.5 EV (1,148.34 nits)'),
          'Missing historical A02 highlight setting');
    check(await staticPage.locator('#families tr').count()===6,'Missing A02 family');
    check(await staticPage.locator('#comparisons tr').count()>0,'Missing direct comparisons');
    check(await staticPage.locator('#signed tr').count()===await staticPage.locator('#ranking tr').count(),
          'Missing signed diagnostics');
    await staticPage.locator('a[href="#f9"]').click();
    await staticPage.frameLocator('#f9Archive').locator('#preview').waitFor({state:'visible'});
  }
  const landmarks=a02?staticPage.frameLocator('#f9Archive'):staticPage;
  const laws=await landmarks.locator('#transitionRows tr').count();
  check(laws>1&&await landmarks.locator('#transitions polyline').count()===2*(laws-1),'Missing slope curves');
  if(process.argv[2]){
    await staticPage.locator('a[href="#history"]').click();
    await staticPage.frameLocator('#archive').locator('#preview').waitFor({state:'visible'});
    await staticPage.locator('a[href="#landmarks"]').click();
    check(await staticPage.locator('#preview').isVisible(),'Unable to return without JS');
  }
  await staticPage.close();
  const page=await load(process.argv[1]);
  check(await page.locator('#interactive').isVisible(),await page.locator('#status').textContent());
  await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const check=(ok,text)=>{if(!ok)throw Error(text)};
    const read=id=>JSON.parse(get(id).textContent);
    const data=read('study');
    const set=(id,value)=>{get(id).value=value;get(id).dispatchEvent(new Event('change'))};
    const curves=()=>[...get('panels').querySelectorAll('polyline')].map(p=>p.getAttribute('points')).join();
    const painted=()=>{
      check(get('status').hidden,get('status').textContent);
      const lines=[...get('panels').querySelectorAll('polyline')];
      check(lines.length===4&&lines.every(line=>line.getTotalLength()>0),'Missing curve');
      check(get('errors').rows.length===Object.keys(data.grades).length,'Missing grade');
      check(get('locations').rows.length===11,'Missing constants');
      check(!/NaN|Infinity|undefined/.test(get('interactive').textContent),'Invalid number');
      check(!get('settings').querySelector('b'),'HTML injection');
    };
    painted();
    check(get('model').value===data.default,'Wrong default model');
    if(data.a02){
      check(get('compare').value===data.reference,'Wrong initial comparison');
      for(const tr of get('comparisons').rows){
        const key=tr.cells[1].textContent,other=tr.cells[2].textContent;
        tr.cells[1].querySelector('button').click();
        painted();
        check(get('model').value===key&&get('compare').value===other,'Wrong matched pair');
        const name=other===data.reference?'F9-044':other;
        check([...document.querySelectorAll('[data-base]')].every(el=>el.textContent===name),'Stale labels');
        const baseline=read(data.models[other].grades[data.grade].photo);
        check(get('errors').rows[0].cells[1].textContent===baseline.holdout.photo.loss.toFixed(4),'Wrong pair score');
        check(get('panels').querySelector('output').textContent.includes(name),'Stale plot labels');
      }
      set('compare','A02');
      set('model',data.reference);
      painted();
      const t=read(data.models.A02.grades[data.grade].photo).settings.tone_tangent_stops;
      const tangent=[...get('settings').rows].find(r=>r.cells[0].textContent==='tone tangent stops');
      check(tangent.cells[1].textContent===t.toFixed(6),'Wrong comparison settings');
      if(data.recommendations.retained){
        const kind=data.models[data.recommendations.retained].kind;
        check(kind==='variant'||kind==='incumbent','Non-A02 model selected');
      }
    }
    const leader=get('choices').querySelector('[data-part="validation"]');
    if(leader&&!leader.disabled){
      leader.click();
      check(get('model').value===leader.dataset.model&&get('chart').value==='validation','Wrong validation leader');
      check(get('compare').value===data.reference,'Leader did not restore official comparison');
      check(data.models[leader.dataset.model].role!=='Continuous','Unrounded validation leader');
      get('choices').querySelector('button').click();
      check(get('model').value===data.default&&get('chart').value==='holdout','Wrong retained fit');
      check(data.models[data.default].role!=='Continuous','Unrounded research model');
    }
    check(get('ranking').rows.length===Object.keys(data.models).length,'Missing model');
    const saved=curves();
    set('pair','photo-uniform');set('chart','validation');
    check(curves()===saved,'Scoring changed a curve');
    for(const id of Object.keys(data.plots)){set('plot1',id);painted();}
    for(const [key,m] of Object.entries(data.models)){
      set('model',key);
      painted();
      const active=get('ranking').querySelector('tr.active');
      check(active.cells[9].textContent===m.holdout.mean_delta_e_squared.toFixed(4),'Missing raw holdout');
      check(active.cells[10].textContent===m.validation.mean_delta_e_squared.toFixed(4),'Missing raw validation');
      if(m.gridParent){
        check(get('neighbors').rows.length===m.constants,'Missing grid evidence for '+key);
        check(get('boundary').textContent.includes(m.gridParent),'Missing parent for '+key);
      }
      check(get('ranking').querySelector('tr.active').dataset.code===key,'Stale row');
      for(const [i,v] of Object.values(m.views).entries()){
        const sum=[...get('stages').rows].reduce((n,r)=>n+Number(r.cells[i+1].textContent),0);
        check(sum===v,'Incorrect stage costs for '+key);
      }
    }
    get('ranking').rows[0].cells[0].querySelector('button').click();
    for(const g of Object.keys(data.grades)){
      set('grade',g);
      for(const pair of get('pair').options){
        set('pair',pair.value);painted();
        const [train,score]=pair.value.split('-');
        const fit=read(data.models[get('model').value].grades[g][train]);
        const selected=get('errors').querySelector('tr.active');
        check(selected.cells[2].textContent===fit.validation[score].loss.toFixed(4),'Stale loss or grade');
        check(get('settings').rows.length===Object.keys(fit.settings).length,'Missing control');
      }
    }
    const id=data.models[get('model').value].grades[get('grade').value].uniform;
    const block=get(id),value=block.textContent;
    block.textContent='!';
    set('chart','holdout');
    check(get('interactive').hidden&&!get('status').hidden&&!get('preview').hidden,'Showing stale results');
    block.textContent=value;
    get('choices').querySelector('[data-model="f9-044"]').click();
    painted();
  });
  await page.setViewportSize(mobile.viewport);
  check(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Mobile overflow');
  await page.close();
  if(process.argv[2]){
    const combined=await load(process.argv[2],mobile);
    check(await combined.locator('#interactive').isVisible(),'Combined page did not load');
    const choices=combined.locator('#choices button:disabled');
    if(await choices.count()===3){
      check((await combined.locator('header p').textContent()).includes('No model passed every check'),'Missing reason');
      check(!(await combined.locator('#eligibility').textContent()).includes('Eligible'),'Recommended a failed model');
      await combined.locator('#choices button:enabled').click();
      check(await combined.locator('#model').inputValue()==='f9-044','Lost reference without eligible models');
    }else if(!process.env.F9_HTML&&!a02)throw Error('Expected empty recommendations fixture');
    await combined.evaluate(()=>window.scrollTo(0,0));
    if(a02){
      await combined.locator('a[href="#f9"]').click();
      const f9=combined.frameLocator('#f9Archive');
      await f9.locator('#interactive').waitFor({state:'visible'});
      check(await f9.locator('#transitionRows tr').count()===laws,'F9 slope study missing');
      check(await f9.locator('#panels polyline').count()===4,'F9 plots missing');
    }
    await combined.locator('a[href="#history"]').click();
    const archive=combined.frameLocator('#archive');
    await archive.locator('#explorer').waitFor({state:'visible'});
    check(await archive.locator('#ranking tr').count()>0,'Historical table missing');
    check(await archive.locator('#tonePlot polyline').count()===2,'Historical Tone plots missing');
    await combined.locator('a[href="#landmarks"]').click();
    check(await combined.locator('#interactive').isVisible(),'Cannot switch back');
    await combined.close();
  }
  if(errors.length)throw errors[0];
}finally{await browser.close();}
"""


class F9BrowserTest(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory(dir="/tmp") as directory:
            folder = Path(directory)
            config = folder / "fonts.conf"
            fonts = escape(str(Path(os.environ["BROWSER_FONTS"]).resolve()))
            config.write_text(f"<fontconfig><dir>{fonts}</dir><cachedir>{folder}</cachedir></fontconfig>")
            env = dict(os.environ, LD_LIBRARY_PATH=str(Path(os.environ["BROWSER_LIBS"]).resolve()),
                       FONTCONFIG_FILE=str(config), TMPDIR=directory, TMP=directory, TEMP=directory, HOME=directory)

            def test_pages(*pages, script=_CHECK):
                subprocess.run([env["NODE"], "--input-type=module", "-e", script, *(p.as_uri() for p in pages)],
                               env=env, timeout=120, check=True)

            if "B01_HTML" in env:
                test_pages(Path(env["B01_HTML"]).resolve(), script=_B01_CHECK)
            elif "F9_HTML" in env:
                test_pages(*(Path(env[k]).resolve() for k in ("F9_HTML", "F9_COMBINED")))
            else:
                for source, published in fixtures():
                    page = folder / "index.html"
                    combined = folder / "combined.html"
                    page.write_text(source, encoding="utf-8")
                    combined.write_text(published, encoding="utf-8")
                    test_pages(page, combined)
