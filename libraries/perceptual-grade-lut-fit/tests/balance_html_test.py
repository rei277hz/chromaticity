"""Offline behavior of the one-pass Toning explorer with fixtures and frozen reports."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape

from color_tools.perceptual_grade_lut_fit import balance_html, balance_snapshot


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


def fixture_curves():
    curves = {}
    for key in ("f9-044", "shared"):
        curves[key] = {}
        for g, grade in enumerate(("ev0-rgc-5219", "ev0-2383fix")):
            curves[key][grade] = {}
            for i, training in enumerate(("photo", "uniform")):
                shadow = 15. + i + 2 * g + (key == "shared")
                peak = 180. if key == "shared" else 200.
                curves[key][grade][training] = {
                    "points": [[0., 0., None, None], [1., 1., -16., -16.], [20., shadow, -6., -7.],
                               [50., 45., -3., -3.5], [100., 100., 0., 0.], [peak, 175., 2., 1.]],
                    "knots": [[0., 0., 0.], [20., shadow, shadow - (key == "shared")], [50., 45., 45.],
                              [100., 100., 100.], [peak, 175., 175.]],
                    "unit": ["raw-curve-trial"],
                }
    return curves


_CHECK = r"""
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const {chromium}=await import(pathToFileURL(resolve(process.env.NPM,'node_modules/playwright-core/index.mjs')).href);
const browser=await chromium.launch({executablePath:resolve(process.env.BROWSER,'chrome'),
  args:['--no-sandbox','--disable-dev-shm-usage','--disable-webgpu','--disable-gpu']});

// Check the pixels in a real screenshot. A polyline in a hidden or collapsed
// SVG would still satisfy DOM-only checks.
async function painted(page,selector,tone=false){
  const plot=page.locator(selector);
  const rect=await plot.boundingBox();
  if(!rect||rect.width<160||rect.height<60)throw Error('Collapsed plot '+selector);
  const png=await plot.screenshot({timeout:5000});
  const colors=await page.evaluate(async data=>{
    const image=new Image();
    image.src='data:image/png;base64,'+data;
    await image.decode();
    const canvas=document.createElement('canvas');
    canvas.width=image.width;
    canvas.height=image.height;
    const ctx=canvas.getContext('2d');
    ctx.drawImage(image,0,0);
    const pixels=ctx.getImageData(0,0,image.width,image.height).data;
    let green=0,orange=0;
    for(let i=0;i<pixels.length;i+=4){
      if(pixels[i+1]-pixels[i]>40)green++;
      if(pixels[i]-pixels[i+1]>40)orange++;
    }
    return {green,orange};
  },png.toString('base64'));
  if(colors.green<12||(tone&&colors.orange<12))throw Error('Unpainted plot '+selector);
}

async function startup(){
  const mobile={offline:true,viewport:{width:375,height:812},isMobile:true,hasTouch:true,deviceScaleFactor:2};
  const staticView=await browser.newPage({...mobile,javaScriptEnabled:false});
  await staticView.goto(process.argv[1]);
  if(!await staticView.locator('#preview').isVisible()||await staticView.locator('#explorer').isVisible()||
     await staticView.locator('#preview .previewPicks > div').count()!==4||
     await staticView.locator('#preview .landmarks tbody tr').count()!==5||
     await staticView.locator('#preview section:last-child tbody tr').count()<2||
     await staticView.locator('#preview :is(button,select,input,[id])').count())throw Error('Incomplete static view');
  await painted(staticView,'#preview section:first-child svg',true);
  await painted(staticView,'#preview section:last-child svg');
  await staticView.close();

  // Stop the HTML stream before any data arrives, then resume in the same document.
  const source=readFileSync(new URL(process.argv[1]),'utf8');
  const split=source.indexOf('<script id="study"');
  if(split<0||split>128*1024)throw Error('Initial comparison should precede the study payload');
  const slow=await browser.newPage(mobile);
  await slow.evaluate(first=>{
    document.open();
    window.ResizeObserver=undefined;
    Array.prototype.at=undefined;
    String.prototype.replaceAll=undefined;
    Object.defineProperty(window,'name',{value:'reader',configurable:false});
    // Some browser scripts inspect every item appended to the DOM as a node.
    const append=Element.prototype.append;
    Element.prototype.append=function(...items){
      for(const element of items)element.nodeName.toLowerCase();
      return append.apply(this,items);
    };
    document.write(first);
  },source.slice(0,split));
  if(!await slow.locator('#preview').isVisible()||await slow.locator('#preview polyline').count()!==4||
    await slow.locator('#explorer').isVisible())throw Error('Missing preview before download completes');
  await slow.evaluate(rest=>{document.write(rest);document.close()},source.slice(split));
  if(!await slow.locator('#explorer').isVisible()||await slow.locator('#preview').isVisible()||
     await slow.locator('#loading').isVisible())throw Error(await slow.locator('#loading').textContent());
  if(await slow.locator('#toneError').isVisible())throw Error(await slow.locator('#toneError').textContent());
  for(const family of ['exact','integrated']){
    const note=await slow.locator('#'+family+'Note').textContent();
    if(!note.includes('Worst holdout'))throw Error(note);
  }
  await painted(slow,'#tonePlot',true);
  await painted(slow,'#plot');
  await slow.selectOption('#exactFit','f9-044');
  const referenceNote=await slow.locator('#exactNote').textContent();
  if(await slow.locator('#toneError').isVisible()||await slow.locator('#toneKnots tr').count()!==5||
     !referenceNote.includes('Worst holdout'))
    throw Error('Tone comparison failed when switching to the reference');
  await slow.evaluate(()=>{
    const note=document.getElementById('integratedNote');
    note.append=()=>{throw Error('Label insertion failed')};
  });
  await slow.selectOption('#toneAxes','ev');
  if(!(await slow.locator('#integratedNote').textContent()).includes('Label insertion failed')||
     await slow.locator('#toneError').isVisible()||await slow.locator('#toneKnots tr').count()!==5)
    throw Error('Holdout label failure affected the Tone comparison');
  await painted(slow,'#tonePlot',true);
  await slow.close();

  const bad=await browser.newPage({offline:true});
  await bad.setContent(source.replace('id="study" type="application/json">','id="study" type="application/json">!'));
  if(!await bad.locator('#preview').isVisible()||await bad.locator('#explorer').isVisible()||
     !(await bad.locator('#loading').textContent()).includes('study index'))throw Error('Missing startup error');
  await bad.close();
}
try {
  await startup();
  const page=await browser.newPage({offline:true});
  const errors=[];
  page.on('pageerror',error=>errors.push(error));
  await page.goto(process.argv[1]);
  await painted(page,'#tonePlot',true);
  await painted(page,'#plot');
  await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const read=id=>JSON.parse(get(id).textContent);
    const index=read('study'),grade=get('grade').value;
    if([...document.querySelectorAll('script[type="application/json"]')].some(block=>block.textContent.length>256*1024))
      throw Error('Oversized inline data block');
    const active=read(index.models[get('ranking').querySelector('.active').dataset.code]);
    const tone=get(index.responses[get('exactFit').value][grade].uniform);
    const warp=get(active.grades[grade].photo.curves);
    const set=value=>{get('pair').value=value;get('pair').dispatchEvent(new Event('change'))};
    const corrupt=node=>{const saved=node.textContent;node.textContent='!';return ()=>node.textContent=saved};
    const restoreTone=corrupt(tone);
    set('photo-photo');
    if(!get('toneError').hidden)throw Error('Parsed unselected curve');
    set('uniform-uniform');
    if(get('toneError').hidden||get('tonePlot').children.length||
       get('plot').querySelectorAll('polyline').length!==2)throw Error('Tone failure affected Warp');
    restoreTone();
    const restoreWarp=corrupt(warp);
    set('photo-photo');
    if(!get('toneError').hidden||get('warpError').hidden||get('plot').children.length||
       get('tonePlot').querySelectorAll('polyline').length!==2)throw Error('Warp failure affected Tone');
    restoreWarp();
    set('photo-photo');
    if(!get('warpError').hidden||get('plot').querySelectorAll('polyline').length!==2)
      throw Error('Chart did not recover');
  });
  await page.evaluate(()=>{
    const get=id=>document.getElementById(id);
    const set=(id,value)=>{get(id).value=value;get(id).dispatchEvent(new Event('change'))};
    const read=id=>JSON.parse(get(id).textContent);
    const d=read('study');
    for(const key of Object.keys(d.models))d.models[key]=read(d.models[key]);
    const response=(key,g,w)=>read(d.responses[key][g][w]);
    const check=(ok,text)=>{if(!ok)throw Error(text)};
    const active=()=>get('ranking').querySelector('.active').dataset.code;
    check(active()===(d.recommendations.balanced||d.reference),'Wrong initial choice');
    const selectors=['exactFit','integratedFit'];
    const keys=()=>selectors.map(id=>get(id).value);
    const paths=()=>[...get('tonePlot').querySelectorAll('polyline')].map(p=>p.getAttribute('points'));
    const groups=Object.keys(d.responses);
    check(groups.length===new Set(Object.values(d.models).map(m=>m.design.fit_key)).size,'Duplicate Tone shapes');
    check(groups.length===selectors.reduce((n,id)=>n+get(id).options.length,0),'Missing fit selectors');
    const original=Object.values(d.models).filter(m=>m.design.implementation==='inverse-table')
      .sort((a,b)=>a.quality.holdout.joint-b.quality.holdout.joint)[0];
    check(keys()[0]===d.models[d.families.exact.balanced].design.fit_key&&keys()[1]===original.design.fit_key,
      'Wrong default comparison');
    const initial=paths();
    check(initial.length===2&&initial[0]!==initial[1],'Missing distinct Tone curves');
    check(get('tonePlot').querySelectorAll('.landmark').length===10,'Missing Tone landmarks');
    const cursor=get('toneCursor');
    const move=value=>{cursor.value=value;cursor.dispatchEvent(new Event('input'))};
    move(0);
    check(get('exactValue').value==='0.00'&&get('integratedValue').value==='0.00','Wrong black');
    move(cursor.max);
    const peaks=keys().map(key=>response(key,get('grade').value,'photo').knots.at(-1));
    for(const [i,id] of ['exactValue','integratedValue'].entries()){
      check(get(id).value===(peaks[i][0]<peaks[1-i][0]?'—':peaks[i][1].toFixed(2)),'Tone peak or extrapolation');
    }
    set('toneRange','white');
    check(get('tonePlot').querySelectorAll('.landmark').length===8,'Through white range');
    check(get('exactValue').value==='100.00','White handling');
    set('toneAxes','ev');
    check(get('toneInput').value==='0.00 EV','Wrong reference white');
    move(0);
    check(get('toneInput').value==='-16.00 EV','Black must stay off logarithmic axis');
    check(get('tonePlot').querySelectorAll('.landmark').length===6,'EV markers');
    set('toneRange','full');
    set('toneAxes','j');
    set('part','validation');
    set('pair','photo-uniform');
    check(paths().every((p,i)=>p===initial[i]),'Scoring weights changed a fit');
    set('errorPair','uniform-uniform');
    check(get('pair').value==='uniform-uniform'&&paths().every((p,i)=>p!==initial[i]),
      'Training weights did not change the fit');
    set('pair','photo-photo');
    set('part','holdout');
    if(!d.models.lean){
      check(groups.length===24&&Object.keys(d.grades).length===9,'Missing study fits');
      const rows=Object.values(d.models).filter(m=>m.design.tone_family==='integrated');
      const smallest=Math.min(...rows.map(m=>m.quality.holdout.worst));
      check(get('familyNote').textContent.includes('12 of 12')&&
        get('familyNote').textContent.includes(smallest.toFixed(2)+'%'),'Missing family eligibility explanation');
      for(const key of groups)for(const grade of Object.keys(d.grades))for(const weight of ['photo','uniform']){
        const {knots,points}=response(key,grade,weight);
        check(knots.length===5&&knots.every(([x,y])=>points.some(p=>p[0]===x&&p[1]===y)),'Lost Tone landmark');
        check(points.slice(1).every((p,i)=>p.every(Number.isFinite)&&p[0]>points[i][0]&&p[1]>points[i][1]),
          'Invalid Tone samples');
      }
      set('curve','Hue rate');
      const at=angle=>{
        get('cursor').value=angle;
        get('cursor').dispatchEvent(new Event('input'));
        return get('value').value;
      };
      check(get('rateGuide')&&!get('rateNote').hidden,'Missing Hue rate guide');
      const rates=read(d.models[active()].grades[get('grade').value].photo.curves)['Hue rate'];
      const sides=[rates[29],rates[31]].map(v=>v.toFixed(4)).join(' → ');
      check(at(30).startsWith(sides)&&!at(29).includes('→'),'Averaged rate at Red');
      check(at(0)===at(360)&&at(0).includes('→'),'Wrong one-sided rates at wrap');
      // The axes span both models. A different peak can rescale the unchanged
      // curve on screen, so compare the fitted values in model coordinates.
      const inputs=i=>[...get('toneKnots').rows].map(row=>row.cells[1+3*i].textContent).join();
      const exactInputs=inputs(0),integratedInputs=inputs(1);
      const other=get('integratedFit').options[1].value;
      set('integratedFit',other);
      check(inputs(0)===exactInputs&&inputs(1)!==integratedInputs&&paths()[1]!==initial[1],'Independent integrated selector');
      set('integratedFit',original.design.fit_key);
      const worst=original.quality.holdout;
      check(get('gradeLimit').textContent.includes(worst.worst.toFixed(2)+'%')&&
        get('gradeLimit').textContent.includes('Direct 2383'),'Missing failing grades');
      get('gradeLimit').querySelector('button').click();
      check(get('grade').value===worst.worst_grade&&get('pair').value===worst.weight+'-'+worst.weight,'Wrong failed grade');
      const before=paths();
      get('peer').click();
      check(paths().every((p,i)=>p===before[i]),'Different curves for paired and inverse lookup');
      const peerInputs=inputs(1);
      set('exactFit',d.reference);
      check(inputs(1)===peerInputs&&get('integratedFit').value===original.design.fit_key,'Independent exact selector');
      set('warpGrade','ev0-rgc-5219');
      check(get('grade').value==='ev0-rgc-5219','Warp grade out of sync');
      get('integratedNote').querySelector('button').click();
      check(get('grade').value===worst.worst_grade&&get('warpGrade').value===worst.worst_grade,'Wrong worst Tone grade');
    }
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
      check(get(design.tone_family+'Fit').value===design.fit_key,'Fit out of sync with ranking');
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
        keys().forEach((key,i)=>{
          const rows=get('toneKnots').rows;
          const curve=response(key,grade,train);
          check(curve.knots.every(([x,y,t],j)=>[x,t,y].every((v,l)=>
            rows[j].cells[1+3*i+l].textContent===v.toFixed(2))),'Stale Tone landmarks');
        });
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
  await page.selectOption('#toneAxes','ev');
  if(await page.evaluate(()=>{
    const table=document.querySelector('#toneLayout .scroll');
    return table.scrollWidth>table.clientWidth;
  })) throw Error('Mobile Tone table overflow');
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)) throw Error('Horizontal page overflow');
  if(errors.length) throw errors[0];
} finally {
  await browser.close();
}
"""


class BalanceHtmlTest(unittest.TestCase):
    def test_isolated_payload(self):
        data = fixture()
        page = balance_html.html(data, fixture_curves())
        for excluded in ("raw-trial", "raw-start", "raw-curve-trial", "<b>Unsafe"):
            self.assertNotIn(excluded, page)

        def read(key):
            raw = page.split(f'id="{key}" type="application/json">', 1)[1].split("</script>", 1)[0]
            return json.loads(raw)

        index = read("study")
        model = read(index["models"]["f9-044"])
        self.assertIn("</script><b>Unsafe</b>", model["grades"]["ev0-rgc-5219"]["photo"]["settings"])
        self.assertEqual(set(index["responses"]), {"f9-044", "shared"})
        data["targets"]["ev0-2383fix"]["orders"]["lean"]["photo"]["curves"]["Hue rate"][0][1] = 45.
        with self.assertRaisesRegex(ValueError, "Hue axis"):
            balance_html.html(data, fixture_curves())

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
                source = balance_html.html(fixture(), fixture_curves())
                snapshot = balance_snapshot.render(source, node=env["NODE"], npm=env["NPM"], browser=env["BROWSER"],
                                                   libs=env["BROWSER_LIBS"], fonts=env["BROWSER_FONTS"])
                page.write_text(snapshot, encoding="utf-8")
            subprocess.run([os.environ["NODE"], "--input-type=module", "-e", _CHECK, page.as_uri()],
                           env=env, timeout=90, check=True)
