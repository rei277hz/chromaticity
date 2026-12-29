// Extend the shared offline photo and audit viewer with shadow-specific plots and decisions.
'use strict';
const shadowLaws={
  current:'The original control changes the tangent at Shadows.',
  off:'Diagnostic with Shadow Contrast removed. Input Shadows still moves the anchor.',
  adaptive:'The tangent adapts to the imbalance between the two adjacent intervals.',
  local:'Contrast is confined to a fitted region around the Shadows anchor.',
  detail:'Contrast pivots inside the interval from Shadows to Midtones.',
  split:'The two controls edit separate ranges below and above Shadows.',
  double:'Two independent contrast ranges sit between Shadows and Midtones.',
  brightness:'One slider changes contrast and the other shifts brightness at the same pivot.'
};
function decision(code){
  const m=models[code];
  const status=code===picks.reference?'Archived reference':code===picks.baseline?'Fresh baseline':
    m.law==='off'?'Diagnostic':m.reasons.length?'Rejected':'Eligible';
  return [status,...m.reasons.map(nice)].join(' · ');
}
function drawShadow(pair,key,steps,frames,start){
  const code=$('model').value,m=models[code];
  $('verdict').textContent=decision(code)+' · '+shadowLaws[m.law];
  const appearance=m.rows[0].cells[key]?.scope==='appearance';
  const derivative=!appearance&&key!=='merged_black_level';
  const extents=[pair[0],...steps.map(s=>({...frames[start.before],...frames[s.frame]}))];
  drawTone(pair,key,m,extents,derivative);
  for(const id of ['guidesPanel','compressionPanel']) $(id).hidden=derivative;
  if(!derivative){
    plot('guides',pair,[0,1]);
    drawCompression(pair);
  }
}
function drawTone(pair,key,m,extents,derivative){
  const black=key==='merged_black_level';
  for(const id of ['slopePanel','contrastPanel']) $(id).hidden=!derivative;
  $('toneOptions').hidden=black;
  if(black){
    const limit=Math.ceil(Math.max(...extents.flatMap(r=>r.black.map(a=>a.at(-1)))));
    $('axisTitle').textContent='Black Level';
    $('axisNote').textContent='Signed Jₐ before and after Black Level.';
    plot('tone',pair,[-limit,limit],'black');
  }else{
    const ev=$('ev').checked,zoom=$('zoom').checked,x=ev?3:0;
    const label=ev?'Input EV':'Input H–K';
    const extent=Math.max(...extents.flatMap(r=>[r.tone[x].at(-1),r.tone[x+1].at(-1)]));
    const axis=ev?[-16,zoom?0:Math.ceil(extent/4)*4]:[0,zoom?36:Math.ceil(extent/4)*4];
    const i=m.sliders.indexOf(key);
    const span=i<0?null:pair[1].spans[Number(ev)][m.law==='brightness'?0:i];
    $('axisTitle').textContent=ev?'Tone Curve · EV':'Tone Curve · H–K';
    $('axisNote').textContent=ev?'Input and output exposure on neutral rays before Black Level.':
      'Input and output H–K brightness before Black Level.';
    const draw=(id,y,ordinate=axis)=>plot(id,pair.map(row=>({[id]:[row.tone[x],row.tone[y]]})),axis,id,
      {label,span,ordinate,unity:id!=='tone'});
    draw('tone',x+1);
    if(derivative){
      for(const [id,index] of [['slope',2],['contrast',5]]){
        let peak=1;
        for(const {tone} of extents){
          for(const [j,h] of tone[x].entries()){
            if(h>=axis[0]&&h<=axis[1]) peak=Math.max(peak,tone[index][j]);
          }
        }
        draw(id,index,[0,Math.ceil(peak*2)/2]);
      }
    }
  }
}
function drawCompression(pair){
  plot('compression',pair,[0,1]);
  $('density').textContent='At 98% input saturation, Jₐ goes from '+number(pair[0].compression[2].at(-1),2)+' to '+number(pair[1].compression[2].at(-1),2)+'.';
}
globalThis.studyWidgets={
  titles:{best:'Lowest eligible error',ergonomic:'Ergonomic choice',simpler:'Single-slider choice',
          reference:'B06 archive',baseline:'B07 refit of B06'},
  label:'B06',
  draw:drawShadow,
  setup(){
    $('ev').onchange=drawFrames;
    $('strengthFloor').textContent=number(study.minimumStrength,4);
    const pick=picks.ergonomic??picks.best;
    if(!pick){
      $('decision').textContent='No redesign cleared all requirements. Previews include numerically valid near misses for inspection.';
      return;
    }
    const m=models[pick],s=m.shadow;
    $('decision').textContent=pick+' · '+s.exact+' exact and '+s.near+' total near-limit hits · '+pct(m.holdout)+' mean paired holdout error change vs B06.';
  },
  explain(key,m){
    if(!m.sliders.includes(key)) return;
    return key==='shadow_brightness'?'Increasing brightness lifts the selected range, leaving both ends fixed.':
      'Increase contrast to darken tones below the pivot and brighten tones above it within the shaded region.';
  },
  scores(row,m,code){
    const cell=add(row,'td');
    if(sweeps[code]){
      add(cell,'button','View').onclick=()=>{choose(code);$('preview').scrollIntoView()};
    }else cell.textContent='Unavailable';
    const s=m.shadow,counts=m.sliders.length?[s.exact,s.near,s.repeats]:['—','—','—'];
    for(const v of [pct(m.holdout),pct(m.validation),...counts,s.other_flags+' / '+m.pressure,m.controls.xyz+' / '+m.controls.aces,
                    m.reset?m.passed+'/18':'Reset failed',decision(code)]) add(row,'td',v);
  },
  order(names){
    const m=models[$('audit').value],s=m.shadow;
    const weight=k=>m.sliders.includes(k)?0:k===m.inputs?1:2;
    names.sort((a,b)=>weight(a)-weight(b));
    $('summary').textContent=m.sliders.length?
      'Across both starts · '+s.starts_exact+' exact, '+s.starts_near+' including near. Weakest median shadow response (H–K RMS) at reset / fitted · '+
      number(s.strength_reset)+' / '+number(s.strength)+'. Largest mean overlap with Input Shadows · '+pos(s.overlap)+'. '+
      (m.sliders.length===2?'Mean overlap between the two sliders · '+pos(s.mutual)+'.':''):shadowLaws.off;
  },
  filter(scope,key,cell){
    return scope==='shadow'?models[$('audit').value].sliders.includes(key):scope==='all'||(scope==='main')===main(cell);
  },
  inspect(el,record){
    if(!record.effective_travel) return;
    const [a,b]=record.effective_travel;
    add(el,'br');
    el.append('Remaining response ↓ '+pos(a)+' / ↑ '+pos(b)+' · endpoint separation '+number(record.strength)+' H–K RMS. ');
    if(!record.fitted) return;
    const m=models[$('audit').value];
    for(const key of [m.inputs,...m.sliders]){
      const p=record.fitted.pairs[key];
      if(p) el.append(nameOf(key)+' · overlap '+pos(p.overlap)+' / cancellation '+pos(p.cancellation)+'. ');
    }
  }
};
