// Add the B08 designs and moving saturation landmarks to the shared offline viewer.
'use strict';
const shadowWidgets=globalThis.studyWidgets;
const heightLabel=x=>x<1&&x>.999995?'>99.999%':(100*x).toFixed(3)+'%';
function verdict(code){
  const m=models[code];
  const status=code===picks.reference?'Matched B07 reference':m.reasons.length?'Rejected':'Eligible';
  return [status,...m.reasons.map(nice)].join(' · ');
}
function modelNote(m){
  const ends={legacy:'Both ends fitted freely',peak:'Highlights reach full strength at the peak',
    plateau:'A highlight plateau follows the last bend'};
  const laws=m.odds.map(odds=>odds?'odds':'quadratic');
  return [ends[m.ending],m.centered?'centered upper bend':'fitted upper bend',
    'shadow / highlight maps '+laws.join(' / '),
    m.region.length===3?'adjustable crossover':'fixed crossover',
    'shadow pivot '+pos(m.geometry[0]),(m.fullSpan?'fixed':'fitted')+' width '+pos(m.geometry[1]),
    'β '+number(m.beta)].join(' · ');
}
function drawRegional(pair,key,steps,frames,start){
  const code=$('model').value,m=models[code];
  $('verdict').textContent=verdict(code);
  $('modelNote').textContent=modelNote(m);
  const extents=[pair[0],...steps.map(s=>({...frames[start.before],...frames[s.frame]}))];
  const {levels}=pair[1],ordinate=[$('high').checked ? .75 : 0,1];
  const peak=frame=>Math.max(...frame.curvature.slice(1).flat());
  // Keep the horizontal scale fixed throughout each sweep, including the comparison model.
  const limit=5*Math.max(1,Math.ceil(Math.max(...extents.map(peak))/5));
  plot('guides',pair,[0,1],'guides',{ordinate,levels});
  plot('curvature',pair,[0,limit],'curvature',{vertical:true,ordinate,levels,label:'Curvature'});
  $('readout').textContent='Selected edit · crossover '+heightLabel(levels[2])+
    ' · upper bend '+heightLabel(levels[3])+' · high endpoint '+heightLabel(levels[4])+
    ' · last interval '+heightLabel(levels[4]-levels[3]);
  $('curvatureNote').textContent='Sampled peak over the full axis · '+number(peak(pair[0]),2)+
    ' before, '+number(peak(pair[1]),2)+' after.';
  drawCompression(pair);
  drawTone(pair,key,m,extents,key!=='merged_black_level');
}
globalThis.studyWidgets={
  titles:{best:'Lowest eligible error',ergonomic:'Ergonomic choice',simpler:'Simpler choice',
          reference:'Matched B07'},
  label:'B07',boundaryLabel:'B07',preferredControl:'highlight_color',labels:{tonal_crossover:'Tonal Crossover'},
  draw:drawRegional,
  setup(){
    $('ev').onchange=$('high').onchange=drawFrames;
    const starts=models[study.order[0]].rows[0].starts.length;
    for(let i=2;i<starts;i++) option('trial',String(i),'Start '+i);
    const pick=picks.ergonomic??picks.best;
    if(!pick){
      $('decision').textContent='No redesign passed every check. Numerically valid alternatives remain available for inspection.';
      return;
    }
    const m=models[pick],r=m.regional;
    $('decision').textContent=pick+' · '+pct(m.holdout)+' holdout vs B07 · '+
      r.exact+' exact and '+r.near+' total near-limit regional settings.';
  },
  explain(key,m){
    if(key==='tonal_crossover') return 'Move right to extend the shadows upward and shorten the highlight fade. Both bends follow. At reset both saturation controls are neutral, so only the guide marks move.';
    const index=m.region.indexOf(key);
    if(index<0) return shadowWidgets.explain(key,m);
    const law=m.odds[index]?'Values are stops of saturation odds.':'Values set the quadratic gain coefficient.';
    return (index?'Adjust saturation above the crossover. Watch the final turn near the high endpoint. ':
      'Adjust saturation below the crossover. Watch the separation of dark colors. ')+law;
  },
  scores(row,m,code){
    const cell=add(row,'td');
    if(sweeps[code]){
      add(cell,'button','View').onclick=()=>{choose(code);$('preview').scrollIntoView()};
    }else cell.textContent='Unavailable';
    const counts=r=>r.exact+' / '+r.near;
    for(const v of [pct(m.holdout),pct(m.validation),counts(m.regional),counts(m.shadow),m.pressure,
                    m.controls.xyz+' / '+m.controls.aces,m.reset?m.passed+'/18':'Reset failed',verdict(code)]) add(row,'td',v);
    const geometry=add($('geometry'),'tr');
    geometry.dataset.code=code;
    for(const v of [code,m.constants,...m.levels.map(heightLabel),heightLabel(m.levels[4]-m.levels[3]),
                    number(m.headroom,2)+' EV',number(m.peak),number(m.standard)]) add(geometry,'td',v);
    if(m.standard>20) geometry.lastChild.classList.add('warm');
  },
  order(names){
    const code=$('audit').value,m=models[code],r=m.regional;
    const weight=k=>m.region.includes(k)?0:m.sliders.includes(k)?1:k===m.inputs?2:3;
    names.sort((a,b)=>weight(a)-weight(b));
    const overlap=r.crossover_overlap==null?'—':pos(r.crossover_overlap);
    $('summary').textContent='Selected regional settings · '+r.nominal_near+' near by position, '+
      r.effective_near+' by response, '+r.near+' by either. '+r.old_limit+' reached the B07 midpoint displacement. '+
      'Across all starts · '+r.starts_exact+' exact, '+r.starts_near+' including near, '+r.repeats+
      ' repeated at the same end.'+(m.region.length===3?' Crossover active on '+r.crossover_active+
      '/18 fits · median guide RMS '+number(r.crossover_strength,4)+' · mean overlap '+overlap+'.':'');
    for(const row of $('geometry').rows) row.classList.toggle('selected',row.dataset.code===code);
  },
  filter(scope,key,cell){
    return scope==='regional'?models[$('audit').value].region.includes(key):shadowWidgets.filter(scope,key,cell);
  },
  inspect(el,record){
    if(record.scope!=='appearance') return shadowWidgets.inspect(el,record);
    if(!record.effective_travel) return;
    add(el,'br');
    if(record.status==='inactive'){
      el.append('The crossover has no effect while both regional controls are neutral.');
      return;
    }
    const [a,b]=record.effective_travel;
    el.append('Remaining response ↓ '+pos(a)+' / ↑ '+pos(b)+' · guide RMS '+number(record.strength,4)+'. ');
    if(record.midpoint!=null) el.append('Shift at 50% saturation · '+pct(100*record.midpoint)+' of the full axis.');
  }
};
