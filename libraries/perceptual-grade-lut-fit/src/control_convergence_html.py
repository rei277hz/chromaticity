"""Offline inspection of timing, convergence and paired generalization errors."""
import json


def page(report):
    return _PAGE.replace("__DATA__", json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"))


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fit convergence · Perceptual Grade</title>
<style>
* {box-sizing:border-box}
body {margin:0 auto;max-width:1180px;padding:32px clamp(14px,3vw,48px);font:15px/1.55 system-ui;
background:#f3f5f7;color:#172638}
header,section {margin-bottom:22px;padding:24px;background:white;border:1px solid #dae0e6;border-radius:15px}
header {background:#13283c;color:#f2f8ff;border:none}
header p {color:#d0dfea;margin-bottom:0} small {letter-spacing:.12em;font-weight:600}
h1,h2 {font-weight:600;letter-spacing:-.03em;margin:0 0 8px;line-height:1.25}
h1 {font-size:clamp(24px,4vw,38px);margin-top:12px} h2 {font-size:22px}
p {max-width:90ch;margin:8px 0 16px;color:#4c5d70}
.scroll {overflow:auto} table {border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td {padding:8px;border-bottom:1px solid #e2e7ea;text-align:right}
th {font-size:13px;color:#47596a;font-weight:500;background:#f3f5f7}
th:first-child,td:first-child {text-align:left} .pass {color:#05745a} .fail {color:#b42e27}
.controls {display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}
label {font-size:13px;color:#42566c} select {display:block;color:#172638;font:14px system-ui;max-width:100%;
border:1px solid #c4cdd4;border-radius:6px;background:white;margin-top:3px;padding:6px}
svg {display:block;width:100%;font:13px system-ui;overflow:visible}
#legend {display:flex;flex-wrap:wrap;gap:24px;font-weight:600} #chart {min-width:540px}
details {margin-top:18px} summary {cursor:pointer;color:#2b485e}
</style></head><body>
<header><small>PERCEPTUAL GRADE / LUT FIT</small><h1 id="decision"></h1>
<p id="scope"></p></header>
<section><h2>Solver comparison</h2><p id="rule"></p>
<div class="scroll" id="timings"></div>
<p>Time sums the wall time of the individual solves, including curvature work. The elapsed time for a parallel build
depends on worker availability. The last column lists any failed requirements at the locked budget.</p>
<div class="scroll" id="quality"></div>
<p>Changes are relative to the 1,500-step reference on the same grade. Negative values indicate improvement.
Each design must pass on both splits. The budget is the earliest checkpoint that passes training for both designs.
A method that misses every training checkpoint is shown at its maximum budget.</p>
<h3>Stopping behavior</h3>
<div class="scroll" id="stops"></div>
<p>A start can stop because it reaches the budget, satisfies a convergence tolerance, or fails
to find a certified descent step. Only the second category demonstrates convergence by the solver’s criteria.
All three categories count toward the measured runtime.</p>
<details><summary>Gradient, curvature and compilation costs</summary><div class="scroll" id="costs"></div>
<p>Compilation includes the first warm call. The median is taken across workers with jobs and includes cache loads.
Backtracks count rejected full objective evaluations, including damping retries that evaluated a point.
Certificate refusals happen before evaluation.</p></details>
<details><summary>Compare training budgets</summary>
<p>Each row reselects winners across all starts and exact reset at the given step budget. Speedup uses the
1,500-step reference. Holdout scores are available only at each method’s locked budget.</p>
<div class="scroll" id="budgets"></div></details></section>
<section><h2>Convergence by grade</h2>
<div class="controls">
<label>Design<select id="design"></select></label><label>Grade<select id="grade"></select></label>
<label>Start<select id="start"></select></label>
<label>Horizontal axis<select id="x"><option value="iterations">Accepted steps</option>
<option value="seconds">Solver seconds</option><option value="evaluations">Full gradients</option></select></label>
<label>Vertical axis<select id="y"><option value="jax_loss">Training loss</option>
<option value="projected_gradient">Projected gradient ∞ norm</option></select></label>
</div><div id="legend"></div><div class="scroll"><svg id="chart" viewBox="0 0 950 330" role="img"
aria-label="Convergence by solver, logarithmic vertical axis"></svg></div>
<p>Dots mark the locked budgets. Each winning start is chosen by its training loss, with exact reset also eligible.
Lines continue to the measured limit so you can see how much longer runs improve.</p>
<div id="point" class="scroll"></div></section>
<section><h2>Locked winners</h2><p>These are the training winners for the selected design. Holdout values use the same settings.
Open grades compare scene-linear XYZ. The remaining grades include ACES 2.0 Rec.709.</p>
<div class="scroll" id="grades"></div></section>
<script type="application/json" id="data">__DATA__</script>
<script>
const get=id=>document.getElementById(id), data=JSON.parse(get('data').textContent);
const names={'reference':'Projected L-BFGS','scaled':'Scaled L-BFGS','gauss-newton':'Damped Gauss–Newton'};
const colors=['#384b64','#9c4596','#007864'];
const methods=Object.keys(data.selected), designs=Object.keys(data.designs), grades=Object.keys(data.modes);
const labels=['Rational · free transition','Smoothstep · fixed 60'];
const number=x=>x.toLocaleString('en-US',{maximumFractionDigits:2}), pct=x=>(x>0?'+':'')+x.toFixed(3)+'%';
const startLabel=i=>i==null?'Exact reset':(i<16?'Local ':'Wide ')+i;
const td=(ok,s)=>'<span class="'+(ok?'pass':'fail')+'">'+s+'</span>';
function table(id,headers,rows){
 get(id).innerHTML='<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map(row=>'<tr>'+row.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function options(id,rows){
 for(const [v,s] of rows)get(id).add(new Option(s,v));
}
const pick=data.choice, gate=data.gate;
get('decision').textContent=pick?names[pick.solver]+' qualifies at '+pick.max_iterations+' steps':'Neither candidate qualified';
get('scope').textContent=grades.length+' grades × '+designs.length+' designs × '+data.starts+' starts per method. Each gradient uses all '+
 number(data.training_rows)+' supported training colors. Only curvature uses the '+number(data.curvature_samples)+' sampled colors.';
get('rule').textContent='Require at least '+gate.speedup+'× faster execution, fewer accepted steps, finite fits and at most '+
 gate.mean_pct+'% mean and '+gate.worst_pct+'% worst-grade increases in photo-weighted squared modCAM16 ΔE.';
table('timings',['Method','Budget','Steps','Full gradients','Solver hours','Speedup','Decision'],methods.map(name=>{
 const r=data.selected[name], missed=Object.keys(r.checks||{}).filter(k=>!r.checks[k]);
 return [names[name],r.budget,number(r.iterations),number(r.evaluations),number(r.seconds/3600),r.speedup.toFixed(2)+'×',
 !r.checks?'Reference':td(!missed.length,missed.join(', ')||'Pass')];
}));
table('quality',['Method','Design','Training mean','Worst','Holdout mean','Worst'],methods.slice(1).flatMap(name=>
 designs.map((d,i)=>[names[name],labels[i],...['training','holdout'].flatMap(k=>{
 const q=data.selected[name][k][d];
 return [td(q.mean_pct<=gate.mean_pct+1e-12,pct(q.mean_pct)),td(q.worst_pct<=gate.worst_pct+1e-12,pct(q.worst_pct))];
 })])));
table('stops',['Method','Reached budget','Tolerance met','No descent step','Local stalls','Wide stalls'],
 methods.map(name=>{
   const budget=data.selected[name].budget;
   const runs=Object.values(data.actions[name]).flatMap(rows=>Object.values(rows).flatMap(a=>a.traces));
   const early=runs.filter(t=>t.final[data.columns.indexOf('iterations')]<budget);
   const stalls=early.filter(t=>t.termination==='no certified descent step accepted');
   const local=stalls.filter(t=>t.start<data.starts/2).length;
   return [names[name],runs.length-early.length,early.length-stalls.length,stalls.length,local,stalls.length-local];
 }));
table('budgets',['Method','Budget','Speedup','Full gradients','Rational mean','Worst','Smoothstep mean','Worst'],
 methods.flatMap(name=>data.curves[name].filter(row=>row.budget>0).map(row=>[
   names[name],row.budget+(row.budget===data.selected[name].budget?' ✓':''),row.speedup.toFixed(2)+'×',number(row.evaluations),
   ...designs.flatMap(d=>[pct(row.training[d].mean_pct),pct(row.training[d].worst_pct)])])));
table('costs',['Method','Compile s','Curvature calls','Curvature s','Damping retries','Backtracks','Certificate refusals','Nonfinite'],
 methods.map(name=>{
 const r=data.selected[name], times=Object.values(data.actions[name]).flatMap(rows=>
 Object.values(rows).flatMap(a=>a.timing.compilation_seconds)).sort((a,b)=>a-b);
 const mid=(times.length-1)/2;
 return [names[name],number((times[Math.floor(mid)]+times[Math.ceil(mid)])/2),
 ...['curvature_evaluations','curvature_seconds','damping_retries','backtracks','certificate_rejections','nonfinite_trials'].map(k=>number(r[k]))];
}));
options('design',designs.map((d,i)=>[d,labels[i]]));
options('grade',grades.map(g=>[g,g]));
options('start',[['best','Winning start'],...Array.from({length:data.starts},(_,i)=>[i,startLabel(i)])]);
get('legend').innerHTML=methods.map((n,i)=>'<span style="color:'+colors[i]+'">● '+names[n]+'</span>').join('');
function draw(){
 const d=get('design').value,g=get('grade').value,x=get('x').value,y=get('y').value,s=get('start').value;
 const series=methods.map(name=>{
   const r=data.selected[name], win=r.designs[d][g], index=s==='best'?win.start:+s;
   if(index===null)return {name,index,points:[],stop:'Exact reset'};
   const a=data.actions[name][d][g].traces[index];
   const point=row=>Object.fromEntries(data.columns.map((k,i)=>[k,row[i]]));
   const points=a.points.map(point), final=point(a.final);
   if(final.iterations>points.at(-1).iterations)points.push(final);
   const locked=final.iterations<r.budget||r.budget===data.limits[name]?final:points.find(p=>p.iterations===r.budget);
   return {name,index,points,locked,stop:final.iterations<r.budget?a.termination:'Budget'};
 });
 const values=series.flatMap(r=>r.points), xmax=Math.max(1,...values.map(p=>p[x]));
 const log=p=>Math.log10(Math.max(1e-12,p[y]));
 const lo=values.length?Math.floor(Math.min(...values.map(log))):0;
 const hi=Math.max(lo+1,...values.map(p=>Math.ceil(log(p))));
 const X=v=>84+844*v/xmax,Y=v=>282-255*(v-lo)/(hi-lo);
 let svg='';
 for(let i=0;i<=5;i++){
   let v=lo+(hi-lo)*i/5;
   svg+='<path stroke="#dce3e8" d="M84 '+Y(v)+'h844"/><text x="75" y="'+(Y(v)+4)+
   '" text-anchor="end">'+Math.pow(10,v).toPrecision(2)+'</text><text x="'+X(xmax*i/5)+
   '" y="307" text-anchor="middle">'+number(xmax*i/5)+'</text>';
 }
 series.forEach(({points,locked},i)=>{
   if(!points.length)return;
   svg+='<polyline stroke="'+colors[i]+'" stroke-width="2.5" fill="none" points="'+
   points.map(p=>X(p[x])+','+Y(log(p))).join(' ')+'"/><circle r="5" stroke="white" fill="'+colors[i]+
   '" cx="'+X(locked[x])+'" cy="'+Y(log(locked))+'"/>';
 });
 get('chart').innerHTML=svg;
 table('point',['Method','Start','Training loss','Gradient','Steps','Full gradients','Seconds','Stop'],series.map(({name,index,locked:p,stop})=>
   [names[name],startLabel(index),...(p?[p.jax_loss.toPrecision(6),p.projected_gradient.toPrecision(4),
   p.iterations,p.evaluations,number(p.seconds)]:[data.reset[g].toPrecision(6),'—','—','—','—']),stop]));
 table('grades',['Grade','Method','Start','Training','Change','Holdout','Change'],grades.flatMap(grade=>methods.map(name=>{
   const r=data.selected[name], w=r.designs[d][grade];
   return [grade,names[name],startLabel(w.start),w.loss.toPrecision(6),pct(r.training[d].grades[grade]),
     w.holdout.toPrecision(6),pct(r.holdout[d].grades[grade])];
 })));
}
for(const control of document.querySelectorAll('select'))control.onchange=draw;
draw();
</script></body></html>"""
