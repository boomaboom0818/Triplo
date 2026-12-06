"""Render the independently verified research results as local review artifacts."""
import html
import json
from pathlib import Path


def fmt(v):return f'{v["bb100"]:+.2f} [{v["ci95"][0]:+.2f}, {v["ci95"][1]:+.2f}]'


def main():
    p=Path('runs/experiment');v=json.loads((p/'independent-verification.json').read_text())
    labels={'v10':'Exact v10 regulars','styled':'Styled regulars'}
    rows=[];plot=[]
    for kind,vals in v['weighted'].items():
        r=vals['v9_mix'];plot.append({'label':labels[kind],'short':'v10 copies' if kind=='v10' else 'Styled regs','gain':r['bb100'],'lower':r['ci95'][0],'upper':r['ci95'][1]})
        rows.append(f'<tr><td>{labels[kind]}</td><td>{fmt(r)}</td><td>{fmt(vals["historical_mix"])}</td><td>{fmt(vals["capped_v9_mix"])}</td></tr>')
    field_rows=[]
    for kind,fields in v['fields'].items():
        for name,f in fields.items():field_rows.append(f'<tr><td>{labels[kind]}</td><td>{html.escape(name)}</td><td>{f["delta"]["n"]:,}</td><td>{fmt(f["delta"])}</td><td>{f["changed_hands"]:,}</td></tr>')
    stress_rows=[f'<tr><td>{html.escape(name)}</td><td>{fmt(r["delta"])}</td><td>{r["changed"]:,}</td></tr>' for name,r in v['stress']['cases'].items()]
    gate=v['promotion_gate'];verdict='CLEARS THE FIXED PROMOTION GATE' if gate['eligible'] else 'DOES NOT CLEAR THE FIXED PROMOTION GATE'
    report=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Triplo v11 research results</title><style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1080px;margin:32px auto;padding:0 20px;color:#182432;background:#fafafa}}h1,h2{{line-height:1.25}}h2{{margin-top:2em}}table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #d8dfe7;vertical-align:top}}th{{background:#edf1f5}}code{{font-size:.9em}}.scroll{{overflow-x:auto}}a{{color:#1763a1}}</style></head><body>
<h1>Triplo v10 successor: independent confirmation</h1>
<p><strong>{verdict}</strong></p>
<p>{v['paired_deals']:,} fresh paired deals, plus {v['stress']['pairs']:,} separate stress pairs. {v['verified_shortcut_deals']:,} mandatory full-replay verification deals; {v['illegal']} illegal actions. Screening results and the discarded first attempt are excluded.</p>
<p>The selected candidate uses public postflop bet-size and repeated-aggression evidence to adjust ranges for explicitly bound non-fish opponents. The strength is fixed at 0.35. Hero's own public range and leaderboard-weak opponents' ranges are preserved. All original checkpoint, value-sizing, preflop and table-selection settings are retained.</p>
<h2>Incremental simulated profit</h2><p>Values are candidate minus v10 in BB/100, followed by 95% confidence intervals. Primary weighting: 0 / .178 / .447 / .375 across the four fish/regular table mixes. Historical weighting: .04 / .48 / .40 / .08.</p>
<div class="scroll"><table><thead><tr><th>Regular population</th><th>Primary mix</th><th>Historical mix</th><th>Primary, each outcome capped at ±50 BB</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>Per-field confirmation</h2><div class="scroll"><table><thead><tr><th>Regular population</th><th>Field</th><th>Paired deals</th><th>Difference BB/100 [95% CI]</th><th>Changed hero trails</th></tr></thead><tbody>{''.join(field_rows)}</tbody></table></div>
<h2>Separate sensitivity checks</h2><p>Regular opponents add public two-pot bets with value-heavy or bluff-containing ranges. Deep cases start hero and regulars at 1,500 BB. These results are not pooled with primary confirmation.</p><div class="scroll"><table><thead><tr><th>Case</th><th>Difference BB/100 [95% CI]</th><th>Changed hero trails</th></tr></thead><tbody>{''.join(stress_rows)}</tbody></table></div>
<h2>Promotion gate</h2><pre>{html.escape(json.dumps(gate,indent=2))}</pre>
<p>The fixed bar requires at least +2 BB/100 at the primary weights in both regular populations, with each lower confidence bound above zero, no clear material field or stress regression, zero illegal actions, and successful replay checks. An uncertain or negative result is not promoted.</p>
<h2>Other priorities</h2><ul><li>The existing heads-up guard has been enabled in the live Linux launcher after a failing launcher regression was corrected. It repairs unanswered two-player turns.</li><li>Selective four-bet continuation, extra semi-bluffing, a multiway raise cap, and preserving some river value bets did not show a sufficiently convincing screen gain.</li><li>The evidence-gated steal candidate had no qualifying joint-fold opportunities in the representative screen. Its benefit against particular real lineups is not established.</li><li>A public-only real-name profile refresh had no clear predictive improvement on its chronological holdout and has not replaced the live book.</li></ul>
<h2>Integrity and practical limits</h2><p>All raw shard source hashes, contiguous seed ranges and return moments were independently checked. The strategy uses no hidden opponent cards. The disabled production flag exactly reproduced original wire actions in {v['wire']['captured_decisions']} captured decisions; all candidate wire actions were legal.</p>
<p>The simulated baseline is the exact v10 policy configuration with the frozen simulation style-profile book and fold-price calibration. Simulated opponent profiles and behavior are proxies for real players. These are simulated incremental gains, not measured incremental live profit, and the table weighting is historical rather than a new estimate of the current field.</p>
<p>The first attempt was discarded after a mandatory replay found unintended tilting of hero's unbound range in the river solver. The scope regression was fixed and tested before the whole screen was repeated. These confirmation and stress seed blocks are new and were not used for that fix.</p>
<p><a href="independent-verification.json">Independent calculations and raw shard hashes</a> · <a href="study-protocol.json">Fixed protocol</a> · <a href="screen-v2/summary.json">Valid screen</a> · <a href="live-profile-refresh/report.json">Chronological real-name profile check</a> · <a href="wire-replay.json">Captured-decision adapter replay</a></p>
</body></html>'''
    (p/'final-report.html').write_text(report)
    chart='''<section id="v11-confirmed-gain"><h3>Tested gain over v10</h3><div id="v11-gain-chart" style="height:250px" role="img" aria-label="Candidate profit differences with 95 percent confidence intervals"></div><p>BB/100 · paired differences · 95% confidence intervals</p></section>
<script type="application/json" id="v11-gain-data">DATA</script>
<script>
const rows=JSON.parse(document.getElementById('v11-gain-data').textContent),el=document.getElementById('v11-gain-chart');
function draw(){const w=el.clientWidth,h=250,l=w<500?105:165,r=25,t=25,b=40,lo=Math.min(0,...rows.map(d=>d.lower)),hi=Math.max(2,...rows.map(d=>d.upper)),pad=(hi-lo)*.12,min=lo-pad,max=hi+pad,x=v=>l+(v-min)/(max-min)*(w-l-r);let s='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" role="img"><title>Tested gain over v10, BB per 100 hands</title>';for(let i=0;i<5;i++){const v=min+(max-min)*i/4,xx=x(v);s+='<line x1="'+xx+'" x2="'+xx+'" y1="'+t+'" y2="'+(h-b)+'" stroke="var(--border)"/><text x="'+xx+'" y="'+(h-15)+'" text-anchor="middle" fill="var(--foreground)" font-size="12">'+v.toFixed(1)+'</text>';}s+='<line x1="'+x(0)+'" x2="'+x(0)+'" y1="'+t+'" y2="'+(h-b)+'" stroke="var(--foreground)"/>';rows.forEach((d,i)=>{const y=65+i*85;s+='<text x="'+(l-10)+'" y="'+(y+4)+'" text-anchor="end" fill="var(--foreground)" font-size="12">'+(w<500?d.short:d.label)+'</text><line x1="'+x(d.lower)+'" x2="'+x(d.upper)+'" y1="'+y+'" y2="'+y+'" stroke="var(--chart-1,var(--primary))" stroke-width="3"/><circle cx="'+x(d.gain)+'" cy="'+y+'" r="5" fill="var(--chart-1,var(--primary))"><title>'+d.gain.toFixed(2)+' ['+d.lower.toFixed(2)+', '+d.upper.toFixed(2)+'] BB/100</title></circle><text x="'+x(d.gain)+'" y="'+(y+25)+'" text-anchor="middle" fill="var(--foreground)" font-size="12">'+(d.gain>=0?'+':'')+d.gain.toFixed(2)+'</text>';});el.innerHTML=s+'</svg>';}draw();new ResizeObserver(draw).observe(el);
</script>'''.replace('DATA',json.dumps(plot))
    (p/'comparison-chart.html').write_text(chart)
    print('Wrote final-report.html and comparison-chart.html from independently verified data.')


if __name__=='__main__':main()
