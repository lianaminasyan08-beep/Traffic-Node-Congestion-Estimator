const $=id=>document.getElementById(id);
const safe=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const formatClock=s=>new Date(s*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'});
const pct=v=>Math.max(0,Math.min(100,Number(v)||0));let toastTimeout;
function toast(message){const e=$('toast');e.textContent=message;e.classList.add('show');clearTimeout(toastTimeout);toastTimeout=setTimeout(()=>e.classList.remove('show'),2800)}
function render(data){
 $('nodeId').textContent=data.node_id||'Unknown';$('modeLabel').textContent=data.mode||'Starting';
 const online=data.status==='running';$('systemLive').innerHTML=online?'<i></i> LOCAL NODE ONLINE':'<i></i> NODE OFFLINE';
 $('systemStatus').textContent=online?'Local video analysis running':data.error||'Starting video analysis…';
 const c=data.congestion||{},state=c.state||'Unknown',score=pct(c.score);
 $('state').textContent=state;$('state').className='state '+state.toLowerCase();
 $('score').textContent=state==='Unknown'?'—':score.toFixed(1)+'%';$('scoreNote').textContent=state==='Gridlocked'?'Severe congestion on busiest approach':state==='Impeded'?'Traffic building up':state==='Fluid'?'Road conditions flowing':'Waiting for measurements';
 $('meterFill').style.width=score+'%';$('meterFill').style.background=state==='Gridlocked'?'var(--danger)':state==='Impeded'?'var(--amber)':'var(--green)';
 $('reason').textContent=(c.reasons||[]).join(' · ')||'Collecting observations…';
 const t=data.traffic||{},lanes=t.lanes||{},process=data.processing||{},d=t.direction_counts||{},scores=c.direction_scores||{};
 $('vehicles').textContent=t.vehicle_count??'—';$('occupancy').textContent=Number(t.average_occupancy||0).toFixed(1)+'%';$('inference').textContent=process.inference_ms===undefined?'—':Number(process.inference_ms).toFixed(1)+' ms';
 $('processing').textContent=process.frame_processing_ms===undefined?'—':Number(process.frame_processing_ms).toFixed(1)+' ms';$('frameLabel').textContent='Frame '+(process.frame_number??'—')+' · '+(process.fps??0)+' fps';
 $('performanceNote').textContent=process.p95_ms!==undefined?'Rolling p95 '+process.p95_ms.toFixed(1)+' ms · '+(process.p95_ms<100?'under target':'above target')+' ('+(process.samples||0)+' frames)':'Target: p95 <100 ms';
 const s=data.signal||{};$('signalPhase').textContent=String(s.phase||'—').replaceAll('_',' ');$('signalReason').textContent=s.reason||'Waiting for traffic data.';$('greenSeconds').textContent=s.green_seconds??'—';
 const cycle=data.virtual_signal||{};$('virtualSignal').textContent=cycle.phase?'Virtual cycle: '+cycle.phase.replaceAll('_',' ')+' · '+(cycle.lane||'all approaches')+' · '+cycle.remaining_seconds+' s left':'Waiting for virtual signal cycle.';
 for(const name of ['ascending','descending']){$(name+'Count').textContent=d[name]??'—';const value=pct(scores[name]);$(name+'Bar').style.width=value+'%';$(name+'Text').textContent=value.toFixed(1)+'% congestion · '+(c.direction_states?.[name]||'Waiting');}
 const roles=t.role_counts||{};for(const role of ['private','public','emergency'])$(role+'Count').textContent=roles[role]??'—';
 const laneScores=c.context?.lane_scores||{},details=c.context?.lane_details||{};
 $('lanes').innerHTML=Object.entries(lanes).map(([name,l])=>{const occ=pct(l.occupancy),score=pct(laneScores[name]),p=details[name]||{},slow=l.slow_fraction===null?'motion pending':Math.round(100*(l.slow_fraction||0))+'% slow';const color=score>=70?'var(--danger)':score>=35?'var(--amber)':'var(--green)';return '<div class="lane-row"><div class="lane-top"><b>'+safe(name.replaceAll('_',' ').toUpperCase())+' · '+safe(l.direction)+'</b><span style="color:'+color+'">'+score.toFixed(1)+'% · '+safe(p.state||'')+'</span></div><div class="lane-track"><i style="width:'+score+'%;background:'+color+'"></i></div><div class="lane-sub">'+Number(l.vehicle_count||0)+' vehicles · '+occ.toFixed(1)+'% pixel occupancy · '+slow+' · capacity '+safe(l.capacity)+'</div></div>'}).join('')||'<p class="empty">No road zone data available.</p>';
 const choices=Object.keys(lanes);const select=$('emergencyLane');if(choices.length&&[...select.options].map(o=>o.value).join(',')!==choices.join(',')){select.replaceChildren(...choices.map(name=>new Option(name,name)));}
 const net=data.network||{},peers=net.connected_peers||[];
 $('peerCount').textContent=peers.length;$('broadcasts').textContent=net.broadcasts??0;$('received').textContent=net.received_messages??0;
 $('peers').innerHTML=peers.length?peers.map(p=>'<span class="peer-chip">● '+safe(p)+'</span>').join(''):'<span class="empty">No nearby P2P peers connected.</span>';
 const health=net.p2p?.state||'unknown';$('networkHealth').textContent=health.toUpperCase();$('networkNote').textContent=health==='disabled'?'P2P disabled: '+String(net.p2p?.last_error||'Check configuration'):health==='failed'||health==='retrying'?String(net.p2p?.last_error||'P2P unavailable'):'Signed congestion and rerouting events use the local libp2p network.';
 const advice=net.p2p?.recommendations||[];$('reroutes').innerHTML=advice.length?'<b>Neighbor rerouting advice</b>'+advice.slice(0,5).map(a=>'<p>'+safe(a.reason||a.action)+'</p>').join(''):'<p class="empty">No active neighbor rerouting advice.</p>';
 const events=data.events||[];$('events').innerHTML=events.slice(0,12).map(e=>'<tr><td>'+formatClock(e.timestamp||Date.now()/1000)+'</td><td>'+safe(e.event_type)+'</td><td>'+safe(JSON.stringify(e.payload||{}).slice(0,240))+'</td></tr>').join('')||'<tr><td colspan="3" class="empty">No recorded events yet.</td></tr>';
}
async function refresh(){try{const r=await fetch('/api/metrics',{cache:'no-store'});if(!r.ok)throw Error('Node unavailable');render(await r.json())}catch(err){$('systemStatus').textContent='Reconnecting to local node…'}}
$('restartBtn').addEventListener('click',async()=>{try{const r=await fetch('/api/restart',{method:'POST'});toast(r.ok?'Video restart queued':'Restart failed')}catch(e){toast('Cannot reach local node')}});
$('emergencyBtn').addEventListener('click',async()=>{try{const r=await fetch('/api/simulate/emergency',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({lane_id:$('emergencyLane').value})});const v=await r.json();if(!r.ok)throw Error(v.message);toast('Simulated emergency priority active for 45 seconds');refresh()}catch(err){toast(err.message||'Test failed')}});
async function poll(){await refresh();setTimeout(poll,850)}
poll();
