'use strict';
const $=id=>document.getElementById(id);
const safe=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=v=>Math.max(0,Math.min(100,Number(v)||0));
const number=(value,digits=1,suffix='')=>value==null||!Number.isFinite(Number(value))?'—':Number(value).toFixed(digits)+suffix;
const titleCase=value=>String(value??'').replaceAll('_',' ').toLowerCase().replace(/\b\w/g,c=>c.toUpperCase()).replace(/\bP2p\b/g,'P2P').replace(/\bJsonl\b/g,'JSONL');
const formatClock=s=>new Date(s*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'});
const mediaClock=s=>{if(s==null||!Number.isFinite(Number(s)))return '—';s=Math.max(0,Math.floor(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60),sec=s%60;return (h?h+':':'')+String(m).padStart(2,'0')+':'+String(sec).padStart(2,'0')};
const lastHtml=new Map();
function html(id,value){if(lastHtml.get(id)!==value){$(id).innerHTML=value;lastHtml.set(id,value)}}
function text(id,value){const e=$(id),v=String(value??'—');if(e.textContent!==v)e.textContent=v}
function pill(id,label,kind='neutral'){$(id).className='pill '+kind;text(id,label)}
let toastTimeout, restartQueued=false, restartGeneration=null, emergencyBusy=false;
function toast(message){text('toast',message);$('toast').classList.add('show');clearTimeout(toastTimeout);toastTimeout=setTimeout(()=>$('toast').classList.remove('show'),3000)}
function connection(online,detail){$('systemLive').className='live'+(online?'':' offline');$('systemLive').innerHTML=online?'<i></i> Online':'<i></i> Offline';text('systemStatus',detail)}
function describeEvent(payload,type){
  const fields=[];
  if(payload.state||payload.traffic_state)fields.push(titleCase(payload.state||payload.traffic_state));
  if(payload.score!=null||payload.congestion_percent!=null)fields.push(number(payload.score??payload.congestion_percent,1,payload.overall_score!=null?'% lane congestion':'% congestion'));
  if(payload.overall_score!=null)fields.push(number(payload.overall_score,1,'% overall'));
  if(payload.threshold!=null)fields.push(number(payload.threshold,0,'% threshold'));
  if(payload.node_id||payload.sender||payload.affected_intersection)fields.push(String(payload.node_id||payload.sender||payload.affected_intersection));
  if(payload.lane_id)fields.push(titleCase(payload.lane_id));
  if(payload.action||payload.recommended_action)fields.push(titleCase(payload.action||payload.recommended_action));
  if(payload.message)fields.push(String(payload.message));
  if(payload.mode)fields.push(String(payload.mode));
  if(payload.type&&payload.type!==type)fields.push(titleCase(payload.type));
  if(payload.signal_plan?.priority_lane)fields.push('Priority '+titleCase(payload.signal_plan.priority_lane));
  return fields.join(' · ')||'Local event recorded';
}
function render(data){
  const pb=data.playback||{},analysis=data.processing||{},c=data.congestion||{},t=data.traffic||{};
  const online=data.status==='running'&&!pb.error;
  text('nodeId',data.node_id||'Unknown');text('modeLabel',data.mode||'Starting');
  connection(online,pb.error||data.error||(online?'Local traffic analysis is running.':'Starting local video analysis…'));
  const isDemo=String(data.mode||'').includes('DEMO'),hasVideo=pb.source_frame!=null;
  const expected=Number(pb.target_fps)||0,display=Number(pb.display_fps)||0;
  const behind=hasVideo&&display>0&&expected>0&&display<expected*.85;
  const stale=hasVideo&&(analysis.generation!==pb.generation||pb.analysis_age_ms==null||pb.analysis_age_ms>650);
  const analyzed=c.state&&c.state!=='Unknown'&&(!hasVideo||analysis.generation===pb.generation);
  text('streamLabel',isDemo?'Synthetic demo':hasVideo?'Local video':'Connecting');
  pill('playbackBadge',pb.error?'Video error':!hasVideo?'Starting':behind?'Playback slower': 'Recorded speed',pb.error?'bad':behind?'warn':hasVideo?'good':'neutral');
  text('videoTime',mediaClock(pb.media_time)+' / '+mediaClock(pb.duration));text('videoRate',hasVideo?(behind?'Below 1×':'1× target'):'—');
  $('videoProgress').value=pb.duration?Math.min(1,(pb.media_time||0)/pb.duration):0;
  text('frameLabel',hasVideo?'Frame '+(pb.source_frame+1)+(pb.source_frame_count?' / '+pb.source_frame_count:''):'Frame —');
  text('displayFps',number(pb.display_fps,1,' playback FPS'));text('sourceFps','Source '+number(pb.source_fps,1,' FPS'));
  text('analysisRate',(isDemo?'Synthetic analysis ':'YOLO analysis ')+number(analysis.fps,1,' FPS'));text('analysisAge',stale?'Analysis catching up':pb.analysis_age_ms!=null?'Analysis age '+Math.round(pb.analysis_age_ms)+' ms':'Waiting for observations');
  const overlay=pb.overlay_state||'pending';text('overlayStatus',overlay==='detected'?'YOLO boxes: '+(pb.overlay_boxes??0):overlay==='tracked'?'Tracked boxes: '+(pb.overlay_boxes??0):overlay==='empty'?'No vehicles detected':'Awaiting detection');$('overlayStatus').classList.toggle('pending',overlay==='pending');
  text('playbackNotice',pb.error?'Unable to decode or render the local video.':behind?'This device cannot sustain the current video rate. Lower the display FPS cap or reduce processing load.':stale&&hasVideo?'Video is playing independently. Analysis is catching up; old detections are not counted as new vehicles.':'Recorded-speed playback · Box tracking between YOLO observations');
  $('playbackNotice').classList.toggle('warn',!!(behind||stale&&hasVideo||pb.error));
  if(restartQueued&&pb.generation!=null&&pb.generation!==restartGeneration){restartQueued=false;$('restartBtn').disabled=false;toast('Video restarted')}
  window.currentGeneration=pb.generation;
  const state=analyzed?c.state:'Unknown',score=analyzed?pct(c.score):0;
  text('state',state==='Unknown'?'Waiting':state);$('state').className='state '+state.toLowerCase();
  text('score',analyzed?score.toFixed(1)+'%':'—');text('scoreNote',!analyzed?'Waiting for measurements':state==='Gridlocked'?'Heavy congestion overall':state==='Impeded'?'Moderate traffic overall':'Light traffic overall');
  $('meterFill').style.width=score+'%';$('meterFill').style.background=state==='Gridlocked'?'var(--danger)':state==='Impeded'?'var(--amber)':'var(--green)';$('congestionMeter').setAttribute('aria-valuenow',score);
  text('reason',analyzed?(c.reasons||[]).join(' · ')||'No inference explanation available.':'Collecting observations…');
  const lanes=analyzed?t.lanes||{}:{},d=analyzed?t.direction_counts||{}:{},scores=analyzed?c.direction_scores||{}:{};
  const laneScores=analyzed?c.context?.lane_scores||{}:{},details=c.context?.lane_details||{};
  const ranked=Object.entries(laneScores).sort((a,b)=>b[1]-a[1]);const highest=ranked[0];
  const peak=analyzed?pct(c.alert_score??highest?.[1]):0;
  const alert=analyzed&&(c.alert_active??peak>=80);
  text('priorityNotice',!highest?'Waiting for lane measurements.':peak===0?'No congested lanes.':(alert?'Lane alert · 80% threshold breached · ':peak>=70?'Gridlocked lane · ':'Busiest lane · ')+titleCase(highest[0])+' ('+number(peak,1,'%')+')'+(stale?' · last analyzed':''));
  $('priorityNotice').classList.toggle('alert',alert||peak>=70);
  for(const name of ['ascending','descending']){
    const value=pct(scores[name]);text(name+'Count',d[name]??'—');$(name+'Bar').style.width=(analyzed?value:0)+'%';text(name+'Text',analyzed?value.toFixed(1)+'% · '+(c.direction_states?.[name]||'Waiting'):'Waiting');
  }
  text('vehicles',analyzed?t.vehicle_count??'—':'—');text('occupancy',analyzed?number(t.average_occupancy,1,'%'):'—');
  text('inference',isDemo?'Demo':analyzed?number(analysis.inference_ms,1,' ms'):'—');text('processing',analyzed?number(analysis.frame_processing_ms,1,' ms'):'—');
  text('performanceNote',analyzed&&analysis.p95_ms!=null?'Analysis p95 '+number(analysis.p95_ms,1,' ms')+' · '+(analysis.p95_ms<100?'under target':'above target'):'Target: p95 <100 ms');
  const s=analyzed?data.signal||{}:{},cycle=analyzed?data.virtual_signal||{}:{};
  text('signalPhase',s.phase?titleCase(s.phase):'—');text('signalReason',s.reason||'Waiting for traffic data.');text('greenSeconds',s.green_seconds??'—');
  text('virtualSignal',cycle.phase?'Active cycle: '+titleCase(cycle.phase)+' · '+titleCase(cycle.lane||'all approaches')+' · '+cycle.remaining_seconds+' s left':'Waiting for virtual cycle.');
  $('signalLamp').className='signal-lamps '+(cycle.phase==='GREEN'?'green':cycle.phase==='YELLOW'?'yellow':cycle.phase==='ALL_RED'?'red':'');
  const roles=analyzed?t.role_counts||{}:{};for(const role of ['private','public','emergency'])text(role+'Count',roles[role]??'—');
  text('zoneCount',Object.keys(lanes).length+' zones');
  html('lanes',Object.entries(lanes).map(([name,l])=>{
    const occ=pct(l.occupancy),score=pct(laneScores[name]),detail=details[name]||{},slow=l.slow_fraction==null?'motion pending':Math.round(100*(l.slow_fraction||0))+'% slow';const color=score>=70?'var(--danger)':score>=35?'var(--amber)':'var(--green)';
    return '<div class="lane-row"><div class="lane-top"><b>'+safe(titleCase(name))+' · '+safe(l.direction)+'</b><span style="color:'+color+'">'+score.toFixed(1)+'% · '+safe(detail.state||'')+'</span></div><div class="lane-track"><i style="width:'+score+'%;background:'+color+'"></i></div><div class="lane-sub">'+Number(l.vehicle_count||0)+' vehicles · '+occ.toFixed(1)+'% occupancy · '+safe(slow)+' · capacity '+safe(l.capacity)+'</div></div>'
  }).join('')||'<p class="empty">Waiting for road zone data.</p>');
  const choices=Object.keys(lanes),select=$('emergencyLane');
  if(choices.length&&[...select.options].map(o=>o.value).join(',')!==choices.join(',')){const old=select.value;select.replaceChildren(...choices.map(name=>new Option(titleCase(name),name)));if(choices.includes(old))select.value=old}
  select.disabled=!choices.length||emergencyBusy;$('emergencyBtn').disabled=!choices.length||emergencyBusy;
  const net=data.network||{},peers=net.connected_peers||[],health=net.p2p?.state||'unknown';
  text('peerCount',peers.length);text('broadcasts',net.broadcasts??0);text('received',net.received_messages??0);
  html('peers',peers.length?peers.map(p=>'<span class="peer-chip">● '+safe(p)+'</span>').join(''):'<span class="empty">No neighboring intersections connected.</span>');
  pill('networkHealth',titleCase(health),['running','ready','connected'].includes(health)?'good':['failed','retrying'].includes(health)?'bad':'neutral');
  text('networkNote',health==='disabled'?'P2P disabled: '+String(net.p2p?.last_error||'Check configuration'):health==='failed'||health==='retrying'?String(net.p2p?.last_error||'P2P unavailable'):'Signed congestion and rerouting messages use the local network.');
  const advice=net.p2p?.recommendations||[];html('reroutes',advice.length?'<b>Neighbor rerouting advice</b>'+advice.slice(0,5).map(a=>'<p>'+safe(a.reason||a.action)+'</p>').join(''):'<p class="empty">No active rerouting advice.</p>');
  const events=data.events||[];
  html('events',events.slice(0,12).map(e=>{
    const payload=e.payload||{},summary=describeEvent(payload,e.event_type);
    return '<tr><td>'+formatClock(e.timestamp||Date.now()/1000)+'</td><td>'+safe(titleCase(e.event_type))+'</td><td><span class="event-summary">'+safe(summary)+'</span><details class="payload"><summary>Event data</summary><pre>'+safe(JSON.stringify(payload,null,2).slice(0,2000))+'</pre></details></td></tr>'
  }).join('')||'<tr><td colspan="3" class="empty">No recorded events yet.</td></tr>');
}
async function refresh(){try{const r=await fetch('/api/metrics',{cache:'no-store'});if(!r.ok)throw Error('Node unavailable');render(await r.json())}catch(err){connection(false,'Reconnecting to the local node…')}}
$('restartBtn').addEventListener('click',async()=>{if(restartQueued)return;restartQueued=true;restartGeneration=window.currentGeneration;$('restartBtn').disabled=true;try{const r=await fetch('/api/restart',{method:'POST'});if(!r.ok)throw Error('Restart failed');toast('Restarting video…');setTimeout(()=>{if(restartQueued){restartQueued=false;$('restartBtn').disabled=false}},5000)}catch(e){restartQueued=false;$('restartBtn').disabled=false;toast('Could not restart video')}});
$('fullscreenBtn').addEventListener('click',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else if($('player').requestFullscreen)await $('player').requestFullscreen();else toast('Full screen is unavailable in this browser')}catch(e){toast('Full screen is unavailable')}});
$('emergencyBtn').addEventListener('click',async()=>{if(emergencyBusy)return;emergencyBusy=true;$('emergencyBtn').disabled=true;try{const r=await fetch('/api/simulate/emergency',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({lane_id:$('emergencyLane').value})});const v=await r.json();if(!r.ok)throw Error(v.message);toast('Simulated emergency priority active for 45 seconds')}catch(err){toast(err.message||'Test failed')}finally{emergencyBusy=false;refresh()}});
$('videoImage').addEventListener('error',()=>{text('streamLabel','Reconnecting');setTimeout(()=>{$('videoImage').src='/video_feed?retry='+Date.now()},1500)});
async function poll(){await refresh();setTimeout(poll,500)}
poll();
