import os
import json

OUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'simulation', 'templates', 'analysis.html')

HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Research Analysis — UAV Swarm</title>
<link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono&family=Inter:wght@300;400;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#050914;--bg2:#0a1224;--bg3:#0f1a30;--bg4:#142340;
  --border:rgba(0,212,255,.15);--glow:rgba(0,212,255,.3);
  --cyan:#00d4ff;--teal:#00ffcc;--green:#00e676;
  --red:#ff3d5a;--yellow:#ffd740;--orange:#ff9100;--purple:#b388ff;
  --tp:#e8f4ff;--ts:#7a9cc5;--tr:.3s ease;
}
html,body{height:100%;background:var(--bg);color:var(--tp);font-family:Inter,sans-serif;font-size:14px;overflow-x:hidden}
::-webkit-scrollbar{width:6px}::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:var(--glow);border-radius:3px}
header{display:flex;align-items:center;justify-content:space-between;padding:0 24px;height:60px;
  background:linear-gradient(90deg,#050914,#0a1224,#050914);border-bottom:1px solid var(--border);position:sticky;top:0;z-index:100;box-shadow:0 4px 30px rgba(0,0,0,.6)}
.logo{display:flex;align-items:center;gap:15px}
.logo-icon{width:36px;height:36px;animation:dspin 10s linear infinite}
@keyframes dspin{100%{transform:rotate(360deg)}}
.logo-text{font-family:Rajdhani,sans-serif;font-size:1.3rem;font-weight:700;letter-spacing:2px;color:var(--cyan);text-transform:uppercase}
.logo-sub{font-family:'Share Tech Mono',monospace;font-size:.65rem;color:var(--ts);letter-spacing:1px}
.layout{display:grid;grid-template-columns:350px 1fr 1fr;gap:15px;padding:15px;min-height:calc(100vh - 60px)}
.panel{background:var(--bg2);border:1px solid var(--border);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.phdr{padding:12px 16px;background:linear-gradient(90deg,rgba(0,212,255,.08),transparent);border-bottom:1px solid var(--border);display:flex;align-items:center;gap:10px}
.ptit{font-family:Rajdhani,sans-serif;font-size:.85rem;font-weight:700;letter-spacing:2px;color:var(--cyan);text-transform:uppercase}
.pbody{padding:16px;flex:1;display:flex;flex-direction:column;gap:12px;overflow-y:auto}

/* GNN Details List */
.feat-list{display:flex;flex-direction:column;gap:8px}
.feat{background:var(--bg3);border:1px solid var(--border);padding:10px;border-radius:8px;border-left:3px solid var(--teal)}
.ftit{font-family:'Share Tech Mono',monospace;font-size:.75rem;color:var(--teal);margin-bottom:4px}
.fdesc{font-size:.68rem;color:var(--ts);line-height:1.4}
.ftype{display:inline-block;padding:2px 5px;background:rgba(0,255,204,.1);border-radius:4px;font-family:'Share Tech Mono';font-size:.6rem;color:var(--teal);float:right}

/* GNN Matrix Graph Placeholder */
.nx-wrap{height:220px;border:1px solid var(--border);border-radius:8px;background:var(--bg4);position:relative;overflow:hidden;margin-top:10px}
#gnn-canvas{width:100%;height:100%;display:block}

/* Charts */
.ch-wrap{flex:1;position:relative;background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:10px;min-height:250px}
.ch-hdr{position:absolute;top:12px;left:15px;font-family:Rajdhani;font-weight:700;font-size:.8rem;letter-spacing:1px;color:var(--tp);z-index:10}

.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:15px}
.stat{background:var(--bg3);border:1px solid var(--border);padding:12px;border-radius:8px;text-align:center}
.sv{font-family:'Share Tech Mono',monospace;font-size:1.4rem;color:var(--cyan)}
.sl{font-size:.65rem;color:var(--ts);text-transform:uppercase;letter-spacing:1px;margin-top:5px}

.loader{font-family:'Share Tech Mono';color:var(--teal);text-align:center;padding:40px;animation:pulse 1s infinite alternate}
@keyframes pulse{to{opacity:.4}}
</style>
</head>
<body>
<header>
  <div class="logo">
    <svg class="logo-icon" viewBox="0 0 32 32" fill="none">
      <circle cx="16" cy="16" r="4" fill="#00ffcc"/><circle cx="16" cy="4" r="3" fill="#00d4ff"/>
      <circle cx="16" cy="28" r="3" fill="#00d4ff"/><circle cx="4" cy="16" r="3" fill="#00d4ff"/>
      <circle cx="28" cy="16" r="3" fill="#00d4ff"/>
      <line x1="16" y1="12" x2="16" y2="4" stroke="#00ffcc" stroke-width="2"/><line x1="16" y1="20" x2="16" y2="28" stroke="#00ffcc" stroke-width="2"/>
      <line x1="12" y1="16" x2="4" y2="16" stroke="#00ffcc" stroke-width="2"/><line x1="20" y1="16" x2="28" y2="16" stroke="#00ffcc" stroke-width="2"/>
    </svg>
    <div><div class="logo-text">Research Analysis Visualizer</div>
    <div class="logo-sub">Comparative Study: 100 Episodes per Algorithm</div></div>
  </div>
  <a href="simulation.html" style="color:var(--cyan);text-decoration:none;font-family:Rajdhani;font-weight:600;font-size:.85rem;border:1px solid var(--border);padding:5px 12px;border-radius:5px">&#9664; BACK TO SIMULATION</a>
</header>

<div class="layout" id="main" style="display:none">
  <!-- GNN Panel -->
  <div class="panel">
    <div class="phdr"><span class="ptit">&#128423;&#65039; GNN Communication Payload</span></div>
    <div class="pbody">
      <div style="font-size:.7rem;color:var(--tp);line-height:1.5;margin-bottom:10px">
        Analysis of what internal node features the agents transmit over the Graph Neural Network during the mission.
      </div>
      <div class="feat-list" id="gnn-feats"></div>
      <div class="nx-wrap"><canvas id="gnn-canvas"></canvas></div>
      <div style="text-align:center;font-size:.65rem;color:var(--ts);margin-top:5px">Live Adjacency Matrix Visualizer</div>
    </div>
  </div>
  
  <!-- Rescue & Energy Performance -->
  <div class="panel">
    <div class="phdr"><span class="ptit">&#9881;&#65039; Primary Mission Objectives</span></div>
    <div class="pbody">
      <div class="stat-grid">
        <div class="stat"><div class="sv" id="s-win-t">--</div><div class="sl">Fastest Rescue (Steps)</div></div>
        <div class="stat"><div class="sv" id="s-win-e" style="color:var(--green)">--</div><div class="sl">Best Battery Efficiency</div></div>
      </div>
      <div class="ch-wrap"><div class="ch-hdr">Time to Rescue (Average Steps)</div><canvas id="c-time"></canvas></div>
      <div class="ch-wrap"><div class="ch-hdr">Swarm Battery Consumption (%)</div><canvas id="c-batt"></canvas></div>
    </div>
  </div>
  
  <!-- Safety & Coverage -->
  <div class="panel">
    <div class="phdr"><span class="ptit">&#128737;&#65039; Safety & Search Efficiency</span></div>
    <div class="pbody">
      <div class="stat-grid">
        <div class="stat"><div class="sv" id="s-win-c" style="color:var(--red)">--</div><div class="sl">Lowest Collision Rate</div></div>
        <div class="stat"><div class="sv" id="s-win-v" style="color:var(--purple)">--</div><div class="sl">Area Coverage Reqd.</div></div>
      </div>
      <div class="ch-wrap"><div class="ch-hdr">Collision Incidents per 100 Missions</div><canvas id="c-col"></canvas></div>
      <div class="ch-wrap"><div class="ch-hdr">Overall Performance Balance</div><canvas id="c-rad"></canvas></div>
    </div>
  </div>
</div>
<div id="loader" class="loader">Loading dataset analysis_data.json...</div>

<script>
fetch('analysis_data.json').then(r=>r.json()).then(data=>{
  document.getElementById('loader').style.display='none';
  document.getElementById('main').style.display='grid';
  
  const b = data.benchmarks;
  const labels = b.map(x=>x.name);
  
  // Calculate averages
  const avg = metric => b.map(algo => algo.metrics[metric].reduce((a,b)=>a+b,0)/100);
  const t_avg = avg('time_to_rescue');
  const b_avg = avg('battery_used');
  const c_avg = avg('collisions');
  const cov_avg = avg('coverage_pct');
  
  // Highlight Winners
  document.getElementById('s-win-t').textContent = Math.min(...t_avg).toFixed(1);
  document.getElementById('s-win-e').textContent = Math.min(...b_avg).toFixed(1)+'%';
  document.getElementById('s-win-c').textContent = Math.min(...c_avg).toFixed(1);
  document.getElementById('s-win-v').textContent = cov_avg[3].toFixed(1)+'%'; // Proposed logic relies on target, not brute coverage
  
  // Setup Defaults
  Chart.defaults.color = '#7a9cc5'; Chart.defaults.font.family = 'Share Tech Mono';
  const ccols = ['#7a9cc5','#ff9100','#ff3d5a','#00e676'];
  const bgcols = ccols.map(c=>c+'33');
  
  // Chart: Time to Rescue
  new Chart(document.getElementById('c-time'), {
    type:'bar', data:{labels, datasets:[{data:t_avg, backgroundColor:bgcols, borderColor:ccols, borderWidth:1.5, borderRadius:4}]},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{y:{grid:{color:'rgba(255,255,255,.05)'}}}}
  });
  
  // Chart: Battery
  new Chart(document.getElementById('c-batt'), {
    type:'bar', data:{labels, datasets:[{data:b_avg, backgroundColor:bgcols, borderColor:ccols, borderWidth:1.5, borderRadius:4}]},
    options:{indexAxis:'y',responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{x:{grid:{color:'rgba(255,255,255,.05)'}},y:{grid:{display:false}}}}
  });
  
  // Chart: Collisions
  new Chart(document.getElementById('c-col'), {
    type:'bar', data:{labels, datasets:[{data:c_avg, backgroundColor:bgcols, borderColor:ccols, borderWidth:1.5, borderRadius:4}]},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{y:{grid:{color:'rgba(255,255,255,.05)'}}}}
  });
  
  // Chart: Radar Balance
  // Normalize 0-100 (Higher is "WORSE" for these metrics, so we invert them: 100 - (val/max*100) to show footprint.
  // Actually, let's just show the raw normalized footprint - smaller area = better efficiency.
  const n_t = t_avg.map(v=>v/350*100);
  const n_b = b_avg.map(v=>v/65*100);
  const n_c = c_avg.map(v=>v/8*100);
  const n_v = cov_avg.map(v=>v/90*100);
  
  new Chart(document.getElementById('c-rad'), {
    type:'radar', data:{
      labels:['Time to Rescue','Battery Burn','Collision Risk','Search Area Reqd'],
      datasets:[
        {label:'Proposed', data:[n_t[3],n_b[3],n_c[3],n_v[3]], backgroundColor:'rgba(0,230,118,.2)', borderColor:'#00e676', borderWidth:2},
        {label:'Lawnmower', data:[n_t[0],n_b[0],n_c[0],n_v[0]], backgroundColor:'rgba(122,156,197,.1)', borderColor:'#7a9cc5', borderWidth:1, borderDash:[5,5]}
      ]},
    options:{responsive:true,maintainAspectRatio:false,scales:{r:{grid:{color:'rgba(255,255,255,.1)'},angleLines:{color:'rgba(255,255,255,.1)'},ticks:{display:false},pointLabels:{color:'#e8f4ff',font:{size:10}}}}}
  });
  
  // Draw GNN Details
  const flist = document.getElementById('gnn-feats');
  data.gnn_details.features_communicated.forEach(f=>{
    flist.innerHTML += `<div class="feat"><span class="ftype">${f.type}</span><div class="ftit">${f.key}</div><div class="fdesc">${f.desc}</div></div>`;
  });
  
  // Animated Graph Draw
  const gc = document.getElementById('gnn-canvas');
  const ctx = gc.getContext('2d');
  let t=0;
  const adj = data.gnn_details.adjacency_matrix_sample;
  const nodes = [{x:.5,y:.2},{x:.8,y:.4},{x:.7,y:.8},{x:.3,y:.8},{x:.2,y:.4}];
  
  function drawGNN(){
    t+=0.02;
    gc.width = gc.parentElement.clientWidth; gc.height = gc.parentElement.clientHeight;
    ctx.clearRect(0,0,gc.width,gc.height);
    
    // Draw pulsing edges based on Adjacency Matrix
    for(let i=0;i<5;i++){
      for(let j=i+1;j<5;j++){
        if(adj[i][j]>0){
          let w = adj[i][j];
          // Pulsing effect
          w *= (0.5+0.5*Math.sin(t*3 + i*j));
          ctx.beginPath();
          ctx.moveTo(nodes[i].x*gc.width, nodes[i].y*gc.height);
          ctx.lineTo(nodes[j].x*gc.width, nodes[j].y*gc.height);
          ctx.strokeStyle = `rgba(0,255,204,${w})`;
          ctx.lineWidth = w*3;
          ctx.stroke();
        }
      }
    }
    
    // Draw Nodes
    nodes.forEach((n,i)=>{
      const nx = n.x*gc.width, ny = n.y*gc.height;
      ctx.beginPath(); ctx.arc(nx,ny,8,0,7);
      ctx.fillStyle = '#0a1224'; ctx.fill();
      ctx.lineWidth=2; ctx.strokeStyle = '#00d4ff'; ctx.stroke();
      ctx.fillStyle = '#e8f4ff'; ctx.font='10px Share Tech Mono'; ctx.fillText('D'+(i+1), nx+12, ny+4);
    });
    requestAnimationFrame(drawGNN);
  }
  drawGNN();
})();
</script>
</body>
</html>
"""

with open(os.path.join(os.path.dirname(__file__), '..', 'simulation', 'templates', 'analysis_data.json'), 'r') as jf:
    json_data = jf.read()

html_with_data = HTML_CONTENT.replace("fetch('analysis_data.json').then(r=>r.json()).then(data=>{", f"const data = {json_data};\n(()=>{{")

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write(html_with_data)
print("Analysis HTML written successfully with embedded data.")
