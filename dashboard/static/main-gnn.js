/*
=================================================================================================
main-gnn.js - Enhanced UAV Swarm Dashboard with GNN Visualization
=================================================================================================
Extends the base dashboard to show:
  1. GNN communication links (edges between drones)
  2. Mission log with detailed rescue events
  3. Real-time debug information
=================================================================================================
*/

document.addEventListener('DOMContentLoaded', () => {
    let mapCanvas, mapCtx;
    let chartInstances = {};
    
    const MAP_WIDTH = 100;   // meters (-50 to +50)
    const MAP_HEIGHT = 100;  // meters (-50 to +50)
    const COMM_RANGE = 300;  // meters (GNN communication range)
    
    let missionLogEntries = [];
    const MAX_LOG_ENTRIES = 50;

    /**
     * Initialize the canvas-based map with GNN visualization
     */
    function initializeMap() {
        mapCanvas = document.getElementById('swarm-map');
        if (!mapCanvas) return;
        
        mapCtx = mapCanvas.getContext('2d');
        
        // Set canvas size
        mapCanvas.width = mapCanvas.offsetWidth;
        mapCanvas.height = mapCanvas.offsetHeight;
        
        // Handle window resize
        window.addEventListener('resize', () => {
            mapCanvas.width = mapCanvas.offsetWidth;
            mapCanvas.height = mapCanvas.offsetHeight;
        });
    }

    /**
     * Convert world coordinates to canvas coordinates
     */
    function worldToCanvas(x, y) {
        const canvasX = (x + 50) * (mapCanvas.width / MAP_WIDTH);
        const canvasY = (50 - y) * (mapCanvas.height / MAP_HEIGHT);  // Flip Y for canvas coords
        return { x: canvasX, y: canvasY };
    }

    /**
     * Draw the tactical map with GNN edges and drone positions
     */
    function drawMap(telemetry) {
        if (!mapCtx || !mapCanvas) return;

        // Clear canvas
        mapCtx.fillStyle = 'rgba(7, 12, 24, 0.8)';
        mapCtx.fillRect(0, 0, mapCanvas.width, mapCanvas.height);

        // Draw grid
        drawGrid();

        // Extract drone positions
        const drones = telemetry.drones || {};
        const dronePositions = {};
        
        Object.entries(drones).forEach(([droneId, droneData]) => {
            dronePositions[droneId] = {
                x: droneData.pos[0],
                y: droneData.pos[1],
                state: droneData.state,
                battery: droneData.battery
            };
        });

        // Draw GNN edges (communication links)
        if (telemetry.gnn_debug && telemetry.gnn_debug.potential_edges) {
            drawGNNEdges(telemetry.gnn_debug.potential_edges);
        }

        // Draw survivor position(s)
        if (telemetry.survivor_pos) {
            const survivorPos = worldToCanvas(telemetry.survivor_pos[0], telemetry.survivor_pos[1]);
            drawMarker(survivorPos.x, survivorPos.y, '#ff3d5a', '⊕', 'Survivor');
        }

        // Draw home position (0,0)
        const homePos = worldToCanvas(0, 0);
        drawMarker(homePos.x, homePos.y, '#00ff00', '⬤', 'Home');

        // Draw drone positions with states
        Object.entries(dronePositions).forEach(([droneId, droneData]) => {
            const canvasPos = worldToCanvas(droneData.x, droneData.y);
            drawDrone(droneId, canvasPos.x, canvasPos.y, droneData.state, droneData.battery);
        });

        // Draw communication range circles for audio-locked drones
        if (telemetry.gnn_debug && telemetry.gnn_debug.audio_locks) {
            telemetry.gnn_debug.audio_locks.forEach(droneId => {
                const droneData = dronePositions[droneId];
                if (droneData) {
                    const canvasPos = worldToCanvas(droneData.x, droneData.y);
                    drawAcousticRadius(canvasPos.x, canvasPos.y);
                }
            });
        }
    }

    /**
     * Draw background grid
     */
    function drawGrid() {
        mapCtx.strokeStyle = 'rgba(0, 212, 255, 0.08)';
        mapCtx.lineWidth = 1;

        // Vertical lines (X-axis)
        for (let x = 0; x <= MAP_WIDTH; x += 10) {
            const canvasX = (x / MAP_WIDTH) * mapCanvas.width;
            mapCtx.beginPath();
            mapCtx.moveTo(canvasX, 0);
            mapCtx.lineTo(canvasX, mapCanvas.height);
            mapCtx.stroke();
        }

        // Horizontal lines (Y-axis)
        for (let y = 0; y <= MAP_HEIGHT; y += 10) {
            const canvasY = (y / MAP_HEIGHT) * mapCanvas.height;
            mapCtx.beginPath();
            mapCtx.moveTo(0, canvasY);
            mapCtx.lineTo(mapCanvas.width, canvasY);
            mapCtx.stroke();
        }

        // Draw axis labels
        mapCtx.fillStyle = 'rgba(122, 156, 197, 0.3)';
        mapCtx.font = '10px "Share Tech Mono", monospace';
        mapCtx.fillText('0', mapCanvas.width / 2 - 5, 15);
        mapCtx.fillText('0', 5, mapCanvas.height / 2 + 5);
    }

    /**
     * Draw GNN communication edges between drones
     */
    function drawGNNEdges(edges) {
        edges.forEach(edge => {
            const drones = Object.values(document.querySelectorAll('[data-drone-id]'));
            
            // Find drone positions from telemetry data (this is set in updateDashboard)
            if (window.__dronePositions && window.__dronePositions[edge.from] && window.__dronePositions[edge.to]) {
                const from = window.__dronePositions[edge.from];
                const to = window.__dronePositions[edge.to];
                
                const fromCanvas = worldToCanvas(from.x, from.y);
                const toCanvas = worldToCanvas(to.x, to.y);
                
                // Draw edge with signal strength gradient
                const gradient = mapCtx.createLinearGradient(fromCanvas.x, fromCanvas.y, toCanvas.x, toCanvas.y);
                const opacity = edge.signal_strength;  // Stronger signal = more opaque
                
                gradient.addColorStop(0, `rgba(0, 255, 204, ${0.2 * opacity})`);
                gradient.addColorStop(0.5, `rgba(0, 212, 255, ${0.4 * opacity})`);
                gradient.addColorStop(1, `rgba(0, 255, 204, ${0.2 * opacity})`);
                
                mapCtx.strokeStyle = gradient;
                mapCtx.lineWidth = Math.max(0.5, opacity * 3);
                mapCtx.setLineDash([5, 5]);
                
                mapCtx.beginPath();
                mapCtx.moveTo(fromCanvas.x, fromCanvas.y);
                mapCtx.lineTo(toCanvas.x, toCanvas.y);
                mapCtx.stroke();
                
                mapCtx.setLineDash([]);
            }
        });
    }

    /**
     * Draw acoustic detection radius for audio-locked drones
     */
    function drawAcousticRadius(x, y) {
        const radiusPixels = (50 / MAP_WIDTH) * mapCanvas.width;  // 50m radius
        
        mapCtx.strokeStyle = 'rgba(255, 215, 64, 0.1)';
        mapCtx.lineWidth = 1;
        mapCtx.setLineDash([3, 3]);
        
        mapCtx.beginPath();
        mapCtx.arc(x, y, radiusPixels, 0, 2 * Math.PI);
        mapCtx.stroke();
        
        mapCtx.setLineDash([]);
    }

    /**
     * Draw a drone marker with state indication
     */
    function drawDrone(droneId, x, y, state, battery) {
        const colors = {
            'PATROL': { color: '#00d4ff', icon: '◯' },
            'AUDIO_LOCK': { color: '#ffd740', icon: '◈' },
            'VISUAL_CONFIRM': { color: '#ff3d5a', icon: '★' }
        };

        const config = colors[state] || { color: '#7a9cc5', icon: '●' };

        // Draw drone circle
        mapCtx.fillStyle = config.color;
        mapCtx.beginPath();
        mapCtx.arc(x, y, 8, 0, 2 * Math.PI);
        mapCtx.fill();

        // Draw state indicator
        mapCtx.fillStyle = '#070c18';
        mapCtx.font = 'bold 10px Arial';
        mapCtx.textAlign = 'center';
        mapCtx.textBaseline = 'middle';
        mapCtx.fillText(config.icon, x, y);

        // Draw drone label
        mapCtx.fillStyle = config.color;
        mapCtx.font = 'bold 9px "Share Tech Mono", monospace';
        mapCtx.textAlign = 'left';
        mapCtx.fillText(droneId, x + 12, y);

        // Draw battery indicator
        const batteryPercent = battery / 100;
        const batteryColor = batteryPercent > 0.3 ? '#00e676' : '#ff9100';
        mapCtx.fillStyle = batteryColor;
        mapCtx.font = '8px "Share Tech Mono", monospace';
        mapCtx.fillText(`${battery}%`, x + 12, y + 10);
    }

    /**
     * Draw a marker on the map
     */
    function drawMarker(x, y, color, icon, label) {
        mapCtx.fillStyle = color;
        mapCtx.beginPath();
        mapCtx.arc(x, y, 10, 0, 2 * Math.PI);
        mapCtx.fill();

        mapCtx.fillStyle = '#070c18';
        mapCtx.font = 'bold 12px Arial';
        mapCtx.textAlign = 'center';
        mapCtx.textBaseline = 'middle';
        mapCtx.fillText(icon, x, y);

        mapCtx.fillStyle = color;
        mapCtx.font = 'bold 9px "Share Tech Mono", monospace';
        mapCtx.textAlign = 'center';
        mapCtx.fillText(label, x, y + 18);
    }

    /**
     * Add entry to mission log
     */
    function addMissionLogEntry(type, droneId, message, metadata = {}) {
        const entry = {
            timestamp: new Date().toLocaleTimeString(),
            type, droneId, message, metadata
        };

        missionLogEntries.unshift(entry);
        if (missionLogEntries.length > MAX_LOG_ENTRIES) {
            missionLogEntries.pop();
        }

        updateMissionLog();
    }

    /**
     * Update mission log display
     */
    function updateMissionLog() {
        const logContainer = document.getElementById('mission-log-container');
        if (!logContainer) return;

        logContainer.innerHTML = '';
        
        missionLogEntries.forEach(entry => {
            const logElement = document.createElement('div');
            logElement.className = `log-entry ${entry.type}`;
            
            let eventEmoji = '📝';
            let eventColor = 'var(--text-primary)';
            
            if (entry.type === 'rescue') {
                eventEmoji = '✅';
                eventColor = 'var(--green)';
            } else if (entry.type === 'audio') {
                eventEmoji = '🎵';
                eventColor = 'var(--yellow)';
            } else if (entry.type === 'debug') {
                eventEmoji = '⚠️';
                eventColor = 'var(--orange)';
            }

            logElement.innerHTML = `
                <div style="display: flex; gap: 8px; align-items: flex-start;">
                    <div style="font-size: 1rem; min-width: 24px;">${eventEmoji}</div>
                    <div style="flex: 1; min-width: 0;">
                        <div style="color: var(--text-sec); font-size: 0.58rem; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 2px;">
                            ${entry.timestamp} · ${entry.droneId}
                        </div>
                        <div style="font-size: 0.68rem; color: ${eventColor}; word-wrap: break-word;">
                            ${entry.message}
                        </div>
                        ${Object.keys(entry.metadata).length > 0 ? `
                            <div style="display: flex; gap: 6px; margin-top: 4px; flex-wrap: wrap;">
                                ${Object.entries(entry.metadata).map(([k, v]) => 
                                    `<span style="font-family: 'Share Tech Mono', monospace; font-size: 0.58rem; padding: 1px 5px; border-radius: 3px; background: rgba(0,212,255,.1); color: var(--cyan);">
                                        ${k}: ${v}
                                    </span>`
                                ).join('')}
                            </div>
                        ` : ''}
                    </div>
                </div>
            `;
            
            logContainer.appendChild(logElement);
        });
    }

    /**
     * Fetch telemetry data from backend
     */
    async function fetchTelemetry() {
        try {
            const response = await fetch('/api/telemetry');
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            
            const data = await response.json();
            updateDashboard(data);
            
        } catch (error) {
            console.error("Failed to fetch telemetry:", error);
        }
    }

    /**
     * Update all dashboard components
     */
    function updateDashboard(data) {
        if (!data || !data.drones) return;

        // Store drone positions globally for GNN edge drawing
        window.__dronePositions = {};
        Object.entries(data.drones).forEach(([droneId, droneInfo]) => {
            window.__dronePositions[droneId] = {
                x: droneInfo.pos[0],
                y: droneInfo.pos[1]
            };
        });

        // Update header stats
        document.getElementById('h-episode').textContent = data.episode || '—';
        document.getElementById('h-step').textContent = `${data.step}/${data.max_steps}`;
        document.getElementById('h-coverage').textContent = `${(data.coverage_pct || 0).toFixed(1)}%`;
        if (data.rescue_stats) {
            document.getElementById('h-rescues').textContent = data.rescue_stats.total_rescues;
        }

        // Update drone cards
        updateDroneCards(data);

        // Update audio pipeline
        updateAudioPanel(data);

        // Update mission stats
        updateMissionStats(data);

        // Redraw map with GNN visualization
        drawMap(data);

        // Process debug information and add to mission log
        if (data.gnn_debug) {
            processGNNDebug(data.gnn_debug);
        }
    }

    /**
     * Update drone status cards in the left panel
     */
    function updateDroneCards(data) {
        const container = document.getElementById('drone-cards-container');
        if (!container) return;

        // Clear existing cards
        container.innerHTML = '';

        Object.entries(data.drones).forEach(([droneId, droneInfo]) => {
            const card = document.createElement('div');
            card.className = `drone-card state-${droneInfo.state.toLowerCase().replace('_', '-')}`;
            
            const batteryColor = droneInfo.battery > 40 ? '#00e676' : (droneInfo.battery > 20 ? '#ff9100' : '#ff3d5a');
            
            card.innerHTML = `
                <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px;">
                    <div style="font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 0.95rem; letter-spacing: 1.5px; color: var(--cyan);">${droneId}</div>
                    <span style="background: rgba(0,212,255,.12); color: var(--cyan); border: 1px solid rgba(0,212,255,.3); font-family: 'Share Tech Mono', monospace; font-size: 0.58rem; padding: 2px 7px; border-radius: 3px; text-transform: uppercase;">
                        ${droneInfo.state}
                    </span>
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-bottom: 8px;">
                    <div>
                        <div style="font-size: 0.58rem; text-transform: uppercase; letter-spacing: 1px; color: var(--text-sec); margin-bottom: 2px;">Pos</div>
                        <div style="font-family: 'Share Tech Mono', monospace; font-size: 0.75rem; color: var(--text-primary);">
                            (${droneInfo.pos[0].toFixed(1)}, ${droneInfo.pos[1].toFixed(1)})
                        </div>
                    </div>
                    <div>
                        <div style="font-size: 0.58rem; text-transform: uppercase; letter-spacing: 1px; color: var(--text-sec); margin-bottom: 2px;">Distance</div>
                        <div style="font-family: 'Share Tech Mono', monospace; font-size: 0.75rem; color: var(--teal);">
                            ${droneInfo.dist_to_surv}m
                        </div>
                    </div>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <span style="font-size: 0.58rem; color: var(--text-sec);">Battery</span>
                    <span style="font-family: 'Share Tech Mono', monospace; font-size: 0.68rem; color: ${batteryColor};">${droneInfo.battery.toFixed(1)}%</span>
                </div>
                <div style="height: 4px; background: rgba(255,255,255,.06); border-radius: 2px; overflow: hidden;">
                    <div style="height: 100%; background: linear-gradient(90deg, ${batteryColor}, ${batteryColor}); width: ${droneInfo.battery}%; border-radius: 2px; transition: width 0.6s ease;"></div>
                </div>
            `;
            
            container.appendChild(card);
        });
    }

    /**
     * Update audio pipeline panel
     */
    function updateAudioPanel(data) {
        if (!data.audio) return;

        document.getElementById('audio-ghdss').textContent = `${data.audio.ghdss_suppression_db || 0} dB gain`;
        document.getElementById('audio-doa').textContent = `${(data.audio.music_doa_deg || 0).toFixed(1)}°`;
        document.getElementById('audio-snr').textContent = `SNR: ${(data.audio.music_snr_db || 0).toFixed(1)} dB`;
        document.getElementById('audio-conf').textContent = (data.audio.pipeline_confidence || 0).toFixed(3);

        // Update VAD status
        const vadStatus = data.audio.vad_active ? 'ACTIVE' : 'INACTIVE';
        document.getElementById('vad-text').textContent = `VAD: ${vadStatus}`;
        document.getElementById('vad-dot').className = `vad-dot ${data.audio.vad_active ? 'vad-active' : 'vad-idle'}`;
    }

    /**
     * Update mission statistics
     */
    function updateMissionStats(data) {
        if (!data.rescue_stats) return;

        document.getElementById('stat-rescues').textContent = data.rescue_stats.total_rescues || 0;
        document.getElementById('stat-yolo').textContent = (data.rescue_stats.avg_yolo_conf * 100 || 0).toFixed(1) + '%';
        document.getElementById('stat-snr-avg').textContent = (data.rescue_stats.avg_snr_db || 0).toFixed(1) + ' dB';
        document.getElementById('stat-cov').textContent = (data.coverage_pct || 0).toFixed(1) + '%';
    }

    /**
     * Process GNN debug information and update mission log
     */
    function processGNNDebug(gnnDebug) {
        // Log audio locks
        if (gnnDebug.audio_locks && gnnDebug.audio_locks.length > 0) {
            gnnDebug.audio_locks.forEach(droneId => {
                // Only log if not already logged in this iteration (avoid duplicates)
                const recentAudioLog = missionLogEntries.find(e => 
                    e.type === 'audio' && e.droneId === droneId && 
                    Date.now() - Date.parse(e.timestamp) < 2000
                );
                if (!recentAudioLog) {
                    addMissionLogEntry('audio', droneId, '🎵 Audio lock acquired - tracking target', {
                        'locks_active': gnnDebug.audio_locks.length
                    });
                }
            });
        }

        // Log reroute activity
        if (gnnDebug.reroute_active && gnnDebug.reroute_active.length > 0) {
            gnnDebug.reroute_active.forEach(droneId => {
                const recentRerouteLog = missionLogEntries.find(e => 
                    e.type === 'debug' && e.droneId === droneId && e.message.includes('rerouting') &&
                    Date.now() - Date.parse(e.timestamp) < 2000
                );
                if (!recentRerouteLog) {
                    addMissionLogEntry('debug', droneId, '🔄 Rerouting to rescue site', {
                        'drones_rerouting': gnnDebug.reroute_active.length
                    });
                }
            });
        }
    }

    /**
     * Initialize dashboard on page load
     */
    function initDashboard() {
        initializeMap();
        document.getElementById('mission-log-container').innerHTML = '<div class="no-sim-msg waiting-pulse">Waiting for simulation events…</div>';
        
        // Start polling telemetry
        setInterval(fetchTelemetry, 500);
        
        // Fetch once immediately
        fetchTelemetry();
    }

    initDashboard();
});
