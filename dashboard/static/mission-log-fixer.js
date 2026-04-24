/**
 * MISSION_LOG_FIXER.js
 * =====================
 * Ensures mission log properly displays rescue events from dashboard backend
 * 
 * Add this to index.html before closing </body> tag to enable mission log polling
 */

(function() {
  'use strict';
  
  const MISSION_LOG_ID = 'mission-log-container';
  const POLL_INTERVAL = 2000;  // Check every 2 seconds
  const MAX_ENTRIES = 50;
  
  let lastMissionCount = 0;
  let displayedPackages = new Set();
  
  /**
   * Fetch mission/rescue packages from the server
   */
  async function fetchMissions() {
    try {
      const response = await fetch('/api/missions');
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      
      const missions = await response.json();
      if (missions && missions.length > 0) {
        updateMissionLog(missions);
      }
    } catch (error) {
      console.error('Error fetching missions:', error);
    }
  }
  
  /**
   * Update mission log display with new rescue packages
   */
  function updateMissionLog(missions) {
    const container = document.getElementById(MISSION_LOG_ID);
    if (!container) return;
    
    // Show entries for new missions since last check
    const newMissions = missions.filter(m => !displayedPackages.has(m.package_id));
    
    newMissions.forEach(mission => {
      const entry = createMissionLogEntry(mission);
      container.insertBefore(entry, container.firstChild);
      displayedPackages.add(mission.package_id);
    });
    
    // Trim to max entries
    while (container.children.length > MAX_ENTRIES) {
      container.removeChild(container.lastChild);
    }
    
    // Update statistics
    if (missions.length > 0) {
      updateMissionStats(missions);
    }
  }
  
  /**
   * Create HTML element for mission log entry
   */
  function createMissionLogEntry(mission) {
    const entry = document.createElement('div');
    entry.className = 'log-entry rescue';
    
    const survivor = mission.survivor || {};
    const detection = mission.detection || {};
    
    const timestampDate = mission.timestamp_utc ? 
      new Date(mission.timestamp_utc).toLocaleTimeString() : 
      new Date().toLocaleTimeString();
    
    entry.innerHTML = `
      <div style="display: flex; gap: 8px; align-items: flex-start;">
        <div style="font-size: 1.2rem; min-width: 24px;">✅</div>
        <div style="flex: 1; min-width: 0;">
          <div style="color: var(--text-sec); font-size: 0.58rem; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 2px;">
            ${timestampDate} · ${mission.drone_id} · Episode ${mission.episode}
          </div>
          <div style="font-size: 0.7rem; color: var(--green); font-weight: 500; margin-bottom: 4px;">
            🎯 RESCUE CONFIRMED AT (${survivor.x_m || '?'}, ${survivor.y_m || '?'})
          </div>
          <div style="display: flex; gap: 6px; flex-wrap: wrap;">
            <span style="font-family: 'Share Tech Mono', monospace; font-size: 0.58rem; padding: 1px 5px; border-radius: 3px; background: rgba(0,230,118,.1); color: var(--green);">
              YOLO: ${((detection.yolo_confidence || 0) * 100).toFixed(1)}%
            </span>
            <span style="font-family: 'Share Tech Mono', monospace; font-size: 0.58rem; padding: 1px 5px; border-radius: 3px; background: rgba(0,255,204,.1); color: var(--teal);">
              DoA: ${(survivor.doa_deg || 0).toFixed(1)}°
            </span>
            <span style="font-family: 'Share Tech Mono', monospace; font-size: 0.58rem; padding: 1px 5px; border-radius: 3px; background: rgba(0,212,255,.1); color: var(--cyan);">
              SNR: ${((mission.audio?.snr_db) || 0).toFixed(1)} dB
            </span>
          </div>
          ${mission.image ? `
            <div style="margin-top: 4px; font-size: 0.58rem; color: var(--text-sec);">
              📸 Evidence saved: ${mission.image}
            </div>
          ` : ''}
        </div>
      </div>
    `;
    
    return entry;
  }
  
  /**
   * Update mission statistics in the stats block
   */
  function updateMissionStats(missions) {
    const totalRescues = missions.length;
    
    // Calculate averages
    const yoloScores = missions
      .map(m => m.detection?.yolo_confidence || 0)
      .filter(v => v > 0);
    
    const snrValues = missions
      .map(m => m.audio?.snr_db || 0)
      .filter(v => v > 0);
    
    const avgYolo = yoloScores.length > 0 ? 
      (yoloScores.reduce((a, b) => a + b, 0) / yoloScores.length) : 0;
    
    const avgSnr = snrValues.length > 0 ? 
      (snrValues.reduce((a, b) => a + b, 0) / snrValues.length) : 0;
    
    // Update stat blocks
    const statRescues = document.getElementById('stat-rescues');
    if (statRescues) statRescues.textContent = totalRescues;
    
    const statYolo = document.getElementById('stat-yolo');
    if (statYolo) statYolo.textContent = (avgYolo * 100).toFixed(1) + '%';
    
    const statSnr = document.getElementById('stat-snr-avg');
    if (statSnr) statSnr.textContent = avgSnr.toFixed(1) + ' dB';
    
    // Also update header
    const headerRescues = document.getElementById('h-rescues');
    if (headerRescues) headerRescues.textContent = totalRescues;
  }
  
  /**
   * Initialize mission log polling
   */
  function init() {
    // Fetch once on init
    fetchMissions();
    
    // Then poll periodically
    setInterval(fetchMissions, POLL_INTERVAL);
  }
  
  // Start when DOM is ready
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
