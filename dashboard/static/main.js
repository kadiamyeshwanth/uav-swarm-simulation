/*
* =================================================================================================
* main.js
*
* Core JavaScript for the UAV Swarm Operator Dashboard.
*
* Fetches live telemetry data every 500ms, updates all UI components,
* and renders the tactical map and performance charts using Chart.js.
* =================================================================================================
*/

document.addEventListener('DOMContentLoaded', () => {
    // Chart.js instances
    let swarmMap, rewardChart;

    // Chart configurations
    const swarmMapConfig = {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: 'Drones',
                    data: [],
                    backgroundColor: 'rgba(33, 150, 243, 0.8)',
                    pointStyle: 'triangle',
                    rotation: 0,
                    radius: 10,
                },
                {
                    label: 'Victim',
                    data: [],
                    backgroundColor: 'rgba(244, 67, 54, 1)',
                    pointStyle: 'crossRot',
                    radius: 12,
                    borderWidth: 3,
                },
                {
                    label: 'Home',
                    data: [],
                    backgroundColor: 'rgba(76, 175, 80, 1)',
                    pointStyle: 'rect',
                    radius: 8,
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    type: 'linear',
                    position: 'bottom',
                    min: -50,
                    max: 50,
                    grid: { color: 'rgba(255, 255, 255, 0.1)' },
                    ticks: { color: '#9e9e9e' },
                    title: { display: true, text: 'X (meters)', color: '#9e9e9e' }
                },
                y: {
                    min: -50,
                    max: 50,
                    grid: { color: 'rgba(255, 255, 255, 0.1)' },
                    ticks: { color: '#9e9e9e' },
                    title: { display: true, text: 'Y (meters)', color: '#9e9e9e' }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        color: '#e0e0e0',
                        font: { size: 12 }
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const label = context.dataset.label || '';
                            const point = context.raw;
                            return `${label}: (${point.x.toFixed(1)}, ${point.y.toFixed(1)})`;
                        }
                    }
                }
            }
        }
    };

    const rewardChartConfig = {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Cumulative Reward',
                data: [],
                borderColor: '#00e676',
                backgroundColor: 'rgba(0, 230, 118, 0.1)',
                fill: true,
                tension: 0.4,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { color: '#9e9e9e' }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.1)' },
                    ticks: { color: '#9e9e9e' },
                    beginAtZero: true
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    };

    /**
     * Initializes the charts on the canvas elements.
     */
    function initializeCharts() {
        const mapCtx = document.getElementById('swarmMap').getContext('2d');
        swarmMap = new Chart(mapCtx, swarmMapConfig);

        const rewardCtx = document.getElementById('rewardChart').getContext('2d');
        rewardChart = new Chart(rewardCtx, rewardChartConfig);
    }

    /**
     * Fetches telemetry data from the backend.
     */
    async function fetchTelemetry() {
        try {
            const response = await fetch('/telemetry');
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            const data = await response.json();
            updateDashboard(data);
        } catch (error) {
            console.error("Failed to fetch telemetry:", error);
            // Show disconnected status
            document.getElementById('sim-status-indicator').style.backgroundColor = '#f44336';
            document.getElementById('sim-status-text').textContent = 'DISCONNECTED';
        }
    }

    /**
     * Updates all UI components with new data.
     * @param {object} data - The telemetry data object.
     */
    function updateDashboard(data) {
        if (!data || !data.drones) {
            return;
        }

        // Update sim status
        document.getElementById('sim-status-indicator').style.backgroundColor = '#4caf50';
        document.getElementById('sim-status-text').textContent = 'SIM LIVE';

        // Update header stats
        document.getElementById('stat-episode').textContent = data.episode || 0;
        document.getElementById('stat-step').textContent = `${data.step || 0} / ${data.max_steps || 300}`;
        document.getElementById('stat-coverage').textContent = `${(data.coverage_pct || 0).toFixed(1)}%`;
        document.getElementById('stat-rescues').textContent = data.rescue_stats ? data.rescue_stats.total_rescues : 0;

        // Update drone status cards
        for (const droneId in data.drones) {
            const droneData = data.drones[droneId];
            const droneEl = document.getElementById(`drone-${droneId}`);
            if (droneEl) {
                droneEl.querySelector('.drone-pos').textContent = `(${droneData.pos[0]}, ${droneData.pos[1]})`;
                droneEl.querySelector('.drone-dist').textContent = `${droneData.dist_to_surv} m`;
                droneEl.querySelector('.drone-doa').textContent = `${droneData.doa_deg}°`;
                droneEl.querySelector('.drone-battery-percent').textContent = `${droneData.battery}%`;
                droneEl.querySelector('.drone-battery-bar-inner').style.width = `${droneData.battery}%`;
                
                const statusTag = droneEl.querySelector('.drone-status-tag');
                statusTag.textContent = droneData.state;
                statusTag.className = 'drone-status-tag'; // Reset classes
                statusTag.classList.add(`status-${droneData.state.toLowerCase().replace('_', '-')}`);
            }
        }

        // Update audio pipeline
        if (data.audio) {
            document.getElementById('ghdss-val').textContent = `${data.audio.ghdss_suppression_db.toFixed(1)} dB`;
            document.getElementById('music-doa-val').textContent = `${data.audio.music_doa_deg.toFixed(1)}° bearing`;
            document.getElementById('music-snr-val').textContent = `SNR: ${data.audio.music_snr_db.toFixed(1)} dB`;
            
            const needle = document.getElementById('doa-needle');
            if (needle) {
                needle.style.transform = `rotate(${data.audio.music_doa_deg}deg)`;
            }
        }

        // Update mission stats
        if (data.rescue_stats) {
            document.getElementById('stat-total-rescues').textContent = data.rescue_stats.total_rescues;
            document.getElementById('stat-avg-yolo').textContent = `${(data.rescue_stats.avg_yolo_conf * 100).toFixed(1)}%`;
        }

        // Update charts
        updateSwarmMap(data);
        updateRewardChart(data);
    }

    /**
     * Updates the swarm map with new positions.
     * @param {object} data - The telemetry data object.
     */
    function updateSwarmMap(data) {
        const dronePositions = Object.values(data.drones).map(d => ({ x: d.pos[0], y: d.pos[1] }));
        swarmMap.data.datasets[0].data = dronePositions;

        if (data.survivor_pos) {
            swarmMap.data.datasets[1].data = [{ x: data.survivor_pos[0], y: data.survivor_pos[1] }];
        }
        
        // Assuming home is at (0,0) if not specified
        const homePos = data.home_pos || { x: 0, y: 0 };
        swarmMap.data.datasets[2].data = [homePos];

        swarmMap.update('none'); // 'none' for no animation
    }

    /**
     * Updates the reward chart.
     * @param {object} data - The telemetry data object.
     */
    function updateRewardChart(data) {
        // This part is tricky as reward is not directly in telemetry.
        // For a real implementation, this would need to be added.
        // We'll simulate it for now.
        if (rewardChart.data.labels.length > 50) {
            rewardChart.data.labels.shift();
            rewardChart.data.datasets[0].data.shift();
        }
        rewardChart.data.labels.push(data.step);
        // Placeholder for reward data
        const lastReward = rewardChart.data.datasets[0].data.slice(-1)[0] || 0;
        rewardChart.data.datasets[0].data.push(lastReward + (Math.random() - 0.45)); 

        rewardChart.update('none');
    }

    // --- Initialization ---
    initializeCharts();
    // Start polling for data
    setInterval(fetchTelemetry, 500);
});
