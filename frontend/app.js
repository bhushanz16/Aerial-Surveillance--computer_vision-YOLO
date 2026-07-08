const API_URL = "http://127.0.0.1:8000";

const modeRadios = document.querySelectorAll('input[name="mode"]');
const fileGroup = document.getElementById('fileInputGroup');
const rtspGroup = document.getElementById('rtspInputGroup');
const form = document.getElementById('streamForm');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const videoFeed = document.getElementById('videoFeed');
const videoPlaceholder = document.getElementById('videoPlaceholder');
const statusIndicator = document.getElementById('statusIndicator');
const eventsContainer = document.getElementById('eventsContainer');

let eventPollingInterval = null;
let fpsPollingInterval   = null;
let seenEventIds = new Set();

// Toggle inputs based on mode
modeRadios.forEach(radio => {
    radio.addEventListener('change', (e) => {
        if (e.target.value === 'file') {
            fileGroup.style.display = 'block';
            rtspGroup.style.display = 'none';
        } else {
            fileGroup.style.display = 'none';
            rtspGroup.style.display = 'block';
        }
    });
});

// Start Stream
form.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const mode = document.querySelector('input[name="mode"]:checked').value;
    const zone = document.getElementById('zoneInput').value;
    const fps = document.getElementById('fpsInput').value;
    
    const formData = new FormData();
    formData.append('zone', zone);
    if (fps) {
        formData.append('fps', fps);
    }
    
    if (mode === 'file') {
        const fileInput = document.getElementById('videoFile');
        if (!fileInput.files[0]) {
            alert('Please select a video file.');
            return;
        }
        formData.append('file', fileInput.files[0]);
    } else {
        const rtspUrl = document.getElementById('rtspUrl').value;
        if (!rtspUrl) {
            alert('Please enter an RTSP URL.');
            return;
        }
        formData.append('rtsp_url', rtspUrl);
    }
    
    try {
        startBtn.disabled = true;
        startBtn.textContent = "Starting...";
        
        const response = await fetch(`${API_URL}/start_stream`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error(await response.text());
        }
        
        // UI Updates
        startBtn.style.display = 'none';
        stopBtn.style.display = 'block';
        videoPlaceholder.style.display = 'none';
        videoFeed.style.display = 'block';
        
        // Show FPS badge
        document.getElementById('fpsBadge').style.display = 'block';

        // Connect MJPEG Stream
        videoFeed.src = `${API_URL}/video_feed?t=${new Date().getTime()}`;
        
        // Update Status
        statusIndicator.innerHTML = `
            <div style="width: 10px; height: 10px; border-radius: 50%; background: #22c55e;"></div>
            Stream Active
        `;
        
        // Start polling events & FPS
        eventsContainer.innerHTML = '';
        seenEventIds.clear();
        eventPollingInterval = setInterval(pollEvents, 1000);
        fpsPollingInterval   = setInterval(pollFps,    500);
        
    } catch (err) {
        alert("Error starting stream: " + err.message);
        startBtn.disabled = false;
        startBtn.textContent = "Start Surveillance Stream";
    }
});

// Stop Stream
stopBtn.addEventListener('click', async () => {
    try {
        await fetch(`${API_URL}/stop_stream`, { method: 'POST' });
    } catch(e) {
        console.error(e);
    }
    
    // UI Updates
    stopBtn.style.display = 'none';
    startBtn.style.display = 'block';
    startBtn.disabled = false;
    startBtn.textContent = "Start Surveillance Stream";
    
    videoFeed.src = "";
    videoFeed.style.display = 'none';
    videoPlaceholder.style.display = 'flex';
    document.getElementById('fpsBadge').style.display = 'none';
    document.getElementById('fpsValue').textContent = '--';
    
    statusIndicator.innerHTML = `
        <div style="width: 10px; height: 10px; border-radius: 50%; background: var(--text-muted);"></div>
        Disconnected
    `;
    
    clearInterval(eventPollingInterval);
    clearInterval(fpsPollingInterval);
});

// Poll FPS from backend
async function pollFps() {
    try {
        const res  = await fetch(`${API_URL}/fps`);
        const data = await res.json();
        const fps  = data.fps || 0;
        const el   = document.getElementById('fpsValue');
        const badge = document.getElementById('fpsBadge');
        el.textContent = fps.toFixed(1);
        // Color-code: green >= 25, amber >= 15, red < 15
        if (fps >= 25)      badge.style.color = '#00dc50';
        else if (fps >= 15) badge.style.color = '#f59e0b';
        else                badge.style.color = '#ef4444';
    } catch(e) {}
}

// Poll Events from Backend
async function pollEvents() {
    try {
        const response = await fetch(`${API_URL}/events`);
        const data = await response.json();
        
        const events = data.events || [];
        
        // Render new events
        events.forEach((ev, idx) => {
            // Create a unique ID for the event based on track_id and entry time
            const uid = `${ev.track_id}-${ev.entry_timestamp}`;
            if (!seenEventIds.has(uid)) {
                seenEventIds.add(uid);
                renderEvent(ev);
            }
        });
        
    } catch(err) {
        console.error("Failed to poll events:", err);
    }
}

function renderEvent(ev) {
    const card = document.createElement('div');
    card.className = 'event-card';
    
    // Icon (first letter of class)
    const icon = document.createElement('div');
    icon.className = 'event-icon';
    icon.textContent = ev.class_name.charAt(0).toUpperCase();
    
    // Details
    const details = document.createElement('div');
    details.className = 'event-details';
    
    const title = document.createElement('div');
    title.className = 'event-title';
    title.textContent = `${ev.class_name} (ID: ${ev.track_id})`;
    
    const meta = document.createElement('div');
    meta.className = 'event-meta';
    
    const status = ev.exit_timestamp ? "Exited" : "In Zone";
    meta.textContent = `Entered @ ${ev.entry_timestamp}s • ${status}`;
    
    details.appendChild(title);
    details.appendChild(meta);
    
    // Dwell Time
    const dwell = document.createElement('div');
    dwell.className = 'event-dwell';
    dwell.textContent = ev.exit_timestamp ? `${ev.dwell_seconds}s` : 'Active';
    if (!ev.exit_timestamp) {
        dwell.style.color = '#ef4444'; // Red if still active
    }
    
    card.appendChild(icon);
    card.appendChild(details);
    card.appendChild(dwell);
    
    // Insert at top
    eventsContainer.insertBefore(card, eventsContainer.firstChild);
}

// Initial Health Check
async function checkHealth() {
    try {
        const res = await fetch(`${API_URL}/health`);
        const data = await res.json();
        if (data.status === 'healthy') {
            statusIndicator.innerHTML = `
                <div style="width: 10px; height: 10px; border-radius: 50%; background: #eab308;"></div>
                Backend Ready (ONNX: ${data.onnx_loaded})
            `;
        }
    } catch(e) {
        statusIndicator.innerHTML = `
            <div style="width: 10px; height: 10px; border-radius: 50%; background: #ef4444;"></div>
            Backend Offline
        `;
    }
}

checkHealth();
