const orb = document.getElementById('orb');
const statusText = document.getElementById('status-text');
const probValue = document.getElementById('prob-value');
const progressBar = document.getElementById('progress-bar');
const card = document.querySelector('.glass-card');

let isDetectionActive = false;
let detectionTimeout = null;

async function fetchStatus() {
    try {
        const response = await fetch('/status');
        if (!response.ok) throw new Error('Network response was not ok');
        const data = await response.json();
        
        const prob = (data.hey_probability * 100).toFixed(1);
        const isDetected = data.is_detected;
        
        probValue.innerText = `${prob}%`;
        progressBar.style.width = `${Math.min(prob, 100)}%`;
        
        if (isDetected) {
            triggerDetection(prob);
        } else if (!isDetectionActive) {
            resetToIdle(prob);
        }
        
    } catch (error) {
        // Silently fail if server is unreachable
    }
}

function triggerDetection(prob) {
    if (isDetectionActive) {
        probValue.innerText = `${prob}%`;
        return;
    }
    
    isDetectionActive = true;
    
    orb.className = 'orb detected';
    statusText.innerText = 'Keyword Detected!! 🚀';
    statusText.style.color = '#10b981';
    progressBar.classList.add('detected');
    card.style.borderColor = 'rgba(16, 185, 129, 0.4)';
    card.style.boxShadow = '0 25px 50px -12px rgba(16, 185, 129, 0.3)';
    
    if (detectionTimeout) clearTimeout(detectionTimeout);
    detectionTimeout = setTimeout(() => {
        isDetectionActive = false;
        resetToIdle();
    }, 2500); // Keep detected state for 2.5 seconds
}

function resetToIdle() {
    orb.className = 'orb idle';
    statusText.innerText = 'Listening...';
    statusText.style.color = '#f8fafc';
    progressBar.classList.remove('detected');
    card.style.borderColor = 'rgba(255, 255, 255, 0.1)';
    card.style.boxShadow = '0 25px 50px -12px rgba(0, 0, 0, 0.5)';
}

// Poll the server every 100ms
setInterval(fetchStatus, 100);
