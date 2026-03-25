/* API Configuration */
const API_BASE_URL = 'http://localhost:5000/api';

/* Utility Functions */
function showSpinner(show = true) {
    const spinner = document.getElementById('spinner');
    spinner.style.display = show ? 'flex' : 'none';
}

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    
    const container = document.getElementById('toastContainer');
    container.appendChild(toast);
    
    setTimeout(() => {
        toast.style.animation = 'toastSlide 0.3s ease reverse';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

/* Model Info Loading */
async function loadModelInfo() {
    try {
        const response = await fetch(`${API_BASE_URL}/model-info`);
        if (!response.ok) throw new Error('Failed to load model info');
        
        const data = await response.json();
        
        // Update header
        document.querySelector('.status').textContent = 
            `Model: ${data.model_type.toUpperCase()} | Device: ${data.device}`;
        
        // Update insights tab
        document.getElementById('detailModelType').textContent = data.model_type;
        document.getElementById('detailParameters').textContent = 
            new Intl.NumberFormat().format(data.parameters);
        document.getElementById('detailDevice').textContent = data.device;
        document.getElementById('detailThreshold').textContent = 
            (data.threshold * 100).toFixed(1) + '%';
        
    } catch (error) {
        console.error('Error loading model info:', error);
        document.querySelector('.status').textContent = 'Model: Not Available';
        showToast('⚠️ Model not available. Please train the model first.', 'error');
    }
}

/* Training History Loading */
async function loadTrainingHistory() {
    try {
        const response = await fetch(`${API_BASE_URL}/training-history`);
        if (!response.ok) throw new Error('No training history');
        
        const history = await response.json();
        
        // Create chart
        const ctx = document.getElementById('trainingChart');
        if (ctx) {
            new Chart(ctx, {
                type: 'line',
                data: {
                    labels: Array.from({length: history.train_losses.length}, (_, i) => i + 1),
                    datasets: [
                        {
                            label: 'Train Loss',
                            data: history.train_losses,
                            borderColor: '#2563eb',
                            tension: 0.3,
                            fill: false
                        },
                        {
                            label: 'Val Loss',
                            data: history.val_losses,
                            borderColor: '#ef4444',
                            tension: 0.3,
                            fill: false
                        },
                        {
                            label: 'Val AUC',
                            data: history.val_aucs,
                            borderColor: '#10b981',
                            tension: 0.3,
                            fill: false,
                            yAxisID: 'y1'
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    plugins: {
                        legend: { position: 'top' }
                    },
                    scales: {
                        y: {
                            type: 'linear',
                            position: 'left',
                            title: { display: true, text: 'Loss' }
                        },
                        y1: {
                            type: 'linear',
                            position: 'right',
                            title: { display: true, text: 'AUC' },
                            min: 0,
                            max: 1
                        }
                    }
                }
            });
        }
    } catch (error) {
        console.log('Training history not available:', error);
    }
}

/* Single Prediction */
async function makePrediction() {
    const formData = new FormData(document.getElementById('predictionForm'));
    const data = {
        time_in_hospital: parseInt(formData.get('time_in_hospital')),
        num_lab_procedures: parseInt(formData.get('num_lab_procedures')),
        num_procedures: parseInt(formData.get('num_procedures')),
        num_medications: parseInt(formData.get('num_medications')),
        number_diagnoses: parseInt(formData.get('number_diagnoses')),
        number_inpatient: parseInt(formData.get('number_inpatient')),
        number_outpatient: parseInt(formData.get('number_outpatient')),
        number_emergency: parseInt(formData.get('number_emergency'))
    };
    
    showSpinner(true);
    
    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        
        if (!response.ok) throw new Error('Prediction failed');
        
        const result = await response.json();
        displayPredictionResult(result);
        showToast('✅ Prediction completed successfully!', 'success');
        
    } catch (error) {
        console.error('Error:', error);
        showToast('❌ Prediction failed: ' + error.message, 'error');
    } finally {
        showSpinner(false);
    }
}

function displayPredictionResult(result) {
    const probability = (result.probability * 100).toFixed(1);
    const confidence = (result.confidence * 100).toFixed(1);
    
    // Update results
    document.getElementById('probability').textContent = probability + '%';
    document.getElementById('confidence').textContent = confidence + '%';
    
    // Set risk badge
    const badge = document.getElementById('riskLevelBadge');
    badge.className = `risk-badge ${result.risk_level.toLowerCase()}`;
    badge.textContent = '🔴 ' + result.risk_level + ' Risk';
    
    // Set recommendation
    const recommendation = {
        'High': '⚠️ Patient has high readmission risk. Consider early discharge planning, close follow-up, and home health services.',
        'Medium': '📋 Patient has moderate readmission risk. Standard discharge planning and routine follow-up recommended.',
        'Low': '✅ Patient has low readmission risk. Standard post-discharge care sufficient.'
    };
    
    document.getElementById('recommendation').textContent = 
        recommendation[result.risk_level] || 'Unable to generate recommendation';
    
    // Draw gauge chart
    drawRiskGauge(result.probability);
    
    // Show results
    document.getElementById('resultsContainer').style.display = 'block';
}

function drawRiskGauge(probability) {
    const ctx = document.getElementById('riskGauge');
    
    // Destroy existing chart if any
    if (window.riskGaugeChart) {
        window.riskGaugeChart.destroy();
    }
    
    // Create doughnut chart as gauge
    window.riskGaugeChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Risk', 'Safe'],
            datasets: [{
                data: [probability * 100, (1 - probability) * 100],
                backgroundColor: [
                    probability > 0.7 ? '#ef4444' : (probability > 0.4 ? '#f59e0b' : '#10b981'),
                    '#e5e7eb'
                ],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { display: false },
                tooltip: { enabled: false },
                datalabels: { display: false }
            },
            cutout: '70%'
        }
    });
    
    // Add center text
    ctx.parentNode.style.position = 'relative';
    const percentText = Math.round(probability * 100) + '%';
    // Note: Chart.js doesn't have built-in center text, so we'll style via CSS if needed
}

/* Batch Upload */
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');

uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = '#2563eb';
    uploadArea.style.backgroundColor = 'rgba(37, 99, 235, 0.05)';
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.style.borderColor = '#e5e7eb';
    uploadArea.style.backgroundColor = '#f9fafb';
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        fileInput.files = files;
        handleFileUpload();
    }
});

fileInput.addEventListener('change', handleFileUpload);

async function handleFileUpload() {
    const file = fileInput.files[0];
    if (!file) return;
    
    if (!file.name.endsWith('.csv')) {
        showToast('❌ Please upload a CSV file', 'error');
        return;
    }
    
    showSpinner(true);
    
    try {
        const formData = new FormData();
        formData.append('file', file);
        
        const response = await fetch(`${API_BASE_URL}/batch-predict`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) throw new Error('Batch prediction failed');
        
        const result = await response.json();
        displayBatchResults(result);
        showToast('✅ Batch analysis completed!', 'success');
        
    } catch (error) {
        console.error('Error:', error);
        showToast('❌ Batch analysis failed: ' + error.message, 'error');
    } finally {
        showSpinner(false);
    }
}

function displayBatchResults(result) {
    // Update stats
    document.getElementById('totalSamples').textContent = result.total_samples;
    document.getElementById('highRiskCount').textContent = result.high_risk_count;
    document.getElementById('mediumRiskCount').textContent = result.medium_risk_count;
    document.getElementById('lowRiskCount').textContent = result.low_risk_count;
    
    // Create distribution chart
    const ctx = document.getElementById('riskDistrictChart');
    if (window.riskChart) {
        window.riskChart.destroy();
    }
    
    window.riskChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['High Risk', 'Medium Risk', 'Low Risk'],
            datasets: [{
                label: 'Number of Patients',
                data: [result.high_risk_count, result.medium_risk_count, result.low_risk_count],
                backgroundColor: ['#ef4444', '#f59e0b', '#10b981'],
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            plugins: { legend: { display: false } },
            scales: { y: { beginAtZero: true } }
        }
    });
    
    // Populate predictions table
    const tableBody = document.getElementById('tableBody');
    tableBody.innerHTML = '';
    
    // Sort by probability descending and take top 10
    result.predictions
        .sort((a, b) => b.probability - a.probability)
        .slice(0, 10)
        .forEach(pred => {
            const row = document.createElement('tr');
            row.innerHTML = `
                <td>${pred.patient_id}</td>
                <td>${(pred.probability * 100).toFixed(1)}%</td>
                <td><span class="risk-badge ${pred.risk_level.toLowerCase()}">${pred.risk_level}</span></td>
            `;
            tableBody.appendChild(row);
        });
    
    document.getElementById('batchResultsContainer').style.display = 'block';
}

/* Tab Navigation */
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const tabName = btn.dataset.tab;
        
        // Hide all tabs
        document.querySelectorAll('.tab-content').forEach(tab => {
            tab.classList.remove('active');
        });
        
        // Remove active from all buttons
        document.querySelectorAll('.tab-btn').forEach(b => {
            b.classList.remove('active');
        });
        
        // Show selected tab and mark button active
        document.getElementById(tabName).classList.add('active');
        btn.classList.add('active');
    });
});

/* Event Listeners */
document.getElementById('predictBtn').addEventListener('click', makePrediction);
document.getElementById('resetBtn').addEventListener('click', () => {
    document.getElementById('predictionForm').reset();
    document.getElementById('resultsContainer').style.display = 'none';
});

document.getElementById('uploadBtn').addEventListener('click', () => {
    if (fileInput.files.length === 0) {
        showToast('❌ Please select a file', 'error');
    } else {
        handleFileUpload();
    }
});

/* Initialization */
document.addEventListener('DOMContentLoaded', () => {
    loadModelInfo();
    loadTrainingHistory();
});
