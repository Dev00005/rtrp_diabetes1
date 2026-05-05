document.addEventListener('DOMContentLoaded', () => {
    // Determine which page we are on
    const isHistoryPage = !!document.getElementById('historyBody');
    const isResultPage = !!document.getElementById('predictionResult') && typeof PREDICTION_ID !== 'undefined';
    const isIndexPage = !!document.getElementById('predictionForm');

    const form = document.getElementById('predictionForm');
    const genderSelect = document.getElementById('gender');
    const pregnanciesInput = document.getElementById('pregnancies');
    let shapChart = null;

    // Handle gender change
    if (genderSelect && pregnanciesInput) {
        genderSelect.addEventListener('change', () => {
            if (genderSelect.value === 'Male') {
                pregnanciesInput.value = 0;
                pregnanciesInput.disabled = true;
            } else {
                pregnanciesInput.disabled = false;
            }
        });
    }

    // Form submission (Index Page)
    if (form) {
        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(form);
            const data = Object.fromEntries(formData.entries());
            if (genderSelect.value === 'Male') data.pregnancies = 0;

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                const result = await response.json();
                if (result.status === 'success') {
                    // Redirect to the dedicated result page
                    window.location.href = `/result/${result.id}`;
                } else {
                    alert('Error: ' + (result.error || 'Something went wrong'));
                }
            } catch (error) {
                console.error('Error:', error);
                alert('Could not connect to the server');
            }
        });
    }

    // Loading Result Data (Result Page)
    if (isResultPage) {
        loadResultData(PREDICTION_ID);
    }

    async function loadResultData(id) {
        try {
            const response = await fetch(`/api/prediction/${id}`);
            const data = await response.json();
            renderResultPage(data);
        } catch (error) {
            console.error('Error loading result data:', error);
        }
    }

    function renderResultPage(data) {
        const riskLevelEl = document.getElementById('riskLevel');
        const predictionResultEl = document.getElementById('predictionResult');
        const probabilityFillEl = document.getElementById('probabilityFill');
        const probabilityTextEl = document.getElementById('probabilityText');
        const metricsGridEl = document.getElementById('metricsGrid');
        const generalAdviceEl = document.getElementById('generalAdvice');
        const preferListEl = document.getElementById('preferList');
        const avoidListEl = document.getElementById('avoidList');
        const displayNameEl = document.getElementById('displayName');
        const displayTokenEl = document.getElementById('displayToken');

        // Identity
        if (displayNameEl) displayNameEl.textContent = data.patient_name;
        if (displayTokenEl) displayTokenEl.textContent = data.token_number;

        // Status
        riskLevelEl.textContent = data.risk_level;
        riskLevelEl.className = `risk-badge ${data.risk_level.toLowerCase().replace(' ', '-')}`;
        predictionResultEl.textContent = `Diabetes Risk Assessment`;

        probabilityFillEl.style.width = `${data.risk_percentage}%`;
        probabilityTextEl.textContent = `Risk Probability: ${data.risk_percentage}%`;

        // Metrics Grid
        const metrics = [
            { label: 'Glucose', value: data.glucose, unit: 'mg/dL' },
            { label: 'BMI', value: data.bmi, unit: '' },
            { label: 'Blood Pressure', value: data.blood_pressure, unit: 'mm Hg' },
            { label: 'Insulin', value: data.insulin, unit: 'mu U/ml' },
            { label: 'Age', value: data.age, unit: 'Yrs' }
        ];

        metricsGridEl.innerHTML = metrics.map(m => `
            <div class="metric-item">
                <span class="m-label">${m.label}</span>
                <span class="m-value">${m.value} <small>${m.unit}</small></span>
            </div>
        `).join('');

        // Dietary
        generalAdviceEl.innerHTML = data.dietary.general.map(g => `<p>${g}</p>`).join('');
        preferListEl.innerHTML = data.dietary.prefer.map(p => `<li>${p}</li>`).join('');
        avoidListEl.innerHTML = data.dietary.avoid.map(a => `<li>${a}</li>`).join('');

        // SHAP Chart
        renderShapChart(data.feature_importance);
    }

    function renderShapChart(importanceData) {
        const chartCanvas = document.getElementById('shapChart');
        if (!chartCanvas) return;

        const ctx = chartCanvas.getContext('2d');
        if (shapChart) shapChart.destroy();

        const labels = importanceData.map(d => d.feature);
        const values = importanceData.map(d => d.importance);
        const colors = values.map(v => v > 0 ? 'rgba(239, 68, 68, 0.7)' : 'rgba(16, 185, 129, 0.7)');

        shapChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Impact Score',
                    data: values,
                    backgroundColor: colors,
                    borderWidth: 1
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: 'Contribution to Risk' } }
                }
            }
        });
    }

    // Load history (History Page)
    if (isHistoryPage) {
        fetchHistory();
    }

    async function fetchHistory() {
        try {
            const response = await fetch('/history');
            const data = await response.json();
            const historyBodyEl = document.getElementById('historyBody');
            historyBodyEl.innerHTML = '';
            data.forEach(item => {
                const row = document.createElement('tr');
                const riskClass = item.risk_level.toLowerCase().replace(' ', '-');
                row.innerHTML = `
                    <td><strong>${item.token_number}</strong></td>
                    <td>${item.patient_name}</td>
                    <td>${item.timestamp}</td>
                    <td><span class="risk-badge ${riskClass}" style="font-size: 0.8rem; padding: 0.2rem 0.5rem;">${item.risk_level}</span></td>
                    <td>${item.risk_percentage}%</td>
                    <td>
                        <button class="btn-pdf" onclick="showRecord(${item.id})">View</button>
                        <button class="btn-delete" onclick="deleteRecord(${item.id})">X</button>
                    </td>
                `;
                historyBodyEl.appendChild(row);
            });
        } catch (error) {
            console.error('Error fetching history:', error);
        }
    }

    window.showRecord = (id) => {
        window.location.href = `/result/${id}`;
    };

    window.downloadPdf = (id) => {
        window.location.href = `/generate-pdf/${id}`;
    };

    window.deleteRecord = async (id) => {
        if (confirm('Delete this assessment record?')) {
            await fetch(`/delete/${id}`, { method: 'DELETE' });
            fetchHistory();
        }
    };
});
