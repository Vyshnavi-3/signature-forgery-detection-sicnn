const API_URL = 'http://localhost:8000/compare';

// Elements
const fileA = document.getElementById('file-a');
const fileB = document.getElementById('file-b');
const dropA = document.getElementById('drop-zone-a');
const dropB = document.getElementById('drop-zone-b');
const previewA = document.getElementById('preview-a');
const previewB = document.getElementById('preview-b');
const placeholderA = document.getElementById('placeholder-a');
const placeholderB = document.getElementById('placeholder-b');
const removeA = document.getElementById('remove-a');
const removeB = document.getElementById('remove-b');

const thresholdSlider = document.getElementById('threshold');
const thresholdVal = document.getElementById('threshold-val');
const compareBtn = document.getElementById('compare-btn');
const spinner = document.getElementById('spinner');
const btnText = document.getElementById('btn-text');

const resultContainer = document.getElementById('result-container');
const resultCard = document.getElementById('result-card');
const verdictElem = document.getElementById('verdict');
const scoreValElem = document.getElementById('score-val');
const usedThresholdElem = document.getElementById('used-threshold-val');

const errorToast = document.getElementById('error-toast');
const errorMsg = document.getElementById('error-msg');

let currentFileA = null;
let currentFileB = null;

// --- Threshold Slider ---
thresholdSlider.addEventListener('input', (e) => {
    thresholdVal.textContent = parseFloat(e.target.value).toFixed(2);
});

// --- File Handling Functions ---
function handleFileSelect(file, identifier) {
    if (!file || !file.type.startsWith('image/')) {
        showError('Please select a valid image file.');
        return;
    }

    const preview = identifier === 'A' ? previewA : previewB;
    const placeholder = identifier === 'A' ? placeholderA : placeholderB;
    const removeBtn = identifier === 'A' ? removeA : removeB;

    if (identifier === 'A') currentFileA = file;
    else currentFileB = file;

    const reader = new FileReader();
    reader.onload = (e) => {
        preview.src = e.target.result;
        preview.classList.remove('hidden');
        removeBtn.classList.remove('hidden');
        placeholder.classList.add('hidden');
        updateCompareButton();
    };
    reader.readAsDataURL(file);
}

function removeFile(identifier, e) {
    e.stopPropagation(); // Prevents triggering the file input click
    const preview = identifier === 'A' ? previewA : previewB;
    const placeholder = identifier === 'A' ? placeholderA : placeholderB;
    const removeBtn = identifier === 'A' ? removeA : removeB;
    const input = identifier === 'A' ? fileA : fileB;

    if (identifier === 'A') currentFileA = null;
    else currentFileB = null;

    input.value = '';
    preview.src = '';
    preview.classList.add('hidden');
    removeBtn.classList.add('hidden');
    placeholder.classList.remove('hidden');
    
    // Hide result if we remove an image
    hideResult();
    updateCompareButton();
}

function updateCompareButton() {
    if (currentFileA && currentFileB) {
        compareBtn.disabled = false;
    } else {
        compareBtn.disabled = true;
    }
}

// --- Event Listeners: Click & Change ---
dropA.addEventListener('click', () => fileA.click());
dropB.addEventListener('click', () => fileB.click());

fileA.addEventListener('change', (e) => handleFileSelect(e.target.files[0], 'A'));
fileB.addEventListener('change', (e) => handleFileSelect(e.target.files[0], 'B'));

removeA.addEventListener('click', (e) => removeFile('A', e));
removeB.addEventListener('click', (e) => removeFile('B', e));

// --- Event Listeners: Drag and Drop ---
[dropA, dropB].forEach(dropZone => {
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('border-primary', 'bg-slate-800/60');
    });
    ['dragleave', 'dragend'].forEach(type => {
        dropZone.addEventListener(type, (e) => {
            e.preventDefault();
            dropZone.classList.remove('border-primary', 'bg-slate-800/60');
        });
    });
});

dropA.addEventListener('drop', (e) => {
    e.preventDefault();
    dropA.classList.remove('border-primary', 'bg-slate-800/60');
    if(e.dataTransfer.files.length) handleFileSelect(e.dataTransfer.files[0], 'A');
});

dropB.addEventListener('drop', (e) => {
    e.preventDefault();
    dropB.classList.remove('border-primary', 'bg-slate-800/60');
    if(e.dataTransfer.files.length) handleFileSelect(e.dataTransfer.files[0], 'B');
});

// --- UI Helpers ---
function showError(msg) {
    errorMsg.textContent = msg;
    errorToast.classList.remove('translate-y-20', 'opacity-0');
    setTimeout(() => {
        errorToast.classList.add('translate-y-20', 'opacity-0');
    }, 4000);
}

function setLoading(isLoading) {
    compareBtn.disabled = isLoading;
    if (isLoading) {
        spinner.classList.remove('hidden');
        btnText.textContent = "Analyzing...";
        hideResult();
    } else {
        spinner.classList.add('hidden');
        btnText.textContent = "Compare Signatures";
    }
}

function hideResult() {
    resultContainer.classList.add('max-h-0', 'opacity-0');
    resultContainer.classList.remove('max-h-screen');
}

function showResult(data) {
    const isSimilar = data.result === "Similar";
    
    // Style verdict
    verdictElem.textContent = data.result;
    if (isSimilar) {
        verdictElem.className = 'text-4xl font-black mb-4 text-emerald-400';
        resultCard.className = 'glass rounded-2xl p-8 max-w-2xl mx-auto text-center border-t-4 border-emerald-500 shadow-emerald-900/20';
    } else {
        verdictElem.className = 'text-4xl font-black mb-4 text-rose-500';
        resultCard.className = 'glass rounded-2xl p-8 max-w-2xl mx-auto text-center border-t-4 border-rose-500 shadow-rose-900/20';
    }

    scoreValElem.textContent = (data.similarity_score * 100).toFixed(1) + '%';
    usedThresholdElem.textContent = data.threshold_used;

    // Animate in
    resultContainer.classList.remove('max-h-0', 'opacity-0');
    resultContainer.classList.add('max-h-screen');
}

// --- API Call ---
compareBtn.addEventListener('click', async () => {
    if (!currentFileA || !currentFileB) return;

    setLoading(true);

    const formData = new FormData();
    formData.append('imageA', currentFileA);
    formData.append('imageB', currentFileB);
    formData.append('threshold', thresholdSlider.value);

    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || 'Failed to compare signatures');
        }

        const data = await response.json();
        showResult(data);
        
    } catch (error) {
        console.error('Error:', error);
        showError(error.message);
    } finally {
        setLoading(false);
    }
});

// Initialize button state
updateCompareButton();
