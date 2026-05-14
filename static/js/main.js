const uploadBox        = document.getElementById('uploadBox');
const fileInput        = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const previewImage     = document.getElementById('previewImage');
const removeBtn        = document.getElementById('removeBtn');
const predictBtn       = document.getElementById('predictBtn');
const btnText          = document.getElementById('btnText');
const btnLoader        = document.getElementById('btnLoader');
const resultSection    = document.getElementById('resultSection');
const errorBox         = document.getElementById('errorBox');
const errorText        = document.getElementById('errorText');

let selectedFile = null;

// Open file picker when upload box is clicked
uploadBox.addEventListener('click', function () {
    fileInput.click();
});

fileInput.addEventListener('change', function () {
    if (this.files && this.files[0]) {
        handleFile(this.files[0]);
    }
});

// Drag and drop support
uploadBox.addEventListener('dragover', function (e) {
    e.preventDefault();
    uploadBox.classList.add('drag-over');
});

uploadBox.addEventListener('dragleave', function () {
    uploadBox.classList.remove('drag-over');
});

uploadBox.addEventListener('drop', function (e) {
    e.preventDefault();
    uploadBox.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showError('Please select an image file (PNG or JPG).');
        return;
    }

    selectedFile = file;

    // Show image preview using FileReader
    const reader = new FileReader();
    reader.onload = function (e) {
        previewImage.src = e.target.result;
        uploadBox.style.display = 'none';
        previewContainer.style.display = 'block';
    };
    reader.readAsDataURL(file);

    predictBtn.disabled = false;
    hideError();
    resultSection.style.display = 'none';
}

removeBtn.addEventListener('click', resetToUpload);

function resetToUpload() {
    selectedFile          = null;
    fileInput.value       = '';
    previewImage.src      = '';
    previewContainer.style.display = 'none';
    uploadBox.style.display        = 'block';
    predictBtn.disabled   = true;
    hideError();
    resultSection.style.display = 'none';
}

// Send image to Flask and get prediction
predictBtn.addEventListener('click', function () {
    if (!selectedFile) return;

    btnText.style.display   = 'none';
    btnLoader.style.display = 'inline-block';
    predictBtn.disabled     = true;
    hideError();

    const formData = new FormData();
    formData.append('file', selectedFile);

const controller = new AbortController();
const timeout = setTimeout(() => controller.abort(), 15000);

fetch('/predict', {
    method: 'POST',
    body: formData,
    signal: controller.signal
})
    .then(response => response.json())
    .then(data => {
        clearTimeout(timeout);
        btnText.style.display   = 'inline';
        btnLoader.style.display = 'none';
        predictBtn.disabled     = false;

        if (data.error) {
            showError(data.message || data.error);
        } else {
            displayResult(data);
        }
    })
    .catch(err => {
    clearTimeout(timeout);
    btnText.style.display   = 'inline';
    btnLoader.style.display = 'none';
    predictBtn.disabled     = false;
    if (err.name === 'AbortError') {
        showError('Request timed out. Please try again with a valid retinal image.');
    } else {
        showError('Something went wrong. Please try again.');
    }
    console.error(err);
});
});

function displayResult(data) {
    // Set prediction label
    document.getElementById('resultLabel').textContent    = data.prediction;
    document.getElementById('resultConfidence').textContent = 'Confidence: ' + data.confidence + '%';

    // Apply severity color class
    const card = document.getElementById('resultCard');
    card.className = 'result-card ' + data.severity;

    // Set description and advice
    document.getElementById('resultDescription').textContent = data.description;
    document.getElementById('resultAdvice').textContent      = data.advice;

    resultSection.style.display = 'block';
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function showError(message) {
    errorText.textContent    = message;
    errorBox.style.display   = 'block';
}

function hideError() {
    errorBox.style.display   = 'none';
    errorText.textContent    = '';
}

document.getElementById('resetBtn').addEventListener('click', resetToUpload);