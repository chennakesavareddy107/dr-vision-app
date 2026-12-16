// DR Vision - Upload Page Logic
document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("file-input");
  const dropzone = document.getElementById("dropzone");
  const previewCard = document.getElementById("preview-card");
  const previewImg = document.getElementById("preview-img");
  const previewFilename = document.getElementById("preview-filename");
  const previewMeta = document.getElementById("preview-meta");
  const btnRemove = document.getElementById("btn-remove");
  const btnAnalyze = document.getElementById("btn-analyze");
  const progressIndicator = document.getElementById("progress-indicator");
  const errorAlert = document.getElementById("error-alert");
  const errorMessage = document.getElementById("error-message");
  const systemStatus = document.getElementById("system-status");
  const statusText = document.getElementById("status-text");
  const samplesGrid = document.getElementById("samples-grid");

  let selectedFile = null;

  // 1. Check System Health
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const dot = systemStatus.querySelector(".status-dot");

      if (data.model_loaded && data.inference_available) {
        dot.classList.remove("degraded");
        statusText.textContent = `Model Ready (${data.device.toUpperCase()})`;
      } else {
        dot.classList.add("degraded");
        statusText.textContent = "Model Degraded";
        showError("The trained model checkpoint could not be loaded. Prediction is disabled.");
      }
    } catch (err) {
      const dot = systemStatus.querySelector(".status-dot");
      dot.classList.add("degraded");
      statusText.textContent = "Server Offline";
    }
  }

  // 2. Load Sample Validation Images
  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      if (!res.ok) return;
      const samples = await res.json();
      if (!samples || samples.length === 0) return;

      samplesGrid.innerHTML = "";
      samples.forEach(sample => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-btn";
        btn.title = `Test with authentic ${sample.display_name}`;
        btn.innerHTML = `
          <img src="${sample.url}" class="sample-thumb" alt="${sample.display_name}">
          <div class="sample-info">
            <span class="sample-title">${sample.display_name}</span>
            <span class="sample-desc">Grade ${sample.ground_truth_grade} sample</span>
          </div>
        `;
        btn.addEventListener("click", () => selectSampleImage(sample));
        samplesGrid.appendChild(btn);
      });
    } catch (e) {
      console.warn("Could not load samples:", e);
    }
  }

  async function selectSampleImage(sample) {
    try {
      hideError();
      const res = await fetch(sample.url);
      const blob = await res.blob();
      const file = new File([blob], sample.filename, { type: blob.type || "image/png" });
      handleFile(file);
    } catch (err) {
      showError("Failed to load sample image.");
    }
  }

  // 3. File Handling
  function handleFile(file) {
    hideError();
    if (!file) return;

    const validExtensions = [".jpg", ".jpeg", ".png", ".webp"];
    const ext = "." + file.name.split(".").pop().toLowerCase();
    if (!validExtensions.includes(ext)) {
      showError(`Unsupported file format '${ext}'. Please choose a JPG, PNG, or WEBP image.`);
      return;
    }

    if (file.size > 25 * 1024 * 1024) {
      showError("File size exceeds 25 MB limit.");
      return;
    }

    selectedFile = file;

    // Load preview and read natural dimensions
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      const img = new Image();
      img.onload = () => {
        const kb = Math.round(file.size / 1024);
        previewFilename.textContent = file.name;
        previewMeta.textContent = `${img.naturalWidth} \u00d7 ${img.naturalHeight} px \u2022 ${kb} KB`;
        dropzone.style.display = "none";
        previewCard.style.display = "block";
        btnAnalyze.disabled = false;
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }

  function resetFile() {
    selectedFile = null;
    fileInput.value = "";
    previewImg.src = "";
    previewCard.style.display = "none";
    dropzone.style.display = "block";
    btnAnalyze.disabled = true;
    hideError();
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorAlert.style.display = "flex";
  }

  function hideError() {
    errorAlert.style.display = "none";
    errorMessage.textContent = "";
  }

  // 4. Drag & Drop Listeners
  ["dragenter", "dragover"].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files && files.length > 0) {
      handleFile(files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFile(e.target.files[0]);
    }
  });

  btnRemove.addEventListener("click", resetFile);

  // 5. Submit for Analysis
  btnAnalyze.addEventListener("click", async () => {
    if (!selectedFile) return;

    hideError();
    btnAnalyze.disabled = true;
    btnRemove.disabled = true;
    progressIndicator.style.display = "inline-block";

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        let errDetail = "Inference failed.";
        try {
          const errData = await response.json();
          errDetail = errData.detail || errDetail;
        } catch (_) {}
        throw new Error(errDetail);
      }

      const result = await response.json();
      if (result && result.analysis_id) {
        // Redirect to results page for that analysis
        window.location.href = `/results.html?id=${result.analysis_id}`;
      } else {
        throw new Error("Invalid response format received from server.");
      }
    } catch (err) {
      showError(err.message || "Failed to analyze image. Please try again.");
      btnAnalyze.disabled = false;
      btnRemove.disabled = false;
      progressIndicator.style.display = "none";
    }
  });

  // Init
  checkHealth();
  loadSamples();
});
