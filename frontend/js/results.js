// DR Vision - Results Page Logic
document.addEventListener("DOMContentLoaded", async () => {
  const urlParams = new URLSearchParams(window.location.search);
  const analysisId = urlParams.get("id");

  if (!analysisId) {
    alert("No analysis ID specified. Redirecting to upload page.");
    window.location.href = "/";
    return;
  }

  // DOM Elements
  const metaAnalysisId = document.getElementById("meta-analysis-id");
  const metaTimestamp = document.getElementById("meta-timestamp");
  const metaFilename = document.getElementById("meta-filename");
  const metaDimensions = document.getElementById("meta-dimensions");
  const btnTopDownload = document.getElementById("btn-top-download");
  const btnBottomDownload = document.getElementById("btn-bottom-download");

  const origImg = document.getElementById("orig-img");
  const gradeBadge = document.getElementById("grade-badge");
  const predClassName = document.getElementById("pred-class-name");
  const predConfidence = document.getElementById("pred-confidence");
  const predDesc = document.getElementById("pred-desc");

  const probContainer = document.getElementById("probabilities-container");
  const preprocGrid = document.getElementById("preprocessing-grid");

  const gradcamComp = document.getElementById("gradcam-comparison");
  const camCnnHeat = document.getElementById("cam-cnn-heat");
  const camCnnOver = document.getElementById("cam-cnn-over");
  const camSwinHeat = document.getElementById("cam-swin-heat");
  const camSwinOver = document.getElementById("cam-swin-over");
  const camCombHeat = document.getElementById("cam-comb-heat");
  const camCombOver = document.getElementById("cam-comb-over");
  const gateWeightBadge = document.getElementById("gate-weight-badge");
  const gateStat = document.getElementById("gate-stat");

  // Modal Elements
  const modal = document.getElementById("image-modal");
  const modalImg = document.getElementById("modal-img");
  const modalCaption = document.getElementById("modal-caption");
  const modalClose = document.getElementById("modal-close");

  function openModal(imgSrc, captionText) {
    modalImg.src = imgSrc;
    modalCaption.textContent = captionText || "";
    modal.classList.add("open");
  }

  function closeModal() {
    modal.classList.remove("open");
    modalImg.src = "";
  }

  modalClose.addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modal.classList.contains("open")) closeModal();
  });

  try {
    const res = await fetch(`/api/analysis/${analysisId}`);
    if (!res.ok) {
      throw new Error(`Analysis ${analysisId} not found or failed to load.`);
    }

    const data = await res.json();

    // 1. Set Metadata
    metaAnalysisId.textContent = data.analysis_id.substring(0, 13) + "...";
    metaAnalysisId.title = data.analysis_id;
    metaTimestamp.textContent = data.timestamp;
    metaFilename.textContent = data.filename;
    metaDimensions.textContent = `${data.image_width} \u00d7 ${data.image_height} px`;

    // Download Links
    const reportUrl = `/api/analysis/${data.analysis_id}/report`;
    if (btnTopDownload) btnTopDownload.href = reportUrl;
    btnBottomDownload.href = reportUrl;

    // 2. Set Original Image & Prediction
    origImg.src = data.original_image_url;
    origImg.addEventListener("click", () => openModal(data.original_image_url, `Original Fundus: ${data.filename}`));

    const g = data.predicted_grade;
    gradeBadge.className = `pred-grade-badge grade-badge-${g}`;
    gradeBadge.textContent = `Grade ${g}`;

    predClassName.textContent = data.predicted_display_name;
    predConfidence.textContent = `Predicted Class Probability: ${data.confidence_percentage.toFixed(2)}% (${data.confidence.toFixed(4)})`;
    predDesc.textContent = data.predicted_description;

    // Highlight the matching step on the severity scale
    const scaleItems = document.querySelectorAll("#severity-scale li");
    scaleItems.forEach((li) => {
      li.classList.toggle("on", parseInt(li.dataset.grade, 10) === g);
    });

    // 3. Render 5-Class Probabilities
    probContainer.innerHTML = "";
    data.probabilities.forEach((p) => {
      const isSelected = p.grade === g;
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span class="prob-grade-label ${isSelected ? 'active' : ''}">Grade ${p.grade}</span>
        <span class="prob-name-label" title="${p.description}">${p.display_name}</span>
        <div class="prob-bar-container">
          <div class="prob-bar-fill ${isSelected ? 'active' : ''}" style="width: ${Math.max(p.percentage, 0.5)}%;"></div>
        </div>
        <span class="prob-val-text">${p.percentage.toFixed(2)}%</span>
      `;
      probContainer.appendChild(row);
    });

    // 4. Render Preprocessing Stages
    preprocGrid.innerHTML = "";
    data.preprocessing_stages.forEach((stage) => {
      const card = document.createElement("div");
      card.className = "preproc-item";
      card.innerHTML = `
        <img src="${stage.image_url}" class="preproc-img" alt="${stage.name}">
        <div class="preproc-caption">
          <div class="preproc-step-title">${stage.name}</div>
          <div class="preproc-step-desc">${stage.description}</div>
        </div>
      `;
      const imgEl = card.querySelector(".preproc-img");
      imgEl.addEventListener("click", () => openModal(stage.image_url, `${stage.name} &bull; ${stage.description}`));
      preprocGrid.appendChild(card);
    });

    // 5. Render Grad-CAM
    const gc = data.gradcam;
    if (gc) {
      if (gc.comparison) {
        gradcamComp.src = gc.comparison;
        gradcamComp.addEventListener("click", () => openModal(gc.comparison, "Comparative Grad-CAM Overview (Original | Preprocessed | Heatmap | Overlay)"));
      }

      camCnnHeat.src = gc.convnext_heatmap;
      camCnnHeat.addEventListener("click", () => openModal(gc.convnext_heatmap, "ConvNeXt V2 Stage 4 Grad-CAM Heatmap"));
      camCnnOver.src = gc.convnext_overlay;
      camCnnOver.addEventListener("click", () => openModal(gc.convnext_overlay, "ConvNeXt V2 Stage 4 Overlay on Retina"));

      camSwinHeat.src = gc.swin_heatmap;
      camSwinHeat.addEventListener("click", () => openModal(gc.swin_heatmap, "Swin Transformer Stage 4 Grad-CAM Heatmap"));
      camSwinOver.src = gc.swin_overlay;
      camSwinOver.addEventListener("click", () => openModal(gc.swin_overlay, "Swin Transformer Stage 4 Overlay on Retina"));

      camCombHeat.src = gc.combined_heatmap;
      camCombHeat.addEventListener("click", () => openModal(gc.combined_heatmap, "Combined Hybrid Feature Grad-CAM Heatmap"));
      camCombOver.src = gc.combined_overlay;
      camCombOver.addEventListener("click", () => openModal(gc.combined_overlay, "Combined Hybrid Feature Overlay on Retina"));

      if (gc.gate_weight_convnext !== null && gc.gate_weight_convnext !== undefined) {
        gateWeightBadge.style.display = "inline-block";
        gateWeightBadge.textContent = `ConvNeXt Gate: ${(gc.gate_weight_convnext * 100).toFixed(1)}%`;
        gateStat.textContent = `Gate on CNN: ${(gc.gate_weight_convnext * 100).toFixed(1)}%`;
      }
    }

  } catch (err) {
    console.error("Failed to load analysis:", err);
    alert(err.message || "Failed to retrieve analysis.");
  }
});
