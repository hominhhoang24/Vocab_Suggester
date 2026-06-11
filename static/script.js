document.addEventListener("DOMContentLoaded", function () {
  const form = document.querySelector(".suggest-form");
  const submitButton = form ? form.querySelector(".btn-submit") : null;
  const sentenceInput = document.getElementById("sentence");
  const topInput = document.getElementById("top_n");

  const sentenceText = document.getElementById("sentence-text");
  const previewLine = document.getElementById("preview-line");
  const previewText = document.getElementById("preview-text");
  const resetButton = document.getElementById("reset-sentence-btn");
  const replaceButtons = document.querySelectorAll(".replace-word-btn");

  const originalSentence = sentenceText ? sentenceText.textContent.trim() : "";
  const focusWord = sentenceText ? (sentenceText.dataset.focus || "").trim() : "";

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function escapeRegExp(value) {
    return String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function autoResizeTextarea(textarea) {
    if (!textarea) return;

    textarea.style.height = "auto";
    textarea.style.height = `${Math.max(textarea.scrollHeight, 180)}px`;
  }

  function clampTopN() {
    if (!topInput) return;

    const min = Number(topInput.min || 1);
    const max = Number(topInput.max || 20);
    const value = Number.parseInt(topInput.value, 10);

    if (Number.isNaN(value)) {
      topInput.value = min;
      return;
    }

    topInput.value = Math.min(Math.max(value, min), max);
  }

  function setLoadingState() {
    if (!submitButton) return;

    submitButton.disabled = true;
    submitButton.classList.add("is-loading");
    submitButton.innerHTML = '<span class="btn-spinner" aria-hidden="true"></span>Đang xử lý...';
  }

  function highlightTermInText(text, term) {
    const rawText = String(text || "");
    const rawTerm = String(term || "").trim();

    if (!rawTerm) return escapeHtml(rawText);

    const regex = new RegExp(`(${escapeRegExp(rawTerm)})`, "giu");
    const parts = rawText.split(regex);

    return parts
      .map((part) => {
        if (part.toLocaleLowerCase("vi-VN") === rawTerm.toLocaleLowerCase("vi-VN")) {
          return `<span class="highlight-word">${escapeHtml(part)}</span>`;
        }
        return escapeHtml(part);
      })
      .join("");
  }

  function replaceFirstOccurrence(sentence, target, candidate) {
    if (!sentence || !target || !candidate) return sentence;

    const regex = new RegExp(escapeRegExp(target), "iu");

    if (!regex.test(sentence)) {
      return `${sentence} → ${candidate}`;
    }

    return sentence.replace(regex, candidate);
  }

  function highlightFocusWord() {
    if (!sentenceText) return;

    if (!focusWord || focusWord === "Không chỉ định") {
      sentenceText.innerHTML = escapeHtml(originalSentence);
      return;
    }

    sentenceText.innerHTML = highlightTermInText(originalSentence, focusWord);
  }

  function clearActiveReplaceButtons() {
    replaceButtons.forEach((button) => {
      button.classList.remove("is-active");
    });
  }

  function showReplacedSentence(candidateWord, clickedButton) {
    if (!previewLine || !previewText) return;

    const replacedSentence = replaceFirstOccurrence(
      originalSentence,
      focusWord,
      candidateWord
    );

    previewText.innerHTML = highlightTermInText(replacedSentence, candidateWord);
    previewLine.hidden = false;

    if (resetButton) {
      resetButton.hidden = false;
    }

    clearActiveReplaceButtons();

    if (clickedButton) {
      clickedButton.classList.add("is-active");
    }
  }

  if (sentenceInput) {
    autoResizeTextarea(sentenceInput);
    sentenceInput.addEventListener("input", () => autoResizeTextarea(sentenceInput));
  }

  if (topInput) {
    topInput.addEventListener("change", clampTopN);
    topInput.addEventListener("blur", clampTopN);
  }

  if (form) {
    form.addEventListener("submit", function () {
      clampTopN();
      setLoadingState();
    });
  }

  replaceButtons.forEach((button) => {
    button.addEventListener("click", function () {
      const candidateWord = button.dataset.word || "";
      showReplacedSentence(candidateWord, button);
    });
  });

  if (resetButton) {
    resetButton.addEventListener("click", function () {
      if (previewLine) {
        previewLine.hidden = true;
      }

      if (previewText) {
        previewText.innerHTML = "";
      }

      resetButton.hidden = true;
      clearActiveReplaceButtons();
    });
  }

  highlightFocusWord();
});