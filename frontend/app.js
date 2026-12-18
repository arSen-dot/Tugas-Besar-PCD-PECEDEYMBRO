/* ==========================================================================
   PECEDEYMBRO — frontend logic (vanilla JS, tanpa build step)
   Hanya tampilan + upload + download. Tidak ada akses ke torch/cv2.
   ========================================================================== */
(function () {
  "use strict";

  const MAKS_BYTES = 10 * 1024 * 1024;
  const TIPE_DIIZINKAN = new Set(["image/jpeg", "image/png"]);
  const KURANGI_GERAK = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const $ = (id) => document.getElementById(id);
  const els = {
    dropzone: $("dropzone"),
    fileInput: $("file-input"),
    dropzoneEmpty: $("dropzone-empty"),
    dropzonePreview: $("dropzone-preview"),
    previewThumb: $("preview-thumb"),
    fileMeta: $("file-meta"),
    removeFile: $("remove-file"),
    previewFrame: $("preview-frame"),
    previewEmpty: $("preview-empty"),
    previewLarge: $("preview-large"),
    previewTag: $("preview-tag"),
    processBtn: $("process-btn"),
    processLabel: document.querySelector("#process-btn .btn-label"),
    sampleBtn: $("sample-btn"),
    status: $("status"),
    errorBox: $("error-box"),
    errorText: $("error-text"),
    optDenoise: $("opt-denoise"),
    optMorfologi: $("opt-morfologi"),
    optLubang: $("opt-lubang"),
    results: $("results"),
    resultsMeta: $("results-meta"),
    resultOriginal: $("result-original"),
    resultAlpha: $("result-alpha"),
    alphaEmpty: $("alpha-empty"),
    resultOutput: $("result-output"),
    resultColor: $("result-color"),
    downloadBtn: $("download-btn"),
    downloadBtn2: $("download-btn-2"),
    resetBtn: $("reset-btn"),
    modelStatus: $("model-status"),
    modelStatusText: $("model-status-text"),
    workspace: $("workspace"),
  };

  let selectedFile = null;
  let originalUrl = null;
  let outputUrl = null;
  let busy = false;
  let samples = [];
  let samplesSudahDimuat = false;
  let samplesTersedia = true;
  let sampleIndex = 0;

  /* ------------------------------------------------------------------ util */
  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function setStatus(text, kind) {
    els.status.textContent = text;
    els.status.classList.toggle("is-busy", kind === "busy");
    els.status.classList.toggle("is-ok", kind === "ok");
  }

  function showError(message) {
    els.errorText.textContent = message;
    els.errorBox.hidden = false;
  }

  function clearError() {
    els.errorBox.hidden = true;
    els.errorText.textContent = "";
  }

  function perbaruiTombolContoh() {
    els.sampleBtn.disabled = busy || !samplesTersedia;
    els.sampleBtn.title = samplesTersedia
      ? "Ambil foto dari data/samples/"
      : "Tidak ada foto contoh di data/samples/";
  }

  function setBusy(aktif) {
    busy = aktif;
    els.processBtn.disabled = aktif || !selectedFile;
    els.processBtn.classList.toggle("is-loading", aktif);
    els.processBtn.setAttribute("aria-busy", String(aktif));
    els.processLabel.textContent = aktif ? "Memproses..." : "Proses foto";
    els.removeFile.disabled = aktif;
    els.fileInput.disabled = aktif;
    document.querySelectorAll("#options input").forEach((input) => {
      input.disabled = aktif;
    });
    perbaruiTombolContoh();
  }

  function hapusUrl(url) {
    if (url) {
      try {
        URL.revokeObjectURL(url);
      } catch (err) {
        /* diabaikan */
      }
    }
  }

  function resetHasil() {
    hapusUrl(outputUrl);
    outputUrl = null;
    els.results.hidden = true;
    els.resultsMeta.replaceChildren();
    els.resultOriginal.removeAttribute("src");
    els.resultAlpha.removeAttribute("src");
    els.resultOutput.removeAttribute("src");
    els.resultAlpha.hidden = false;
    els.alphaEmpty.hidden = true;
    [els.downloadBtn, els.downloadBtn2].forEach((link) => {
      link.hidden = true;
      link.removeAttribute("href");
      link.removeAttribute("download");
    });
  }

  function kosongkanFoto() {
    resetHasil();
    selectedFile = null;
    hapusUrl(originalUrl);
    originalUrl = null;
    els.previewThumb.removeAttribute("src");
    els.previewLarge.removeAttribute("src");
    els.previewLarge.hidden = true;
    els.previewTag.hidden = true;
    els.previewEmpty.hidden = false;
    els.dropzonePreview.hidden = true;
    els.dropzoneEmpty.hidden = false;
    els.dropzone.classList.remove("has-file", "is-dragging");
    els.fileMeta.textContent = "—";
    els.processBtn.disabled = true;
    setStatus("Pilih foto dulu untuk mulai.");
  }

  /* -------------------------------------------------------- pilih file */
  function pilihFile(file) {
    clearError();
    if (!file) return;

    if (!TIPE_DIIZINKAN.has(file.type)) {
      showError("Format file harus JPG atau PNG (image/jpeg / image/png).");
      return;
    }
    if (file.size === 0) {
      showError("File kosong. Pilih foto JPG/PNG.");
      return;
    }
    if (file.size > MAKS_BYTES) {
      showError("File terlalu besar. Ukuran maksimum adalah 10 MB.");
      return;
    }

    resetHasil();
    selectedFile = file;

    hapusUrl(originalUrl);
    originalUrl = URL.createObjectURL(file);

    els.previewThumb.src = originalUrl;
    els.previewLarge.src = originalUrl;
    els.previewLarge.hidden = false;
    els.previewTag.hidden = false;
    els.previewEmpty.hidden = true;
    els.dropzonePreview.hidden = false;
    els.dropzoneEmpty.hidden = true;
    els.dropzone.classList.add("has-file");
    els.fileMeta.textContent = file.name + " · " + formatBytes(file.size);
    els.processBtn.disabled = false;
    els.removeFile.disabled = false;
    setStatus("Foto siap. Atur metode dan warna, lalu tekan Proses foto.");

    // Lengkapi metadata dengan dimensi setelah gambar terbaca browser.
    const probe = new Image();
    probe.onload = function () {
      if (selectedFile !== file) return;
      els.fileMeta.textContent =
        file.name +
        " · " +
        probe.naturalWidth +
        "×" +
        probe.naturalHeight +
        " px · " +
        formatBytes(file.size);
    };
    probe.src = originalUrl;
  }

  /* ------------------------------------------------------------- hasil */
  function namaDariHeader(respon, fallback) {
    const cd = respon.headers.get("Content-Disposition") || "";
    const m = /filename\*?=(?:UTF-8'')?"?([^";\n]+)"?/i.exec(cd);
    if (!m) return fallback;
    try {
      return decodeURIComponent(m[1]);
    } catch (err) {
      return m[1];
    }
  }

  function tampilkanHasil(data) {
    resetHasil();

    outputUrl = URL.createObjectURL(data.blob);
    if (originalUrl) els.resultOriginal.src = originalUrl;
    els.resultOutput.src = outputUrl;

    if (data.alphaB64) {
      els.resultAlpha.src = "data:image/jpeg;base64," + data.alphaB64;
      els.resultAlpha.hidden = false;
      els.alphaEmpty.hidden = true;
    } else {
      els.resultAlpha.hidden = true;
      els.alphaEmpty.hidden = false;
    }

    els.resultColor.textContent = data.warna;

    const fallback = "hasil_latar_" + data.warna + "_" + data.metode.toLowerCase() + ".jpg";
    const nama = data.namaFile || fallback;
    [els.downloadBtn, els.downloadBtn2].forEach((link) => {
      link.href = outputUrl;
      link.download = nama;
      link.hidden = false;
    });

    const meta = [
      ["Metode", data.metode],
      ["Waktu", data.waktu + " dtk"],
      ["Latar", data.warna],
    ];
    meta.forEach(([label, value]) => {
      const span = document.createElement("span");
      span.textContent = label + ": " + value;
      els.resultsMeta.appendChild(span);
    });

    els.results.hidden = false;
    requestAnimationFrame(() => {
      els.results.scrollIntoView({
        behavior: KURANGI_GERAK ? "auto" : "smooth",
        block: "start",
      });
    });
  }

  async function pesanError(respon) {
    let pesan = "";
    const jenis = (respon.headers.get("content-type") || "").toLowerCase();

    if (jenis.includes("application/json")) {
      const data = await respon.json().catch(() => null);
      if (data && data.detail) {
        if (typeof data.detail === "string") {
          pesan = data.detail;
        } else if (Array.isArray(data.detail)) {
          pesan = data.detail.map((d) => d.msg || String(d)).join(" ");
        } else {
          pesan = JSON.stringify(data.detail);
        }
      }
    } else {
      const teks = await respon.text().catch(() => "");
      if (teks && !teks.trim().startsWith("<")) {
        pesan = teks.trim().slice(0, 400);
      }
    }

    return pesan || "Permintaan gagal (HTTP " + respon.status + ").";
  }

  /* ------------------------------------------------------------ proses */
  async function prosesFoto() {
    if (!selectedFile || busy) return;
    clearError();

    const metode = document.querySelector('input[name="metode"]:checked').value;
    const warna = document.querySelector('input[name="warna"]:checked').value;

    const data = new FormData();
    data.append("file", selectedFile, selectedFile.name);
    data.append("metode", metode);
    data.append("warna", warna);
    data.append("denoise", els.optDenoise.checked ? "true" : "false");
    data.append("morfologi", els.optMorfologi.checked ? "true" : "false");
    data.append("perbaiki_lubang", els.optLubang.checked ? "true" : "false");

    setBusy(true);
    setStatus("Memproses dengan " + metode + " — latar " + warna + " ...", "busy");
    const mulai = performance.now();

    try {
      const respon = await fetch("/api/ganti-latar", {
        method: "POST",
        body: data,
        headers: { Accept: "image/jpeg" },
      });

      if (!respon.ok) {
        throw new Error(await pesanError(respon));
      }

      const blob = await respon.blob();
      if (!blob || blob.size === 0) {
        throw new Error("Server mengembalikan hasil kosong. Coba lagi.");
      }

      const waktuHeader = respon.headers.get("X-Process-Time");
      const waktu = waktuHeader
        ? waktuHeader
        : ((performance.now() - mulai) / 1000).toFixed(2);
      const metodeHeader = respon.headers.get("X-Metode") || metode;
      const namaFile = namaDariHeader(respon, null);

      tampilkanHasil({
        blob: blob,
        alphaB64: respon.headers.get("X-Alpha-Preview"),
        metode: metodeHeader,
        warna: warna,
        waktu: waktu,
        namaFile: namaFile,
      });

      setStatus(
        "Selesai dalam " + waktu + " dtk · " + metodeHeader + " · latar " + warna + ".",
        "ok"
      );
    } catch (err) {
      const pesan =
        err && err.message
          ? err.message
          : "Gagal memproses foto. Periksa koneksi ke server lalu coba lagi.";
      showError(pesan);
      setStatus("Pemrosesan gagal. Lihat pesan kesalahan.");
    } finally {
      setBusy(false);
    }
  }

  /* ------------------------------------------------------------ contoh */
  async function muatContoh() {
    if (samplesSudahDimuat) return samples;
    try {
      const respon = await fetch("/api/contoh", {
        headers: { Accept: "application/json" },
      });
      if (!respon.ok) throw new Error("HTTP " + respon.status);
      const data = await respon.json();
      samples = Array.isArray(data.samples) ? data.samples : [];
      samplesSudahDimuat = true;
      samplesTersedia = samples.length > 0;
    } catch (err) {
      samples = [];
      samplesTersedia = true; // biarkan tombol bisa dicoba lagi
      samplesSudahDimuat = false;
    }
    perbaruiTombolContoh();
    return samples;
  }

  async function pakaiContoh() {
    if (busy) return;
    clearError();

    let daftar = samples;
    if (!daftar.length) daftar = await muatContoh();
    if (!daftar.length) {
      showError("Belum ada foto contoh di data/samples/. Unggah foto sendiri.");
      return;
    }

    const item = daftar[sampleIndex % daftar.length];
    sampleIndex += 1;
    els.sampleBtn.disabled = true;
    setStatus("Memuat foto contoh " + item.nama + " ...", "busy");

    try {
      const respon = await fetch(item.url);
      if (!respon.ok) throw new Error("Gagal memuat foto contoh (HTTP " + respon.status + ").");
      const blob = await respon.blob();
      const file = new File([blob], item.nama, {
        type: blob.type || "image/jpeg",
      });
      pilihFile(file);
      if (selectedFile === file) {
        setStatus("Foto contoh dipilih: " + item.nama + ".");
      }
    } catch (err) {
      showError(err && err.message ? err.message : "Gagal memuat foto contoh.");
      setStatus("Foto contoh tidak tersedia.");
    } finally {
      perbaruiTombolContoh();
    }
  }

  /* ------------------------------------------------------------- model */
  async function cekModel() {
    try {
      const respon = await fetch("/health", { headers: { Accept: "application/json" } });
      if (!respon.ok) throw new Error("HTTP " + respon.status);
      const data = await respon.json();
      const siap = Boolean(data.model_loaded);
      els.modelStatus.classList.toggle("is-ok", siap);
      els.modelStatus.classList.toggle("is-warn", !siap);
      const device = String(data.device || "cpu").toUpperCase();
      els.modelStatusText.textContent = siap
        ? "MODNet siap · " + device
        : "MODNet belum siap";
      els.modelStatus.title = siap
        ? "Model MODNet sudah dimuat di " + device + "."
        : "MODNet belum siap: " + (data.model_error || "model masih disiapkan") +
          ". Metode GrabCut/Otsu tetap bisa dipakai.";
    } catch (err) {
      els.modelStatus.classList.add("is-warn");
      els.modelStatusText.textContent = "Status server tidak diketahui";
      els.modelStatus.title = "Tidak bisa menghubungi /health.";
    }
  }

  /* -------------------------------------------------------------- init */
  function pasangEvent() {
    els.dropzone.addEventListener("click", function (event) {
      if (event.target === els.fileInput) return;
      if (busy) return;
      els.fileInput.click();
    });

    els.dropzone.addEventListener("keydown", function (event) {
      if (event.target !== els.dropzone) return;
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        if (!busy) els.fileInput.click();
      }
    });

    els.fileInput.addEventListener("change", function () {
      const file = els.fileInput.files && els.fileInput.files[0];
      pilihFile(file);
      els.fileInput.value = "";
    });

    els.removeFile.addEventListener("click", function (event) {
      event.stopPropagation();
      if (!busy) els.fileInput.click();
    });

    let dragDepth = 0;
    els.dropzone.addEventListener("dragenter", function (event) {
      event.preventDefault();
      dragDepth += 1;
      els.dropzone.classList.add("is-dragging");
    });
    els.dropzone.addEventListener("dragover", function (event) {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    });
    els.dropzone.addEventListener("dragleave", function (event) {
      event.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) els.dropzone.classList.remove("is-dragging");
    });
    els.dropzone.addEventListener("drop", function (event) {
      event.preventDefault();
      dragDepth = 0;
      els.dropzone.classList.remove("is-dragging");
      if (busy) return;
      const file = event.dataTransfer && event.dataTransfer.files
        ? event.dataTransfer.files[0]
        : null;
      pilihFile(file);
    });

    // Cegah browser membuka file bila dijatuhkan di luar dropzone.
    window.addEventListener("dragover", function (event) {
      event.preventDefault();
    });
    window.addEventListener("drop", function (event) {
      event.preventDefault();
      dragDepth = 0;
      els.dropzone.classList.remove("is-dragging");
    });

    els.processBtn.addEventListener("click", prosesFoto);
    els.sampleBtn.addEventListener("click", pakaiContoh);

    els.resetBtn.addEventListener("click", function () {
      kosongkanFoto();
      els.workspace.scrollIntoView({
        behavior: KURANGI_GERAK ? "auto" : "smooth",
        block: "start",
      });
      if (!busy) els.dropzone.focus({ preventScroll: true });
    });

    window.addEventListener("pagehide", function () {
      hapusUrl(originalUrl);
      hapusUrl(outputUrl);
    });
  }

  setBusy(false);
  pasangEvent();
  void cekModel();
  void muatContoh();
})();
