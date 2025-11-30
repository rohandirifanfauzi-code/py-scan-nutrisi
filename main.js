import { labels } from "./labels.js";
import { nutrition } from "./nutrition.js";

const ortRuntime = window.ort; // ambil runtime dari CDN

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const info = document.getElementById("info");
const audio = new Audio("./notif.mp3");
let lastFood = null;

// canvas 320x320 untuk input ONNX
const smallCanvas = document.createElement("canvas");
smallCanvas.width = 320;
smallCanvas.height = 320;
const smallCtx = smallCanvas.getContext("2d");

// kamera
async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480 }
  });
  video.srcObject = stream;
  await video.play();
}

// load ONNX
async function loadModel() {
  return await ortRuntime.InferenceSession.create("./best.onnx", {
    executionProviders: ["wasm"]
  });
}

// confidence adaptif
function dynamicThreshold(score) {
  if (score > 0.85) return 0.35;
  if (score > 0.70) return 0.45;
  if (score > 0.55) return 0.55;
  return 0.62;
}

// loop deteksi
async function detect(model) {
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  smallCtx.drawImage(video, 0, 0, 320, 320);

  const frame = smallCtx.getImageData(0, 0, 320, 320);
  const arr = new Float32Array(frame.width * frame.height * 3);

  for (let i = 0, j = 0; i < frame.data.length; i += 4, j += 3) {
    arr[j] = frame.data[i] / 255;
    arr[j + 1] = frame.data[i + 1] / 255;
    arr[j + 2] = frame.data[i + 2] / 255;
  }

  const input = new ortRuntime.Tensor("float32", arr, [1, 3, 320, 320]);
  const output = await model.run({ images: input });

  const pred = output.output0;
  const data = pred.data;
  const num = pred.dims[1];
  const no = pred.dims[2];

  let best = null;
  let maxScore = 0;

  for (let i = 0; i < num; i++) {
    const o = i * no;
    const obj = data[o + 4];
    if (obj < 0.30) continue;

    let cls = 0, clsScore = 0;
    for (let c = 5; c < no; c++) {
      if (data[o + c] > clsScore) {
        clsScore = data[o + c];
        cls = c - 5;
      }
    }

    const score = obj * clsScore;
    if (score > maxScore) {
      maxScore = score;
      best = {
        score,
        cls,
        x: data[o], y: data[o + 1],
        w: data[o + 2], h: data[o + 3]
      };
    }
  }

  if (best && best.score > dynamicThreshold(best.score)) {
    const food = labels[best.cls];
    const nut = nutrition[food];
    const x = (best.x - best.w / 2) * canvas.width;
    const y = (best.y - best.h / 2) * canvas.height;
    const w = best.w * canvas.width;
    const h = best.h * canvas.height;

    ctx.strokeStyle = "#00FF00";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "#00FF00";
    ctx.fillText(`${food} (${best.score.toFixed(2)})`, x, y - 4);

    if (nut) {
      info.innerHTML =
        `🍽 <b>${food}</b><br>
         🔥 Kalori: ${nut.kalori} kkal<br>
         🥩 Protein: ${nut.protein} g<br>
         🧈 Lemak: ${nut.lemak} g<br>
         🍚 Karbo: ${nut.karbo} g`;
    }

    if (lastFood !== food) {
      audio.play();
      lastFood = food;
    }
  } else {
    info.innerHTML = "🔍 Arahkan kamera ke makanan...";
    lastFood = null;
  }

  requestAnimationFrame(() => detect(model));
}

// RUN
(async () => {
  await startCamera();
  const model = await loadModel();
  detect(model);
})();
