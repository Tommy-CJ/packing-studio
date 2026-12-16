const vid = document.createElement("video");
vid.muted = true;
vid.playsInline = true;
document.body.append(vid);
const canvas = document.createElement("canvas");
const ctx = canvas.getContext("2d", {willReadFrequently: true});
const metadata = new Map();
const waiting = new Map();
const peer = new RTCPeerConnection({iceServers: []});
let sending = false;
let sourceFrames = 0;
let sourceStart = performance.now();
let releaseRequested = false;

function state(message) {
    fetch("state", {method: "POST", body: message}).catch(() => {});
}

function publish(note, bytes, width, height, fps) {
    sending = true;
    const header = new TextEncoder().encode(JSON.stringify({note, width, height, fps}) + "\n");
    fetch("frame", {method: "POST", body: new Blob([header, bytes])})
        .catch(() => {}).finally(() => { sending = false; });
}

function onVideo(now, info) {
    vid.requestVideoFrameCallback(onVideo);
    sourceFrames++;
    const fps = 1000 * sourceFrames / Math.max(now - sourceStart, 1);
    if (now - sourceStart >= 1100) {
        sourceFrames = 0;
        sourceStart = now;
    }
    if (sending || !vid.videoWidth || typeof info.rtpTimestamp !== "number") return;
    const scale = Math.min(1, 640 / Math.max(vid.videoWidth / 2, vid.videoHeight));
    const width = 2 * Math.round(vid.videoWidth * scale / 2);
    const height = Math.round(vid.videoHeight * scale);
    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(vid, 0, 0, width, height);
    const bytes = ctx.getImageData(0, 0, width, height).data;
    const timestamp = info.rtpTimestamp >>> 0;
    const note = metadata.get(timestamp);
    if (note) {
        metadata.delete(timestamp);
        publish(note, bytes, width, height, fps);
    } else {
        waiting.set(timestamp, {bytes, width, height, fps});
        if (waiting.size > 2) waiting.delete(waiting.keys().next().value);
    }
}

peer.ontrack = (event) => {
    if (event.track.kind !== "video") return;
    if (typeof RTCRtpScriptTransform === "undefined") {
        state("error:当前 Edge 不支持 WebRTC 逐帧元数据，请更新 Edge。");
        return;
    }
    const worker = new Worker("metadata-worker.js");
    worker.onmessage = ({data: {timestamp, note}}) => {
        if (waiting.has(timestamp)) {
            const {bytes, width, height, fps} = waiting.get(timestamp);
            waiting.delete(timestamp);
            if (!sending && note) publish(note, bytes, width, height, fps);
        } else if (note) {
            metadata.set(timestamp, note);
            if (metadata.size > 60) metadata.delete(metadata.keys().next().value);
        }
    };
    worker.onerror = () => state("error:无法读取视频中的同步位姿。");
    event.receiver.transform = new RTCRtpScriptTransform(worker);
    vid.srcObject = new MediaStream([event.track]);
    vid.play().catch(() => state("error:Edge 无法播放无线视频。"));
    vid.requestVideoFrameCallback(onVideo);
};

peer.onconnectionstatechange = () => state(peer.connectionState);
window.addEventListener("pagehide", () => peer.close());
setInterval(async () => {
    try {
        const active = await fetch("active", {cache: "no-store"});
        if (active.status === 410 && !releaseRequested) {
            releaseRequested = true;
            peer.close();
            state("released");
        }
    } catch {
        peer.close();
    }
}, 200);

async function connect() {
    const response = await fetch("offer");
    if (!response.ok) throw new Error(await response.text());
    await peer.setRemoteDescription(await response.json());
    await peer.setLocalDescription(await peer.createAnswer());
    if (peer.iceGatheringState !== "complete") {
        await new Promise((resolve) => {
            const check = () => {
                if (peer.iceGatheringState !== "complete") return;
                peer.removeEventListener("icegatheringstatechange", check);
                resolve();
            };
            peer.addEventListener("icegatheringstatechange", check);
            check();
        });
    }
    const result = await fetch("answer", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({type: "answer", data: peer.localDescription.sdp})
    });
    if (!result.ok) throw new Error(await result.text());
}
connect().catch((error) => state("error:" + error.message));
