const startCode = [0, 0, 0, 1, 6, 5];

function frameMetadata(bytes) {
    for (let start = bytes.length - startCode.length; start >= 0; start--) {
        if (!startCode.every((value, index) => bytes[start + index] === value)) continue;
        const payload = [];
        let zeros = 0;
        for (const value of bytes.subarray(start + startCode.length)) {
            if (zeros >= 2 && value === 3) {
                zeros = 0;
                continue;
            }
            payload.push(value);
            zeros = value === 0 ? zeros + 1 : 0;
        }
        let offset = 0;
        let length = 0;
        while (offset < payload.length && payload[offset] === 255) {
            length += 255;
            offset++;
        }
        if (offset >= payload.length) continue;
        length += payload[offset++];
        if (length < 17 || offset + length > payload.length) continue;
        try {
            const json = new TextDecoder().decode(Uint8Array.from(payload.slice(offset + 16, offset + length)));
            return JSON.parse(json);
        } catch {
            continue;
        }
    }
    return null;
}

self.addEventListener("rtctransform", ({transformer}) => {
    transformer.readable.pipeThrough(new TransformStream({
        transform(frame, controller) {
            const note = frameMetadata(new Uint8Array(frame.data));
            if (note) postMessage({timestamp: frame.getMetadata().rtpTimestamp >>> 0, note});
            controller.enqueue(frame);
        }
    })).pipeTo(transformer.writable).catch(() => {});
});
