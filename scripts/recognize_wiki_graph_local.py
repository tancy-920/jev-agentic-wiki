"""Read a PNG from stdin with installed PP-OCRv5 Server models and no network."""

import hashlib
import json
import os
import socket
import sys
from io import BytesIO
from pathlib import Path

MODEL_HASHES = {
    "det": "0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad",
    "rec": "e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a",
}


def main(runtime: Path, backend: str) -> None:
    def deny_network(*_args, **_kwargs):
        raise RuntimeError("This OCR process only uses local files")

    socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = deny_network
    sys.path.insert(0, str(runtime / "site-packages"))
    import numpy as np
    from PIL import Image
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

    engines = {"onnxruntime": EngineType.ONNXRUNTIME, "openvino": EngineType.OPENVINO}
    engine = engines[backend]
    params = {
        "Global.use_cls": False, "Global.text_score": .5,
        "Det.limit_side_len": 2500, "Det.limit_type": "max",
        "EngineConfig.onnxruntime.intra_op_num_threads": 4,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.openvino.inference_num_threads": min(12, os.cpu_count() or 1),
    }
    for kind, task in (("det", "Det"), ("rec", "Rec")):
        path = runtime / "models" / f"ch_PP-OCRv5_{kind}_server.onnx"
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != MODEL_HASHES[kind]:
                raise ValueError(f"Local OCR model failed checksum verification: {path.name}")
        params.update({
            f"{task}.engine_type": engine,
            f"{task}.ocr_version": OCRVersion.PPOCRV5,
            f"{task}.model_type": ModelType.SERVER,
            f"{task}.model_path": str(path),
        })
    with Image.open(BytesIO(sys.stdin.buffer.read()), formats=("PNG",)) as image:
        if max(image.size) > 2500:
            raise ValueError("The input image exceeds the local OCR size limit")
        pixels = np.array(image.convert("RGB"))[:, :, ::-1].copy()
    output = RapidOCR(params=params)(pixels, use_cls=False)
    lines = []
    if output.boxes is not None and output.txts is not None:
        for text, quad, score in zip(output.txts, output.boxes.tolist(), output.scores, strict=True):
            xs, ys = zip(*quad, strict=True)
            lines.append({"text": text, "box": [min(xs), min(ys), max(xs), max(ys)], "score": float(score)})
    sys.stdout.write(json.dumps({"lines": lines}))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "onnxruntime")
