# Which BirdNET file is the reference

**Reference (training):** `BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`, 51,726,412 bytes, MD5 `6c7c42106e56550fc8563adb31bc120e`, from BirdNET-Analyzer's `checkpoints/V2.4/`. The October 2025 extraction loaded this file. Re-extracting 80 sampled rows (40 train, 40 validation) with it matches `data/embeddings/combined/` at cosine 0.9999998 or better on all 80.

**Production (SoundCurious), checked December 16, 2026:** `BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite`, 25,932,528 bytes. This is a **mismatch between training and serving**. Not changed.

How we know:

- `/models/chirpkit/birdnet/` on the production volume holds the FP16 file, dated June 29.
- SoundCurious pins ChirpKit at `bd60419`. There, `BirdNETEmbeddingExtractor._init_with_analyzer` loads the FP16 file whenever that folder exists, and BirdNET-Analyzer's bundled FP32 file only when it doesn't.
- This follows from the code and the folder listing. The startup log line naming the file was no longer available.

Size of the difference: on the same 80 rows, FP16 embeddings match the stored ones at 0.999 or better on 73, with a minimum of 0.994.

The FP16 download on this Mac and in ChirpKit's v0.2.0 release has MD5 `b1c981fe261910b473b9b7eec9ebcd4e`.

When re-extracting BirdNET embeddings for training or comparison, make sure FP32 really loads. If `~/.chirpkit/models/birdnet/` exists, the extractor picks FP16, and BirdNET-Analyzer's `load_model()` keeps an already loaded interpreter even if `MODEL_PATH` changes.
