# Perch 2.0 licence

**Weights:** Apache License 2.0, "Copyright 2025 Google, LLC". Taken from the licence section of the Perch 2.0 model page, which Patrick read and screenshotted on December 16, 2026. Commercial use is allowed under Apache 2.0's terms: keep the licence and notices, and state any changes.

**PyTorch port used here** (`matijama/perch-v2-pytorch` at `70830fb`): its code is Apache 2.0, and its README describes the weights as a format conversion of Google's Apache 2.0 release, with a NOTICE file. That matches the above.

Embedding the port computes: the mean over a 16 x 4 x 1536 time-by-frequency grid. The model page describes the pre-pooling embeddings as 5 x 3 x 1536. The pooled 1,536-dim embedding is what ChirpKit uses, and the port's README says its outputs match the TensorFlow model to float round-off. Still, check this if the spatial embeddings are ever used.
