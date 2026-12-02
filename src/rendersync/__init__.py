"""RenderSync training code.

    models/     networks: audio encoder (frozen), SA2F, AVSM refiner, renderer (frozen), SyncNet (frozen)
    data/       SA2F and AVSM data modules
    training/   Lightning modules: SA2FModule (stage 1), AVSMModule (stage 2)
    layers/     streaming conv / transformer building blocks (from Kyutai's Moshi / Mimi)
Third-party code (GAGAvatar renderer, DINOv2, SyncNet + S3FD) is in third_party/ at the repo root.
"""
