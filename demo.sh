# inference
python scripts/infer_eye_fix.py --sa2f checkpoints/sa2f_la200.ckpt --avsm checkpoints/avsm_la200.ckpt --streaming --audio ./samples/videos/001/audio.wav --avatar ./samples/images/001.pt --out outputs/cross_id_001.mp4
python scripts/infer_eye_fix.py --sa2f checkpoints/sa2f_la200.ckpt --avsm checkpoints/avsm_la200.ckpt --streaming --audio ./samples/videos/002/audio.wav --avatar ./samples/images/002.pt --out outputs/cross_id_002.mp4
python scripts/infer_eye_fix.py --sa2f checkpoints/sa2f_la200.ckpt --avsm checkpoints/avsm_la200.ckpt --streaming --audio ./samples/videos/003/audio.wav --avatar ./samples/images/003.pt --out outputs/cross_id_003.mp4
python scripts/infer_eye_fix.py --sa2f checkpoints/sa2f_la200.ckpt --avsm checkpoints/avsm_la200.ckpt --streaming --audio ./samples/videos/004/audio.wav --avatar ./samples/images/004.pt --out outputs/cross_id_004.mp4
python scripts/infer_eye_fix.py --sa2f checkpoints/sa2f_la200.ckpt --avsm checkpoints/avsm_la200.ckpt --streaming --audio ./samples/videos/005/audio.wav --avatar ./samples/images/005.pt --out outputs/cross_id_005.mp4
python scripts/infer_eye_fix.py --sa2f checkpoints/sa2f_la200.ckpt --avsm checkpoints/avsm_la200.ckpt --streaming --audio ./samples/videos/006/audio.wav --avatar ./samples/images/006.pt --out outputs/cross_id_006.mp4
python scripts/infer_eye_fix.py --sa2f checkpoints/sa2f_la200.ckpt --avsm checkpoints/avsm_la200.ckpt --streaming --audio ./samples/videos/007/audio.wav --avatar ./samples/images/007.pt --out outputs/cross_id_007.mp4

# ablation
# python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la200.yaml -c configs/ablation/finetune_sa2f.yaml  --trainer.devices "0,"
# python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la200.yaml -c configs/ablation/no_sync.yaml  --trainer.devices "1,"
# python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la200.yaml -c configs/ablation/no_mask.yaml  --trainer.devices "2,"
# python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la200.yaml -c configs/ablation/no_audio.yaml --trainer.devices "3,"