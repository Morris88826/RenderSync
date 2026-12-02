1. Train the three SA2F models. They're independent, so you can run them in parallel:
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la0.yaml   --trainer.logger.name sa2f_la0
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la80.yaml  --trainer.logger.name sa2f_la80
python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la200.yaml --trainer.logger.name sa2f_la200
Each run writes to logs/RenderSync/<run id>/ (checkpoints and config.yaml).

2. Copy the best checkpoint of each into the path the AVSM configs read:
cp logs/RenderSync/<la0 run id>/checkpoints/<best>.ckpt   checkpoints/sa2f_la0.ckpt
cp logs/RenderSync/<la80 run id>/checkpoints/<best>.ckpt  checkpoints/sa2f_la80.ckpt
cp logs/RenderSync/<la200 run id>/checkpoints/<best>.ckpt checkpoints/sa2f_la200.ckpt

3. Evaluate the three SA2F models in streaming mode and pick the main one (la0 or la200). The streaming evaluation and inference code for the new models isn't written yet (gap 1). That has to come before this step.

4. Re-measure λ_mask for the chosen SA2F, then update mask_loss in configs/avsm/la<main>.yaml and in the paper. avsm_grad_balance.py hasn't been ported to the clean repo yet; it only exists in the research repo.

5. Train the main AVSM:
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la<main>.yaml --trainer.logger.name avsm_la<main>

6. Run the five ablations on the same SA2F:
for a in no_sync no_mask direct no_audio finetune_sa2f; do
  python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la<main>.yaml -c configs/ablation/$a.yaml \
      --trainer.logger.name avsm_la<main>_$a
done
Run them one after another, or in parallel on different GPUs. Each AVSM config defaults to 2 GPUs.

7. Train AVSM on the other lookahead(s) for the "+ AVSM" rows of Table R3b:
python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la<other>.yaml --trainer.logger.name avsm_la<other>

8. Evaluate everything for Tables R1, R1b, R2 and R3a/b. This needs the streaming evaluation code from gap 1.