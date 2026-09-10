#!/bin/bash

#SBATCH --job-name=Alignment_Score_Evaluation
#SBATCH --comment=Alignment_Score_Evaluation
#SBATCH --time=20:00:00
#SBATCH --mail-type=FAIL
#SBATCH --mail-type=END
#SBATCH --mail-type=BEGIN
#SBATCH --mail-user=yuexi.du@yale.edu

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=6g
#SBATCH --partition day
#SBATCH --nodes 1
#SBATCH --output=logs/%x_%j.out

git pull

################ CSAW ################
# python compute_alignment_score.py --recompute --image_dir ./data/csaw_test_paired_1k_1024 --num_workers 12 --compare_shuffle --save_intermediate

# python compute_alignment_score.py --recompute --image_dir ./data/csaw_test_paired_1k_1024 --num_workers 12 --compare_dir ./data/csaw_test_paired_1k_1024_2 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k/inference_100_1k --num_workers 12 --compare_dir  ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k/inference_100 --num_workers 12 --compare_dir  ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-ch-fft-csaw-better-40k/inference_100_1k --num_workers 12 --compare_dir  ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/CA3D-Diff/ca3d_csaw_paired_1k/ --num_workers 12 --compare_dir  ./data/csaw_test_paired_1k_1024 --save_intermediate


# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1/inference_100_1k --num_workers 12 --compare_dir  ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-2/inference_100_1k --num_workers 12 --compare_dir  ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1-linear/inference_100_1k --num_workers 12 --compare_dir  ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-contrast-emd-1e-2-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-contrast-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-emd-1e-2-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate


# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-linear/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-linear/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-cancer/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-health/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-health-fix/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-linear/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-3/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate


# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1-no-smooth/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-2-linear/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-2-cosine/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate


# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-ch-fft-csaw-rsna-vindr-better-40k-contrast/inference_100_1k --compare_dir ./data/csaw_test_paired_1k_1024 --save_intermediate --contrast_enhance


############### VINDR ###############

# python compute_alignment_score.py --recompute --image_dir ./data/vindr_test_paired_1k_1024 --num_workers 12 --compare_dir ./data/vindr_test_paired_1k_1024_2 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir ./data/vindr_test_paired_1k_1024 --num_workers 12 --compare_shuffle --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/CA3D-Diff/ca3d_vindr_paired_1k/ --num_workers 12 --compare_dir  ./data/vindr_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --image_dir runs/CA3D-Diff/ca3d_vindr_paired_1k/ --num_workers 12 --compare_dir  ./data/vindr_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-cosine/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-linear/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-linear/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-no-smooth/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-no-smooth/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-2/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-3/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-ch-fft-vindr-better-40k/inference_100_1k  --num_workers 12 --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k/inference_100_1k --num_workers 12 --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-cosine/inference_100_1k --num_workers 12 --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-ch-fft-csaw-rsna-vindr-better-40k-contrast/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 8 --image_dir runs/sd35-mv-ch-fft-vindr-better-40k/inference_100_1k --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 8 --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-linear/inference_100_1k  --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 8 --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-2-cosine/inference_100_1k  --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 8 --image_dir runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-2-linear/inference_100_1k  --compare_dir ./data/vindr_test_paired_1k_1024 --save_intermediate




############### RSNA ###############

# python compute_alignment_score.py --recompute --image_dir runs/CA3D-Diff/ca3d_rsna_paired_1k/ --num_workers 12 --compare_dir  ./data/rsna_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/CA3D-Diff/ca3d_rsna_paired_1k/ --num_workers 12 --compare_dir  ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir ./data/rsna_test_paired_1k_1024 --num_workers 12 --compare_shuffle --save_intermediate

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-40k/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-40k-contrast/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-1/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-2-linear/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-2/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-1-linear/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1-cosine/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1-linear/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-1-cosine/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-2-cosine/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-40k-emd-1e-1/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --image_dir runs/sd35-mv-sbs-fft-rsna-better-40k-emd-1e-2/inference_100_1k --num_workers 12 --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance


# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-contrast-emd-1e-2-cosine/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-contrast-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-emd-1e-2-cosine/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-cosine/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-linear/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-linear/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-cancer/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-health/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-health-fix/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-linear/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-sbs-fft-rsna-better-contrast-40k-emd-1e-2/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-ch-fft-csaw-rsna-vindr-better-40k-contrast/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance

# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-ch-fft-rsna-better-40k/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
# python compute_alignment_score.py --recompute --num_workers 12 --image_dir runs/sd35-mv-ch-fft-rsna-better-40k/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate


python compute_alignment_score.py --recompute --num_workers 8 --image_dir runs/sd35-mv-sbs-fft-rsna-better-40k-emd-1e-3/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate --contrast_enhance
python compute_alignment_score.py --recompute --num_workers 8 --image_dir runs/sd35-mv-sbs-fft-rsna-better-40k-emd-1e-3/inference_100_1k --compare_dir ./data/rsna_test_paired_1k_1024 --save_intermediate