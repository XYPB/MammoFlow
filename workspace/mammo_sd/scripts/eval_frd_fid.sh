#!/bin/bash

#SBATCH --job-name=FID_FrD_Evaluation
#SBATCH --comment=FID_FrD_Evaluation
#SBATCH --time=20:00:00
#SBATCH --mail-type=FAIL
#SBATCH --mail-type=END
#SBATCH --mail-type=BEGIN
#SBATCH --mail-user=yuexi.du@yale.edu

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6g
#SBATCH --partition day
#SBATCH --nodes 1
#SBATCH --output=logs/%x_%j.out

###################### CSAW ######################

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut ./data/csaw_test_paired_1k_512_2_cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k/inference_100 cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-ch-fft-csaw-better-40k/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/CA3D-Diff/ca3d_csaw_paired_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-2/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1-linear/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-emd-1e-1-cosine/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-rsna-better-40k-fixed-emd-1e-2-cosine/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-cosine/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-linear/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-cosine/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-linear/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-cancer/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-health/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-health-fix/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-linear/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-3/inference_100_1k cut


# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1-cosine/inference_100_1k cut

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1-no-smooth/inference_100_1k cut
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-2-linear/inference_100_1k cut 
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-2-cosine/inference_100_1k cut 

# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-1-no-smooth/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-2-linear/inference_100_1k cut_enhance 
# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-better-40k-emd-1e-2-cosine/inference_100_1k cut_enhance 


# ./fd_compute.sh ./data/csaw_test_paired_1k_512_cut_enhance runs/sd35-mv-ch-fft-csaw-rsna-vindr-better-40k-contrast/inference_100_1k cut

########### VinDr ############
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut ./data/vindr_test_paired_1k_512_2_cut

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-2/inference_100_1k cut

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-ch-fft-vindr-better-40k/inference_100_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-ch-fft-vindr-better-40k/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/CA3D-Diff/ca3d_vindr_paired_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/CA3D-Diff/ca3d_vindr_paired_1k cut_enhance

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k/inference_100_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-cosine/inference_100_1k cut

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-cosine/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-no-smooth/inference_100_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-no-smooth/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast/inference_100_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-cosine/inference_100_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-linear/inference_100_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-cosine/inference_100_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-linear/inference_100_1k cut

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-3/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-3/inference_100_1k cut
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1/inference_100_1k cut

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-3/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-vindr-fft-short-512-40k/inference_100_1k cut

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-ch-fft-csaw-rsna-vindr-better-40k-contrast/inference_100_1k cut


# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-ch-fft-vindr-better-40k/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-ch-fft-vindr-better-40k/inference_100_1k cut


./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-linear/inference_100_1k cut

./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-2-cosine/inference_100_1k cut

./fd_compute.sh ./data/vindr_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-2-linear/inference_100_1k cut

./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-1-linear/inference_100_1k cut_enhance

./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-2-cosine/inference_100_1k cut_enhance

./fd_compute.sh ./data/vindr_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-vindr-better-40k-emd-1e-2-linear/inference_100_1k cut_enhance

########### RSNA ############

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut ./data/rsna_test_paired_1k_512_2_cut

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance ./data/rsna_test_paired_1k_512_2_cut_enhance

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut runs/CA3D-Diff/ca3d_rsna_paired_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/CA3D-Diff/ca3d_rsna_paired_1k cut_enhance

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-40k/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-40k-contrast/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-1-cosine/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-2-cosine/inference_100_1k cut

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-2-linear cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-2 cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-1-linear cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1-cosine cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1-linear cut

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-40k-emd-1e-1/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-40k-emd-1e-2/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-emd-1e-1/inference_100_1k cut


# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-cosine/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1-linear/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-cosine/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-contrast-emd-1e-1-linear/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-cancer/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-health/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-cosine-health-fix/inference_100_1k cut_enhance
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-csaw-rsna-vindr-better-40k-fixed-emd-1e-1-linear/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-contrast-40k-emd-1e-2/inference_100_1k cut

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-ch-fft-csaw-rsna-vindr-better-40k-contrast/inference_100_1k cut


# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-ch-fft-rsna-better-40k/inference_100_1k cut_enhance

# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut runs/sd35-mv-ch-fft-rsna-better-40k/inference_100_1k cut


# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut runs/sd35-mv-sbs-fft-rsna-better-40k-emd-1e-3/inference_100_1k cut
# ./fd_compute.sh ./data/rsna_test_paired_1k_512_cut_enhance runs/sd35-mv-sbs-fft-rsna-better-40k-emd-1e-3/inference_100_1k cut_enhance