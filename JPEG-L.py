
"""
Created on Sun Nov 28 18:27:32 2021

@author: m.benammar
for academic purposes only
"""

from matplotlib import pyplot
import numpy as np
from PIL import Image as im
import jpeg_functions as fc
import huffman_functions as hj

# ---------------------------------------------------------------
#                       Image preparation
# ---------------------------------------------------------------
# Open the image (obtain an RGB image)
image_origin = im.open("ISAE_Logo_SEIS_Ground_2.PNG")
image_origin_eval = np.array(image_origin)

# Transform into YCrBR
image_ycbcr = image_origin.convert('YCbCr')
image_ycbcr_eval= np.array(image_ycbcr)

#  Troncate the image (to make simulations faster): the crop contains the ISAE logo
image_trunc = image_ycbcr_eval[644:724,624:704]
image_orig_crop_rgb = image_origin_eval[644:724,624:704]   # reference (RGB) for the distortion measures

FIRST_DC_BITS = 11  # fixed cost of the first (uncompressed) DC value of each plane


def huffman_code(dico, two_d=False):
    """ Build the Huffman codebook of a probability dictionary (zero probabilities are removed).
        Returns [codebook, decoding dictionary, entropy of the source] """
    dico = {k: p for k, p in dico.items() if p > 0}
    tree = hj.build_huffman_tree(dico)
    codebook = hj.generate_code_2(tree) if two_d else hj.generate_code(tree)
    if len(dico) == 1:                      # degenerate source: one symbol only -> give it the code '0'
        codebook = {k: '0' for k in dico}
    return [codebook, hj.build_decoding_dict(codebook), hj.computeEntropy(dico)]


def jpeg_l(Q, verbose=True):
    """ Compress then decompress the cropped image with quality factor Q.
        Returns a dictionary with the reconstructed RGB image and the performance measures """
    Q_matrix = fc.quantization_matrix(Q) # Quantization matrix

    # Initializations
    n_row = np.size(image_trunc,0) # Number of rows
    n_col = np.size(image_trunc,1)  # Number of columns
    N_blocks =  (np.round(n_row/8 * n_col/8 )).astype(np.int32) # Number of (8x8) blocks

    image_plane_rec = np.zeros((n_row,n_col,3),dtype=np.uint8)
    image_DC = np.zeros((N_blocks.astype(np.int32),3), dtype = np.int32)
    image_DC_rec = np.zeros((N_blocks.astype(np.int32),3), dtype = np.int32)
    image_AC = np.zeros((63*N_blocks,3),dtype = np.int32 )
    image_AC_rec = np.zeros((63*N_blocks,3),dtype = np.int32 )
    bits_per_pixel=np.zeros( 3 )
    bits_total=np.zeros( 3 )
    stats = {k: np.zeros(3) for k in ['H_DC','L_DC','H_AC','L_AC']}  # entropy and average code length

    # ---------------------------------------------------------------
    #                          Compression
    #  --------------------------------------------------------------
    for i_plane in range(0,3):

        # Select a plane  Y, Cb, or Cr
        image_plane = image_trunc[:,:,i_plane]

        for i_row in range(0,n_row,8):
            for j_col in range(0,n_col,8):

                #  Compute the block number
                block_number =( np.round(i_row/8*(n_row/8)+ j_col/8 )).astype(np.int32)

                # Select of block of 8 by 8 pixels
                image_plane_block = image_plane[i_row:i_row+8, j_col:j_col+8]

                # DCT transform
                image_dct = fc.DCT(image_plane_block)

                # Quantization
                image_dct_quant = np.round(image_dct/Q_matrix ).astype(np.int32)

                # Zigzag reading
                image_dct_quant_zgzg =  fc.zigzag(image_dct_quant)

                # Separate DC and AC components (1 DC + 63 AC per block)
                image_DC[block_number,i_plane] = image_dct_quant_zgzg[0]
                image_AC[block_number*63:(block_number+1)*63,i_plane] = image_dct_quant_zgzg[1:64]

        # ---- DC components processing
        # DPCM coding over DC components
        image_DC_DPCM = image_DC[1:N_blocks,i_plane] - image_DC[0:N_blocks-1,i_plane]
        image_DC_0 = image_DC[0,i_plane] # first DC constant (not compressed)

        #  Map the resulting values in categoeries and amplitudes
        image_DC_DPCM_cat = fc.DC_category_vect(image_DC_DPCM)
        image_DC_DPCM_amp = fc.DC_amplitude_vect(image_DC_DPCM)
        list_image_cat_DC = np.ndarray.tolist(image_DC_DPCM_cat)  # create a list of DC components
       
        # --------------------------Huffman on DC components ---------------------------------
        alphabet = list(range(0,17)) # 17 categories (0 to 16)
        [dico,nbr_chr] = hj.dict_freq_numbers(list_image_cat_DC,alphabet) # frequency of each category
        [codebook_DC, dec_DC, H_DC] = huffman_code(dico)

        # Compress with Huffman
        bits_DC = hj.compress(list_image_cat_DC,codebook_DC)
        # Decompress with Huffman
        decompressed_cat_DC = hj.decompress(bits_DC,dec_DC)
        assert decompressed_cat_DC == list_image_cat_DC, "Decompressed DC data does not match original data"
        # -------------------------------------------------------------------------------------

        # ---- AC components processing
        # RLE coding over AC components
        AC_coeff = image_AC[:,i_plane]
        [AC_coeff_rl, AC_coeff_amp]= fc.RLE(AC_coeff)
        print("value rle",AC_coeff_rl) # AC_coeff_rl is a list of lists, each sublist contains a run and a category. Run = number of zeros before the non-zero value, category = number of bits needed to represent the non-zero value
        list_image_rl_AC = np.ndarray.tolist(AC_coeff_rl)
        

        # --------------------------Huffman on AC components ---------------------------------
        alphabet_AC = list(range(0,17)) # runs (0-15) and categories (0-16) both fit in 0..16
        [dico_AC,nbr_chr_AC] = hj.dict_freq_numbers_2(list_image_rl_AC,alphabet_AC) # frequency of each (run, category) pair
        [codebook_AC, dec_AC, H_AC] = huffman_code(dico_AC, two_d=True)

        # Compress with Huffman
        bits_AC = hj.compress_2(list_image_rl_AC,codebook_AC)
        # Decompress with Huffman
        decompressed_cat_AC = [list(pair) for pair in hj.decompress(bits_AC,dec_AC)] # tuples -> lists
        assert decompressed_cat_AC == list_image_rl_AC, "Decompressed AC data does not match original data"
        # -------------------------------------------------------------------------------------

        # --------------------------------nb of bits / pixel ---------------------
        bits_DC_huff = len(bits_DC)                                   # Huffman-coded DC categories
        bits_DC_amp  = int(np.sum(list_image_cat_DC))                 # DC amplitudes: category i -> i bits
        bits_AC_huff = len(bits_AC)                                   # Huffman-coded (run, category) pairs
        bits_AC_amp  = int(sum(pair[1] for pair in list_image_rl_AC)) # AC amplitudes: category i -> i bits

        bits_total[i_plane] = FIRST_DC_BITS + bits_DC_huff + bits_DC_amp + bits_AC_huff + bits_AC_amp
        bits_per_pixel[i_plane] = bits_total[i_plane] / (n_row*n_col)

        # Huffman performance: average length (bits/symbol) versus entropy
        stats['H_DC'][i_plane] = H_DC
        stats['L_DC'][i_plane] = bits_DC_huff/len(list_image_cat_DC)
        stats['H_AC'][i_plane] = H_AC
        stats['L_AC'][i_plane] = bits_AC_huff/len(list_image_rl_AC)

        # ---------------------------------------------------------------
        #                      Decompression
        #  --------------------------------------------------------------
        # ---- DC components processing
        # Map the  categories and amplitudes DC components back into values
        decompressed_cat_DC = np.array(decompressed_cat_DC)
        image_DC_DPCM_rec = (fc.cat_ampl_to_DC_vect(decompressed_cat_DC,image_DC_DPCM_amp))

        # DPCM decoding of DC components
        image_DC_rec[0,i_plane]=image_DC_0
        for i_block in range(1,N_blocks):
            image_DC_rec[i_block,i_plane]= image_DC_rec[i_block-1,i_plane] + image_DC_DPCM_rec[i_block-1]

        # ---- AC components processing
        # Map AC components back into their original values
        decompressed_cat_AC = np.array(decompressed_cat_AC)
        image_AC_rec[:,i_plane] =  fc.RLE_inv(decompressed_cat_AC,AC_coeff_amp)

        for i_row in range(0,n_row,8):
            for j_col in range(0,n_col,8):

                block_number = (np.round(i_row/8*(n_row/8)+ j_col/8 )).astype(np.int32)

                # Combining AC and DC components
                image_dct_quant_zgzg_rec = np.zeros(64, dtype= np.int32)
                image_dct_quant_zgzg_rec[1:64]= image_AC_rec[block_number*63:(block_number+1)*63,i_plane]
                image_dct_quant_zgzg_rec[0] = image_DC_rec[block_number,i_plane]

                # Inverse zigzag reading
                image_dct_quant_rec = fc.zigzag_inv(image_dct_quant_zgzg_rec)

                # De-Quantization
                image_dct_rec = image_dct_quant_rec*Q_matrix

                # Inverse DCT (rounded and clipped to the valid pixel range, otherwise values wrap around in uint8)
                image_rec =  fc.DCT_inv(image_dct_rec)
                image_plane_rec[i_row:i_row+8, j_col:j_col+8,i_plane ] = np.clip(np.round(image_rec),0,255).astype(np.uint8)

    # Recovering the image from the array of YCbCr
    image_ycbcr_rec = im.fromarray(image_plane_rec,'YCbCr')

    # Convert back to RGB
    image_rec =  image_ycbcr_rec.convert('RGB')

    # Distortion and compression measures
    mse = np.mean((np.array(image_rec).astype(float) - image_orig_crop_rgb.astype(float))**2)
    psnr = 10*np.log10(255**2/mse)
    original_bits = 8*3*n_row*n_col
    compression_ratio = original_bits/np.sum(bits_total)

    if verbose:
        print("Q =", Q)
        for i_plane, name in enumerate(['Y ','Cb','Cr']):
            print("  ", name, ": total bits =", int(bits_total[i_plane]), ", bits/pixel = %.3f" % bits_per_pixel[i_plane],
                  "| DC: L = %.2f, H = %.2f" % (stats['L_DC'][i_plane], stats['H_DC'][i_plane]),
                  "| AC: L = %.2f, H = %.2f" % (stats['L_AC'][i_plane], stats['H_AC'][i_plane]))
        print("   total bits/pixel = %.3f, compression ratio = %.2f, PSNR = %.2f dB" % (np.sum(bits_total)/(n_row*n_col), compression_ratio, psnr))

    return {'Q':Q, 'image':image_rec, 'bits_per_pixel':bits_per_pixel, 'bits_total':bits_total,
            'ratio':compression_ratio, 'psnr':psnr, 'mse':mse, **stats}


if __name__ == "__main__":

    # ---------------------------------------------------------------
    #          Sweep over the quality factor Q (find the best Q)
    # ---------------------------------------------------------------
    Q_list = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    results = [jpeg_l(Q) for Q in Q_list]

    print("\n  Q | bits/pixel | ratio | PSNR (dB)")
    for r in results:
        print("%3d | %10.3f | %5.2f | %6.2f" % (r['Q'], np.sum(r['bits_total'])/image_trunc.shape[0]/image_trunc.shape[1], r['ratio'], r['psnr']))

    # Visual comparison: original crop and reconstructions
    fig, axes = pyplot.subplots(3,4, figsize=(12,9))
    axes = axes.flatten()
    axes[0].imshow(image_orig_crop_rgb, interpolation='nearest'); axes[0].set_title("Original")
    for ax, r in zip(axes[1:], results):
        ax.imshow(r['image'], interpolation='nearest')
        ax.set_title("Q=%d, ratio %.1f, %.1f dB" % (r['Q'], r['ratio'], r['psnr']))
    for ax in axes[len(results)+1:]:
        ax.axis('off')
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    pyplot.tight_layout()
    pyplot.savefig("q_sweep.png", dpi=120)

    # Rate-distortion curve
    pyplot.figure()
    pyplot.plot([r['ratio'] for r in results], [r['psnr'] for r in results], 'o-')
    for r in results:
        pyplot.annotate("Q=%d" % r['Q'], (r['ratio'], r['psnr']))
    pyplot.xlabel("Compression ratio"); pyplot.ylabel("PSNR (dB)"); pyplot.grid(True)
    pyplot.savefig("rate_distortion.png", dpi=120)

    # Compression ratio versus quality factor Q
    pyplot.figure()
    pyplot.plot([r['Q'] for r in results], [r['ratio'] for r in results], 'o-')
    for r in results:
        pyplot.annotate("%.1f" % r['ratio'], (r['Q'], r['ratio']), textcoords="offset points", xytext=(4,6))
    pyplot.xlabel("Quality factor Q"); pyplot.ylabel("Compression ratio"); pyplot.grid(True)
    pyplot.title("Compression ratio vs quality factor")
    pyplot.savefig("ratio_vs_Q.png", dpi=120)
    pyplot.show()
