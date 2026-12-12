# 1MAE206---Information-engineering

# JPEG-L explained: how the code works and why

This document explains the code in this repository so that someone who has not seen the project can follow it. It covers the assignment, the files, the theory behind each step, a line-by-line walkthrough of `huffman_code` and `jpeg_l`, the bugs we found, the results, and answers to the questions that came up along the way.

---

## 1. The assignment in one paragraph

We are compressing a photo taken on Mars (the InSight lander). A simplified, lightweight JPEG called **JPEG-L** is the compression scheme. The ISAE logo, which is a tiny drawing on a tether in the photo, must still be **visible** after compression. The tasks are:

1. Implement the **Huffman entropy code** for both kinds of JPEG data (DC and AC components) and assess how good it is.
2. Find the **best quantization factor Q**, meaning the strongest compression where the logo is still visible.
3. Compute the **compression ratio** of JPEG-L.
4. Present it (slides, not covered here).

---

## 2. What each file does

| File | Role |
|---|---|
| `JPEG-L.py` | Main script. Contains `huffman_code`, `jpeg_l(Q)` and a Q sweep that runs when you execute the file. |
| `jpeg_functions.py` | JPEG building blocks: DCT, inverse DCT, zigzag, quantization matrix, category/amplitude, RLE. Provided by the course, not modified. |
| `huffman_functions.py` | Huffman toolbox: probabilities, tree, codebook, compress, decompress, entropy. Provided by the course. One fix: `computeEntropy`. |
| `ISAE_Logo_SEIS_Ground_2.PNG` | The 1024×1024 Mars photo. The logo is on the tether in the lower middle. |
| `q_sweep.png`, `rate_distortion.png`, `ratio_vs_Q.png`, `logo_zoom.png` | Figures produced by the script (and a zoom used to judge the logo). |
| `diagrams/jpegl_pipeline.svg`, `diagrams/code_map.svg` | The two diagrams used in this document. |
| `pyproject.toml`, `uv.lock` | Dependency list (numpy, matplotlib, pillow) for the `uv` project. |

To run it: `uv sync`, then `uv run python JPEG-L.py`. It takes about 30 seconds for the whole sweep.

---

## 3. The big picture

![JPEG-L pipeline](diagrams/jpegl_pipeline.svg)

In words: the image is converted to Y, Cb and Cr planes, cut into 8×8 blocks, transformed with the DCT, and quantized (the blue box). The quantized values are split into the DC path (DPCM, then category + amplitude, then Huffman on the categories) and the AC path (run-length coding, then category + amplitude, then Huffman on the `(run, category)` pairs). The decoder runs the same steps in reverse.

The second diagram shows which file and function does what, and who calls whom:

![Code map](diagrams/code_map.svg)

**Lossy vs lossless.** Only the quantization throws information away. Everything after it (DPCM, RLE, Huffman) is lossless, and the code checks this with `assert` statements.

---

## 4. The theory, step by step

### 4.1 RGB → YCbCr
The image is split into **Y** (brightness) and **Cb, Cr** (colour). The eye is much more sensitive to brightness than to colour, so colour can be compressed harder. The three planes are processed separately with the same tools.

### 4.2 DCT (discrete cosine transform)
Each 8×8 block of pixels becomes an 8×8 block of **frequencies**. The top-left value is the **DC** component (the block's average brightness); the other 63 are **AC** components (finer and finer detail). For a smooth block, almost everything except DC is near zero, which is what makes it compressible.

- Where it is: defined as `DCT` and `DCT_inv` in `jpeg_functions.py`, called inside `jpeg_l` (forward before quantization, inverse after de-quantization).
- It is written with slow nested loops, which is why the script uses an 80×80 crop instead of the full image.

### 4.3 Quantization (the lossy step)
Each DCT value is divided by the matching entry of a quantization matrix and rounded to an integer. High frequencies get big divisors, so they become 0.

- `quantization_matrix(Q)` scales the standard matrix. **Q=50** gives the standard matrix. **Higher Q** = smaller divisors = better quality, bigger file. **Lower Q** = bigger divisors = more distortion, smaller file.
- De-quantization multiplies back, but the rounding lost information: that is the distortion.

### 4.4 Zigzag
The 8×8 block is read in a zigzag order into a 64-element list, so the zeros end up in long runs at the end.

### 4.5 DC and AC are treated differently
- **DC**: large numbers that change little between neighbouring blocks.
- **AC**: small numbers, many zeros.

### 4.6 DC path: DPCM
Instead of storing each DC value, store the **difference from the previous block**. The code line is:

```python
image_DC_DPCM = image_DC[1:N_blocks, i_plane] - image_DC[0:N_blocks-1, i_plane]
```

Example with 5 blocks (Y plane): `DC = [74, 73, 72, 75, 77]`.

| Slice | Indices | Values |
|---|---|---|
| `[1:N_blocks]` | 1, 2, 3, 4 | `[73, 72, 75, 77]` |
| `[0:N_blocks-1]` | 0, 1, 2, 3 | `[74, 73, 72, 75]` |

Subtracting: `[-1, -1, 3, 2]`.

**Why `1:N` and `0:N-1`?** In Python the end of a slice is excluded. The two slices are the same list shifted by one, so each element is paired with its left neighbour: `current − previous`. Both slices have N−1 elements, so the subtraction works.

**Why start at the second value?** A difference needs a previous value, and block 0 has none. Block 0 is the starting point and is kept apart in `image_DC_0`. The decoder rebuilds the values by adding the differences back: `rec[i] = rec[i-1] + diff[i-1]`.

**What is achieved?** The raw DC values are big (74, 73…), but the differences are small (−1, −1, 3, 2). Small numbers need fewer bits, and Huffman gives them short codes. That is the compression.

**Why not include the first value in the difference list?** You could (pretend the previous value is 0 and get 74), which is how the spec writes it. We keep it separate because one large value among ~99 small ones would add a rare category-7 symbol to the Huffman table and distort its probabilities. Sent separately, it costs a fixed number of bits (`FIRST_DC_BITS = 11` in the code).

### 4.7 Category and amplitude
Every integer is described by two things (Table 1 of the spec):

| Value | Category | Amplitude |
|---|---|---|
| 0 | 0 | (none) |
| ±1 | 1 | 1 bit |
| ±2, ±3 | 2 | 2 bits |
| ±4 … ±7 | 3 | 3 bits |

The **category** is the number of bits the value needs. The **amplitude** says which value inside the category it is. Only the category goes through Huffman; the amplitude bits are sent as they are.

### 4.8 AC path: RLE
Run-length encoding replaces runs of zeros. A stream such as `[1, -2, 0, 0, 0, 2, ...]` becomes pairs `(run of zeros before it, value)`, e.g. `(0, 1), (0, -2), (3, 2)`. Runs are capped at 15. Each value is then replaced by its category, giving `(run, category)` pairs, and Huffman is applied to these **pairs** (a 2-D code). The first entry of the list is a dummy `[0, 0]` that `RLE` always adds; it is encoded like any other pair.

### 4.9 Huffman coding
Frequent symbols get short bit strings, rare ones get long ones. Steps:

1. Count how often each symbol occurs and turn counts into probabilities.
2. Repeatedly merge the two least likely nodes into one, building a binary tree.
3. Read each symbol's code off the tree (left = 0, right = 1).

Properties (from the course textbook):
- The code is a **prefix code**, so a bit stream can be decoded without ambiguity.
- The average length L is between the source **entropy** H and H+1: **H ≤ L ≤ H+1**. Entropy is the theoretical minimum bits per symbol (Shannon).

---

## 5. `huffman_code(dico, two_d=False)` — walkthrough

```python
def huffman_code(dico, two_d=False):
    dico = {k: p for k, p in dico.items() if p > 0}
    tree = hj.build_huffman_tree(dico)
    codebook = hj.generate_code_2(tree) if two_d else hj.generate_code(tree)
    if len(dico) == 1:
        codebook = {k: '0' for k in dico}
    return [codebook, hj.build_decoding_dict(codebook), hj.computeEntropy(dico)]
```

**Input.** `dico` is a dictionary `{symbol: probability}`, produced by `dict_freq_numbers` (single numbers, for DC) or `dict_freq_numbers_2` (pairs, for AC). It contains an entry for every symbol in the alphabet, including those that never occur (probability 0.0).

**Step by step:**

1. **Filter out zero probabilities.** Unused symbols would still be given a codeword, which wastes bits and inflates the average length. This is also why, for the Cb and Cr planes, categories 4–7 are "missing": they never occurred in the data, so they have probability 0 and are dropped. (Y has bigger jumps between blocks, so it uses them.)
2. **Build the tree** with `build_huffman_tree`: repeatedly merge the two least likely nodes until one root remains.
3. **Generate the codebook.** `generate_code` walks the tree, adding `0` for a left branch and `1` for a right branch, and returns `{symbol: "bits"}`. For AC the symbols are `(run, category)` tuples, so `generate_code_2` is used (its leaf test handles tuples).
4. **Single-symbol guard.** If only one symbol ever occurs, the tree is a single leaf and its code would be the empty string, which cannot be decoded. We give it the code `'0'`. This happens at very low Q, where whole planes quantize to constants.
5. **Return three things:**
   - `codebook`: used to compress (symbol → bits).
   - the **decoding dictionary** (bits → symbol), built by reversing the codebook: used to decompress.
   - the **entropy** H of the source, used to judge the code: H ≤ L ≤ H+1.

---

## 6. `jpeg_l(Q, verbose=True)` — walkthrough

The function runs the whole pipeline for one value of Q and returns the reconstructed image plus the measurements. It uses the module-level crop `image_trunc` (the YCbCr crop `[644:724, 624:704]`, which contains the logo) and the RGB reference crop `image_orig_crop_rgb`.

### 6.1 Setup
- Build `Q_matrix` for this Q.
- Compute the number of 8×8 blocks (`N_blocks`; 80×80 gives 100).
- Allocate arrays: `image_DC` (one value per block per plane), `image_AC` (63 values per block per plane), their reconstructed twins, and result arrays (`bits_total`, `bits_per_pixel`, entropy/length statistics).

### 6.2 For each plane (Y, Cb, Cr): compression

**a. Per 8×8 block**
1. Take the block from the plane.
2. `fc.DCT` → frequencies.
3. Divide by `Q_matrix` and round → integers (**lossy**).
4. `fc.zigzag` → list of 64 values.
5. Store the first value in `image_DC[block]` and the remaining 63 in `image_AC[block*63 : (block+1)*63]`.

**b. DC components**
1. DPCM (the shifted-slice subtraction from section 4.6).
2. Convert the differences to categories and amplitudes.
3. Count category frequencies over the alphabet 0..16, then call `huffman_code`.
4. `hj.compress` gives the bit string `bits_DC`; `hj.decompress` turns it back into categories; an `assert` confirms the round trip is exact.

**c. AC components**
1. `fc.RLE` over the whole plane's AC stream gives `(run, category)` pairs and a dictionary of amplitudes.
2. Count pair frequencies, then call `huffman_code(..., two_d=True)`.
3. `hj.compress_2` → `bits_AC`; `hj.decompress` → tuples, converted back to lists; `assert` confirms the round trip.

**d. Counting bits**
Per plane, the compressed size is:

```
FIRST_DC_BITS                (first DC value, sent raw)
+ len(bits_DC)               (Huffman-coded DC categories)
+ sum of DC categories       (DC amplitude bits: category i costs i bits)
+ len(bits_AC)               (Huffman-coded AC pairs)
+ sum of AC categories       (AC amplitude bits)
```

Amplitude bits are counted from the category, not from the stored strings, because category 0 costs zero bits.
Then `bits_per_pixel = total / (rows × cols)`.

**e. Huffman performance.** For DC and AC we store the average code length L (`len(bits)/number of symbols`) and the entropy H. They must satisfy H ≤ L ≤ H+1; the run confirms this for every plane and every Q.

### 6.3 Decompression (still inside the plane loop)
1. Convert decoded DC categories plus amplitudes back to differences, then rebuild the DC values by cumulative addition (`rec[i] = rec[i-1] + diff[i-1]`).
2. `fc.RLE_inv` rebuilds the AC stream.
3. For each block: put DC and AC back together (64 values), inverse zigzag, multiply by `Q_matrix` (de-quantize), `fc.DCT_inv`, then **round and clip to 0–255** and store in the plane.

### 6.4 After the three planes
- Assemble the YCbCr image and convert back to RGB.
- **MSE and PSNR** against the original RGB crop measure the distortion.
- **Compression ratio** = original bits (`8 × 3 × rows × cols`) ÷ total compressed bits of the three planes.
- If `verbose`, print the per-plane table; always return a dictionary with the image, bits, ratio, PSNR and statistics.

### 6.5 The sweep (`if __name__ == "__main__":`)
Runs `jpeg_l` for Q = 5, 10, 20 … 90, prints a table, and saves comparison figures (`q_sweep.png`, `rate_distortion.png`, `ratio_vs_Q.png`).

---

## 7. Bugs found in the starting code (and fixed)

| Problem | Effect | Fix |
|---|---|---|
| AC indexing off by one: stored `zz[1:63]` at `block*63+1 : (block+1)*63` | The last AC coefficient was dropped and one slot per block left empty | Store `zz[1:64]` at `block*63 : (block+1)*63`, same on decode |
| Inverse DCT cast to `uint8` without clipping | Values outside 0–255 wrapped around, giving pixel errors up to 245 at Q=50 | `np.clip(np.round(...), 0, 255)` |
| `computeEntropy` divided by `log(2)` after already using `log2` | Wrong entropy | Removed the extra division |
| Unused symbols (probability 0) got codewords | Inflated average length | Filter them out |
| Single-symbol source gave an empty code | Decoding failed at low Q | Give it the code `'0'` |

Check that the pipeline is right: at Q=100 the quantization matrix is all ones, and the error (MSE 2.98) was almost identical to the colour conversion alone (2.79), so the DCT, Huffman and RLE chain is essentially lossless.

---

## 8. Results

| Q | Compression ratio | PSNR (dB) | Logo |
|---|---|---|---|
| 5, 10 | 50, 34 | 23, 26 | Destroyed (blocks, colour shifts) |
| 15–20 | ~22 | 28 | Bird and text smeared and blocky |
| **30** | 17.2 | 29.6 | Bird and "ISAE" recognisable |
| **40** | 14.5 | 30.6 | Cleaner, closest to the original |
| 50 | 12.6 | 31.2 | Little extra gain |
| 90 | 5.2 | 37.5 | Almost identical |

**Recommended Q: about 30–40**, giving a ratio of roughly 14–17:1. The ratio falls steeply at low Q and flattens at high Q; Q=30–40 sits just past the bend. The choice is a visual judgement (PSNR rises smoothly and does not tell you when the logo becomes readable).

Huffman performance: average length L satisfies H ≤ L ≤ H+1 in every plane at every Q we printed, e.g. at Q=50 the Y plane's DC has L = 2.75 and H = 2.70.

---

## 9. Questions that came up (and short answers)

- **What is `dico`?** A dictionary `{symbol: probability}` built by `dict_freq_numbers`. Values sum to 1; it is the source's probability mass function.
- **Why are categories 4–7 missing for Cb and Cr?** They never occurred (probability 0) and were filtered out. Colour changes less than brightness between blocks.
- **Why is the DC for Y so spread out?** Brightness varies more between neighbouring blocks, so Y's DC differences use more categories and cost more bits.
- **Why does the AC part need the `_2` functions?** The AC symbols are `(run, category)` pairs, not single numbers. The 1-D functions would count none and divide by zero.
- **Why does the assert compare lists after `list(pair)`?** `decompress` returns tuples; the original data is lists, and `(0, 3) != [0, 3]` in Python.
- **Why are bit counts built from categories?** Category = number of amplitude bits; category 0 costs zero bits.

---

## 10. Limitations (be honest about these in the presentation)

- The compressed size **excludes the Huffman tables and any file header**, so the true ratio is somewhat lower.
- It is based on an **80×80 crop**: only ~99 DC differences per plane, so the probabilities are noisy.
- Q is judged **visually** on one small logo.
- The DCT is implemented with slow loops, which is why the crop is small.
