package com.example.player.dsp

import kotlin.math.exp
import kotlin.math.tanh

/**
 * Zero-allocation, causal INT8 neural 4-stem separator kernel (`AuraStemNet`).
 *
 * Bit-identical math to `assets/aura/aura_stem4_int8.onnx`:
 *   x1     = tanh(features @ W_in + b_in)                       [HID_DIM]
 *   z      = sigmoid(x1 @ W_z + h @ U_z + b_z)                  [HID_DIM]
 *   r      = sigmoid(x1 @ W_r + h @ U_r + b_r)                  [HID_DIM]
 *   n      = tanh(x1 @ W_n + (r * h) @ U_n + b_n)               [HID_DIM]
 *   h_next = (1 - z) * h + z * n                                [HID_DIM]
 *   masks  = softmax_4(h_next @ W_out + b_out)                  [BANDS x STEMS]
 *
 * Executes with zero heap allocations per STFT hop.
 */
class CausalStemNetInt8 {
    private val inDim = AuraStemNetWeights.IN_DIM
    private val hidDim = AuraStemNetWeights.HID_DIM
    private val bands = AuraStemNetWeights.BANDS
    private val stems = AuraStemNetWeights.STEMS
    private val outDim = AuraStemNetWeights.OUT_DIM

    // Pre-dequantized and pre-transposed to contiguous row-major [outRow * inCols + k] once at construction
    private val wInT: FloatArray
    private val wZT: FloatArray
    private val uZT: FloatArray
    private val wRT: FloatArray
    private val uRT: FloatArray
    private val wNT: FloatArray
    private val uNT: FloatArray
    private val wOutT: FloatArray

    private val bIn: FloatArray
    private val bZ: FloatArray
    private val bR: FloatArray
    private val bN: FloatArray
    private val bOut: FloatArray

    // Reusable zero-alloc activation & recurrent state buffers
    private val x1 = FloatArray(hidDim)
    private val zGate = FloatArray(hidDim)
    private val rh = FloatArray(hidDim)
    private val hState = FloatArray(hidDim)
    private val logits = FloatArray(outDim)

    init {
        val rawW = decodeBase64(AuraStemNetWeights.WEIGHTS_INT8_B64)
        val rawB = decodeBase64(AuraStemNetWeights.BIASES_INT16_B64)
        val scales = AuraStemNetWeights.WEIGHT_SCALES

        var wOff = 0
        fun takeWeightTransposed(inRows: Int, outCols: Int, scaleIdx: Int): FloatArray {
            val s = scales[scaleIdx]
            val arr = FloatArray(inRows * outCols)
            for (r in 0 until inRows) {
                val srcRow = wOff + r * outCols
                for (c in 0 until outCols) {
                    arr[c * inRows + r] = rawW[srcRow + c].toInt() * s
                }
            }
            wOff += inRows * outCols
            return arr
        }

        wInT = takeWeightTransposed(inDim, hidDim, 0)
        wZT = takeWeightTransposed(hidDim, hidDim, 1)
        uZT = takeWeightTransposed(hidDim, hidDim, 2)
        wRT = takeWeightTransposed(hidDim, hidDim, 3)
        uRT = takeWeightTransposed(hidDim, hidDim, 4)
        wNT = takeWeightTransposed(hidDim, hidDim, 5)
        uNT = takeWeightTransposed(hidDim, hidDim, 6)
        wOutT = takeWeightTransposed(hidDim, outDim, 7)

        val bScale = AuraStemNetWeights.BIAS_SCALE
        var bOff = 0
        fun takeBias(count: Int): FloatArray {
            val arr = FloatArray(count)
            for (i in 0 until count) {
                val lo = rawB[bOff].toInt() and 0xFF
                val hi = rawB[bOff + 1].toInt()
                val q16 = (hi shl 8) or lo
                arr[i] = q16 * bScale
                bOff += 2
            }
            return arr
        }

        bIn = takeBias(hidDim)
        bZ = takeBias(hidDim)
        bR = takeBias(hidDim)
        bN = takeBias(hidDim)
        bOut = takeBias(outDim)
    }

    fun reset() {
        hState.fill(0f)
    }

    /** Copies the current 32-dim causal GRU state into [dst] (for ONNX parity testing & fallback handoff). */
    fun copyHiddenStateTo(dst: FloatArray) {
        System.arraycopy(hState, 0, dst, 0, hidDim)
    }

    /** Restores the 32-dim causal GRU state from [src] without heap allocation (used on ONNX runtime fallback). */
    fun setHiddenState(src: FloatArray) {
        System.arraycopy(src, 0, hState, 0, hidDim)
    }

    /**
     * Runs one causal forward step with strictly zero heap allocations.
     * @param features Length-IN_DIM level-invariant acoustic-spatial feature vector.
     * @param outMasks Length-OUT_DIM output array receiving BANDS x STEMS soft masks (sum == 1 per band).
     */
    fun infer(features: FloatArray, outMasks: FloatArray) {
        val inD = inDim
        val h = hidDim
        val outD = outDim
        val inD4 = inD and 3.inv()
        val h4 = h and 3.inv()

        // Layer 1: x1 = tanh(features @ W_in + b_in) — contiguous row-major 4x unrolled
        val wIn = wInT
        val x1Arr = x1
        for (c in 0 until h) {
            var s0 = bIn[c]
            var s1 = 0f
            var s2 = 0f
            var s3 = 0f
            val base = c * inD
            var k = 0
            while (k < inD4) {
                s0 += features[k] * wIn[base + k]
                s1 += features[k + 1] * wIn[base + k + 1]
                s2 += features[k + 2] * wIn[base + k + 2]
                s3 += features[k + 3] * wIn[base + k + 3]
                k += 4
            }
            while (k < inD) {
                s0 += features[k] * wIn[base + k]
                k++
            }
            x1Arr[c] = tanh(((s0 + s1) + (s2 + s3)).toDouble()).toFloat()
        }

        // Layer 2: Fused Causal GRU gates z & r — single load of x1[k..k+3] and hState[k..k+3]
        val wZ = wZT
        val uZ = uZT
        val wR = wRT
        val uR = uRT
        val hArr = hState
        val zArr = zGate
        val rhArr = rh
        for (c in 0 until h) {
            var sz0 = bZ[c]
            var sz1 = 0f
            var sz2 = 0f
            var sz3 = 0f
            var sr0 = bR[c]
            var sr1 = 0f
            var sr2 = 0f
            var sr3 = 0f
            val base = c * h
            var k = 0
            while (k < h4) {
                val x0 = x1Arr[k]; val x1v = x1Arr[k + 1]; val x2 = x1Arr[k + 2]; val x3 = x1Arr[k + 3]
                val h0 = hArr[k]; val h1 = hArr[k + 1]; val h2 = hArr[k + 2]; val h3 = hArr[k + 3]
                val i0 = base + k
                sz0 += x0 * wZ[i0] + h0 * uZ[i0]
                sz1 += x1v * wZ[i0 + 1] + h1 * uZ[i0 + 1]
                sz2 += x2 * wZ[i0 + 2] + h2 * uZ[i0 + 2]
                sz3 += x3 * wZ[i0 + 3] + h3 * uZ[i0 + 3]
                sr0 += x0 * wR[i0] + h0 * uR[i0]
                sr1 += x1v * wR[i0 + 1] + h1 * uR[i0 + 1]
                sr2 += x2 * wR[i0 + 2] + h2 * uR[i0 + 2]
                sr3 += x3 * wR[i0 + 3] + h3 * uR[i0 + 3]
                k += 4
            }
            while (k < h) {
                val xv = x1Arr[k]
                val hv = hArr[k]
                val idx = base + k
                sz0 += xv * wZ[idx] + hv * uZ[idx]
                sr0 += xv * wR[idx] + hv * uR[idx]
                k++
            }
            val zg = sigmoid((sz0 + sz1) + (sz2 + sz3))
            val rg = sigmoid((sr0 + sr1) + (sr2 + sr3))
            zArr[c] = zg
            rhArr[c] = rg * hArr[c]
        }

        // Candidate n & state update h_next = (1 - z) * h + z * n
        val wN = wNT
        val uN = uNT
        for (c in 0 until h) {
            var sn0 = bN[c]
            var sn1 = 0f
            var sn2 = 0f
            var sn3 = 0f
            val base = c * h
            var k = 0
            while (k < h4) {
                val i0 = base + k
                sn0 += x1Arr[k] * wN[i0] + rhArr[k] * uN[i0]
                sn1 += x1Arr[k + 1] * wN[i0 + 1] + rhArr[k + 1] * uN[i0 + 1]
                sn2 += x1Arr[k + 2] * wN[i0 + 2] + rhArr[k + 2] * uN[i0 + 2]
                sn3 += x1Arr[k + 3] * wN[i0 + 3] + rhArr[k + 3] * uN[i0 + 3]
                k += 4
            }
            while (k < h) {
                val idx = base + k
                sn0 += x1Arr[k] * wN[idx] + rhArr[k] * uN[idx]
                k++
            }
            val nc = tanh(((sn0 + sn1) + (sn2 + sn3)).toDouble()).toFloat()
            val zg = zArr[c]
            hArr[c] = (1f - zg) * hArr[c] + zg * nc
        }

        // Layer 3: logits = h_next @ W_out + b_out -> per-band 4-stem Softmax
        val wOut = wOutT
        val lg = logits
        for (c in 0 until outD) {
            var s0 = bOut[c]
            var s1 = 0f
            var s2 = 0f
            var s3 = 0f
            val base = c * h
            var k = 0
            while (k < h4) {
                val i0 = base + k
                s0 += hArr[k] * wOut[i0]
                s1 += hArr[k + 1] * wOut[i0 + 1]
                s2 += hArr[k + 2] * wOut[i0 + 2]
                s3 += hArr[k + 3] * wOut[i0 + 3]
                k += 4
            }
            while (k < h) {
                s0 += hArr[k] * wOut[base + k]
                k++
            }
            lg[c] = (s0 + s1) + (s2 + s3)
        }

        for (b in 0 until bands) {
            val o = b * stems
            var mx = lg[o]
            if (lg[o + 1] > mx) mx = lg[o + 1]
            if (lg[o + 2] > mx) mx = lg[o + 2]
            if (lg[o + 3] > mx) mx = lg[o + 3]
            val e0 = exp((lg[o] - mx).toDouble()).toFloat()
            val e1 = exp((lg[o + 1] - mx).toDouble()).toFloat()
            val e2 = exp((lg[o + 2] - mx).toDouble()).toFloat()
            val e3 = exp((lg[o + 3] - mx).toDouble()).toFloat()
            val inv = 1f / (e0 + e1 + e2 + e3 + 1e-12f)
            outMasks[o] = e0 * inv
            outMasks[o + 1] = e1 * inv
            outMasks[o + 2] = e2 * inv
            outMasks[o + 3] = e3 * inv
        }
    }

    private fun sigmoid(x: Float): Float {
        return if (x >= 0f) {
            (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()
        } else {
            val ex = exp(x.toDouble())
            (ex / (1.0 + ex)).toFloat()
        }
    }

    companion object {
        /** Minimal pure-Kotlin RFC 4648 Base64 decoder (works identically on Android & JVM without android.util.Base64). */
        internal fun decodeBase64(b64: String): ByteArray {
            val len = b64.length
            var pad = 0
            if (len >= 1 && b64[len - 1] == '=') pad++
            if (len >= 2 && b64[len - 2] == '=') pad++
            val outLen = (len * 3) / 4 - pad
            val out = ByteArray(outLen)
            var outIdx = 0
            var i = 0
            while (i + 3 < len) {
                val c0 = b64Val(b64[i])
                val c1 = b64Val(b64[i + 1])
                val c2 = b64Val(b64[i + 2])
                val c3 = b64Val(b64[i + 3])
                val triple = (c0 shl 18) or (c1 shl 12) or (c2 shl 6) or c3
                if (outIdx < outLen) out[outIdx++] = ((triple ushr 16) and 0xFF).toByte()
                if (outIdx < outLen) out[outIdx++] = ((triple ushr 8) and 0xFF).toByte()
                if (outIdx < outLen) out[outIdx++] = (triple and 0xFF).toByte()
                i += 4
            }
            return out
        }

        private fun b64Val(c: Char): Int = when (c) {
            in 'A'..'Z' -> c.code - 'A'.code
            in 'a'..'z' -> c.code - 'a'.code + 26
            in '0'..'9' -> c.code - '0'.code + 52
            '+' -> 62
            '/' -> 63
            else -> 0
        }
    }
}
