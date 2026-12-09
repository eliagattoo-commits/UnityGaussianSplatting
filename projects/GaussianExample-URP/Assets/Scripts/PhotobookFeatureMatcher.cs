using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Thread-safe pure C# local image recognition engine using a multi-scale
/// FAST-9 + intensity-centroid oriented BRIEF (rBRIEF) + 4-point RANSAC
/// planar homography pipeline. Designed for standalone Meta Quest 3 recognition
/// of unmodified printed photographs in real time with zero external SDKs.
/// </summary>
public class PhotobookFeatureMatcher
{
    public struct DetectionResult
    {
        public int memoryIndex;
        /// <summary>
        /// Projected quad corners in Unity bottom-left UV space [0..1]:
        /// [0] = bottom-left, [1] = bottom-right, [2] = top-right, [3] = top-left.
        /// </summary>
        public Vector2[] cornersUV;
        public float physicalWidthMeters;
        public float aspectRatio;
        public int inlierCount;
        public float confidence;
    }

    private struct Keypoint
    {
        public float normX;
        public float normY;
        public ulong d0;
        public ulong d1;
        public ulong d2;
        public ulong d3;
        public float score;
    }

    private class ReferenceTarget
    {
        public int memoryIndex;
        public float physicalWidthMeters;
        public float aspectRatio;
        public Keypoint[] keypoints;
    }

    private const int PatchRadius = 15;
    private const int CentroidRadius = 9;
    private const int FastThreshold = 20;
    private const int MaxHammingDistance = 68;
    private const float LoweRatio = 0.78f;
    private const int MinCandidateMatches = 10;
    private const int MinInliers = 12;
    private const float InlierThresholdNorm = 0.024f; // ~11 px on a 480px wide frame
    private const int RansacIterations = 180;

    private static readonly int[] CircleDx = { 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1 };
    private static readonly int[] CircleDy = { -3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3 };

    private static readonly sbyte[] BriefAx;
    private static readonly sbyte[] BriefAy;
    private static readonly sbyte[] BriefBx;
    private static readonly sbyte[] BriefBy;

    private readonly object referencesLock = new();
    private readonly List<ReferenceTarget> references = new();

    static PhotobookFeatureMatcher()
    {
        // Deterministic ORB-style Gaussian pair pattern within PatchRadius - 2
        BriefAx = new sbyte[256];
        BriefAy = new sbyte[256];
        BriefBx = new sbyte[256];
        BriefBy = new sbyte[256];

        System.Random rng = new System.Random(133742);
        const float sigma = 5.0f;
        const int maxCoord = PatchRadius - 2;

        for (int i = 0; i < 256; i++)
        {
            BriefAx[i] = SampleClampedGaussian(rng, sigma, maxCoord);
            BriefAy[i] = SampleClampedGaussian(rng, sigma, maxCoord);
            BriefBx[i] = SampleClampedGaussian(rng, sigma, maxCoord);
            BriefBy[i] = SampleClampedGaussian(rng, sigma, maxCoord);

            if (BriefAx[i] == BriefBx[i] && BriefAy[i] == BriefBy[i])
                BriefBx[i] = (sbyte)Mathf.Clamp(BriefBx[i] + 2, -maxCoord, maxCoord);
        }
    }

    public int ReferenceCount
    {
        get
        {
            lock (referencesLock)
                return references.Count;
        }
    }

    public void ClearReferences()
    {
        lock (referencesLock)
            references.Clear();
    }

    /// <summary>
    /// Registers a reference image whose grayscale buffer is ordered bottom-up
    /// matching Unity Texture2D.GetPixels32() layout (y = 0 is bottom row).
    /// </summary>
    public bool RegisterReference(
        int memoryIndex,
        byte[] grayBottomUp,
        int width,
        int height,
        float physicalWidthMeters)
    {
        if (grayBottomUp == null || width < 64 || height < 64 || grayBottomUp.Length < width * height)
            return false;

        float[] scales = { 1.0f, 0.72f, 0.52f };
        Keypoint[] kps = ExtractMultiScaleKeypoints(grayBottomUp, width, height, scales, 360);
        if (kps.Length < MinInliers)
            return false;

        ReferenceTarget target = new ReferenceTarget
        {
            memoryIndex = memoryIndex,
            physicalWidthMeters = physicalWidthMeters > 0.01f ? physicalWidthMeters : 0.18f,
            aspectRatio = (float)width / height,
            keypoints = kps
        };

        lock (referencesLock)
        {
            for (int i = references.Count - 1; i >= 0; i--)
            {
                if (references[i].memoryIndex == memoryIndex)
                    references.RemoveAt(i);
            }
            references.Add(target);
        }

        return true;
    }

    /// <summary>
    /// Matches a camera grayscale frame (bottom-up layout matching WebCamTexture.GetPixels32)
    /// against all registered reference photographs. Safe to invoke on a background thread.
    /// </summary>
    public List<DetectionResult> MatchFrame(byte[] grayBottomUp, int width, int height)
    {
        List<DetectionResult> results = new List<DetectionResult>();
        if (grayBottomUp == null || width < 64 || height < 64 || grayBottomUp.Length < width * height)
            return results;

        ReferenceTarget[] snapshot;
        lock (referencesLock)
        {
            if (references.Count == 0)
                return results;
            snapshot = references.ToArray();
        }

        float[] scales = { 1.0f, 0.72f, 0.52f };
        Keypoint[] frameKps = ExtractMultiScaleKeypoints(grayBottomUp, width, height, scales, 280);
        if (frameKps.Length < MinInliers)
            return results;

        for (int r = 0; r < snapshot.Length; r++)
        {
            if (TryMatchTarget(snapshot[r], frameKps, out DetectionResult detection))
                results.Add(detection);
        }

        // Sort strongest first and suppress overlapping duplicates on the same photo region
        results.Sort((a, b) => b.inlierCount.CompareTo(a.inlierCount));
        for (int i = results.Count - 1; i >= 1; i--)
        {
            Vector2 ci = QuadCenter(results[i].cornersUV);
            for (int j = 0; j < i; j++)
            {
                Vector2 cj = QuadCenter(results[j].cornersUV);
                if (Vector2.Distance(ci, cj) < 0.08f)
                {
                    results.RemoveAt(i);
                    break;
                }
            }
        }

        return results;
    }

    private static bool TryMatchTarget(
        ReferenceTarget target,
        Keypoint[] frameKps,
        out DetectionResult detection)
    {
        detection = default;
        Keypoint[] refKps = target.keypoints;
        if (refKps == null || refKps.Length < MinInliers)
            return false;

        List<(int refIdx, int frmIdx)> matches = new List<(int, int)>(64);

        for (int i = 0; i < refKps.Length; i++)
        {
            Keypoint rk = refKps[i];
            int bestDist = int.MaxValue;
            int secondDist = int.MaxValue;
            int bestIdx = -1;

            for (int j = 0; j < frameKps.Length; j++)
            {
                Keypoint fk = frameKps[j];
                int dist = HammingDistance(rk, fk);
                if (dist < bestDist)
                {
                    secondDist = bestDist;
                    bestDist = dist;
                    bestIdx = j;
                }
                else if (dist < secondDist)
                {
                    secondDist = dist;
                }
            }

            if (bestIdx >= 0 &&
                bestDist <= MaxHammingDistance &&
                bestDist < LoweRatio * secondDist)
            {
                matches.Add((i, bestIdx));
            }
        }

        if (matches.Count < MinCandidateMatches)
            return false;

        int nMatches = matches.Count;
        float[] srcX = new float[nMatches];
        float[] srcY = new float[nMatches];
        float[] dstX = new float[nMatches];
        float[] dstY = new float[nMatches];
        for (int i = 0; i < nMatches; i++)
        {
            Keypoint rk = refKps[matches[i].refIdx];
            Keypoint fk = frameKps[matches[i].frmIdx];
            srcX[i] = rk.normX;
            srcY[i] = rk.normY;
            dstX[i] = fk.normX;
            dstY[i] = fk.normY;
        }

        double[] bestH = new double[9];
        bool[] bestInlierMask = new bool[nMatches];
        bool[] currentMask = new bool[nMatches];
        int bestInliers = 0;

        System.Random rng = new System.Random(7919 + target.memoryIndex);
        double[] sampleH = new double[9];
        double[] px = new double[4];
        double[] py = new double[4];
        double[] qx = new double[4];
        double[] qy = new double[4];

        for (int iter = 0; iter < RansacIterations; iter++)
        {
            int i0 = rng.Next(nMatches);
            int i1 = rng.Next(nMatches);
            int i2 = rng.Next(nMatches);
            int i3 = rng.Next(nMatches);
            if (i0 == i1 || i0 == i2 || i0 == i3 || i1 == i2 || i1 == i3 || i2 == i3)
                continue;

            px[0] = srcX[i0]; py[0] = srcY[i0]; qx[0] = dstX[i0]; qy[0] = dstY[i0];
            px[1] = srcX[i1]; py[1] = srcY[i1]; qx[1] = dstX[i1]; qy[1] = dstY[i1];
            px[2] = srcX[i2]; py[2] = srcY[i2]; qx[2] = dstX[i2]; qy[2] = dstY[i2];
            px[3] = srcX[i3]; py[3] = srcY[i3]; qx[3] = dstX[i3]; qy[3] = dstY[i3];

            if (!SolveHomography4Point(px, py, qx, qy, sampleH))
                continue;

            if (!IsValidPhotoHomography(sampleH))
                continue;

            int inliers = EvaluateHomography(sampleH, srcX, srcY, dstX, dstY, nMatches, currentMask);
            if (inliers > bestInliers)
            {
                bestInliers = inliers;
                Array.Copy(sampleH, bestH, 9);
                Array.Copy(currentMask, bestInlierMask, nMatches);
            }
        }

        if (bestInliers < MinInliers)
            return false;

        // Refine homography with least squares over all inliers
        double[] refinedH = new double[9];
        if (RefineHomographyLeastSquares(srcX, srcY, dstX, dstY, bestInlierMask, nMatches, refinedH) &&
            IsValidPhotoHomography(refinedH))
        {
            int refinedInliers = EvaluateHomography(refinedH, srcX, srcY, dstX, dstY, nMatches, currentMask);
            if (refinedInliers >= bestInliers)
            {
                bestInliers = refinedInliers;
                Array.Copy(refinedH, bestH, 9);
            }
        }

        Vector2[] corners = new Vector2[4];
        corners[0] = ProjectPoint(bestH, 0.0, 0.0);
        corners[1] = ProjectPoint(bestH, 1.0, 0.0);
        corners[2] = ProjectPoint(bestH, 1.0, 1.0);
        corners[3] = ProjectPoint(bestH, 0.0, 1.0);

        if (!IsConvexValidQuad(corners))
            return false;

        detection = new DetectionResult
        {
            memoryIndex = target.memoryIndex,
            cornersUV = corners,
            physicalWidthMeters = target.physicalWidthMeters,
            aspectRatio = target.aspectRatio,
            inlierCount = bestInliers,
            confidence = Mathf.Clamp01((float)bestInliers / Mathf.Max(24f, nMatches * 0.5f))
        };
        return true;
    }

    private static Keypoint[] ExtractMultiScaleKeypoints(
        byte[] gray,
        int width,
        int height,
        float[] scales,
        int maxTotalKeypoints)
    {
        List<Keypoint> all = new List<Keypoint>(maxTotalKeypoints);

        for (int s = 0; s < scales.Length; s++)
        {
            byte[] levelGray;
            int lw;
            int lh;

            if (Mathf.Approximately(scales[s], 1.0f))
            {
                levelGray = gray;
                lw = width;
                lh = height;
            }
            else
            {
                lw = Mathf.Max(48, Mathf.RoundToInt(width * scales[s]));
                lh = Mathf.Max(48, Mathf.RoundToInt(height * scales[s]));
                levelGray = DownsampleGrayscale(gray, width, height, lw, lh);
            }

            byte[] smoothed = BoxBlur3x3(levelGray, lw, lh);
            ExtractSingleScaleKeypoints(levelGray, smoothed, lw, lh, all);
        }

        all.Sort((a, b) => b.score.CompareTo(a.score));
        if (all.Count > maxTotalKeypoints)
            all.RemoveRange(maxTotalKeypoints, all.Count - maxTotalKeypoints);

        return all.ToArray();
    }

    private static void ExtractSingleScaleKeypoints(
        byte[] gray,
        byte[] smoothed,
        int w,
        int h,
        List<Keypoint> output)
    {
        int margin = PatchRadius + 2;
        if (w <= margin * 2 + 2 || h <= margin * 2 + 2)
            return;

        float[] scores = new float[w * h];

        for (int y = margin; y < h - margin; y++)
        {
            int row = y * w;
            for (int x = margin; x < w - margin; x++)
            {
                int center = gray[row + x];

                // Quick 4-point compass rejection (N, E, S, W on radius 3)
                int hi = center + FastThreshold;
                int lo = center - FastThreshold;

                int n = gray[(y - 3) * w + x];
                int s = gray[(y + 3) * w + x];
                int e = gray[row + (x + 3)];
                int we = gray[row + (x - 3)];

                int brightCompass = (n > hi ? 1 : 0) + (s > hi ? 1 : 0) + (e > hi ? 1 : 0) + (we > hi ? 1 : 0);
                int darkCompass = (n < lo ? 1 : 0) + (s < lo ? 1 : 0) + (e < lo ? 1 : 0) + (we < lo ? 1 : 0);
                if (brightCompass < 3 && darkCompass < 3)
                    continue;

                if (IsFast9Corner(gray, w, x, y, center, hi, lo, out float cornerScore))
                    scores[row + x] = cornerScore;
            }
        }

        // 3x3 non-maximum suppression + orientation + rBRIEF
        float invW = 1.0f / w;
        float invH = 1.0f / h;

        for (int y = margin; y < h - margin; y++)
        {
            int row = y * w;
            for (int x = margin; x < w - margin; x++)
            {
                float sc = scores[row + x];
                if (sc <= 0f)
                    continue;

                if (sc < scores[row - w + x - 1] || sc < scores[row - w + x] || sc < scores[row - w + x + 1] ||
                    sc < scores[row + x - 1] || sc <= scores[row + x + 1] ||
                    sc < scores[row + w + x - 1] || sc < scores[row + w + x] || sc < scores[row + w + x + 1])
                {
                    continue;
                }

                float angle = ComputeOrientation(smoothed, w, x, y);
                ComputeRotatedBrief(smoothed, w, x, y, angle, out ulong d0, out ulong d1, out ulong d2, out ulong d3);

                output.Add(new Keypoint
                {
                    normX = (x + 0.5f) * invW,
                    normY = (y + 0.5f) * invH,
                    d0 = d0,
                    d1 = d1,
                    d2 = d2,
                    d3 = d3,
                    score = sc
                });
            }
        }
    }

    private static bool IsFast9Corner(
        byte[] gray,
        int w,
        int x,
        int y,
        int center,
        int hi,
        int lo,
        out float score)
    {
        score = 0f;
        int brightRun = 0;
        int darkRun = 0;
        int maxBrightRun = 0;
        int maxDarkRun = 0;
        int diffSum = 0;

        // Walk twice around the 16-pixel ring (first 24 steps covers wrap-around runs of 9)
        for (int k = 0; k < 24; k++)
        {
            int idx = k & 15;
            int px = x + CircleDx[idx];
            int py = y + CircleDy[idx];
            int val = gray[py * w + px];

            if (val > hi)
            {
                brightRun++;
                darkRun = 0;
                if (brightRun > maxBrightRun) maxBrightRun = brightRun;
            }
            else if (val < lo)
            {
                darkRun++;
                brightRun = 0;
                if (darkRun > maxDarkRun) maxDarkRun = darkRun;
            }
            else
            {
                brightRun = 0;
                darkRun = 0;
            }

            if (k < 16)
                diffSum += Math.Abs(val - center);
        }

        if (maxBrightRun < 9 && maxDarkRun < 9)
            return false;

        score = diffSum;
        return true;
    }

    private static float ComputeOrientation(byte[] gray, int w, int cx, int cy)
    {
        long m10 = 0;
        long m01 = 0;

        for (int dy = -CentroidRadius; dy <= CentroidRadius; dy++)
        {
            int row = (cy + dy) * w;
            int maxDx = CentroidRadius;
            for (int dx = -maxDx; dx <= maxDx; dx++)
            {
                if (dx * dx + dy * dy > CentroidRadius * CentroidRadius)
                    continue;
                int intensity = gray[row + (cx + dx)];
                m10 += dx * intensity;
                m01 += dy * intensity;
            }
        }

        if (m10 == 0 && m01 == 0)
            return 0f;

        return Mathf.Atan2(m01, m10);
    }

    private static void ComputeRotatedBrief(
        byte[] smoothed,
        int w,
        int cx,
        int cy,
        float angle,
        out ulong d0,
        out ulong d1,
        out ulong d2,
        out ulong d3)
    {
        float cosA = Mathf.Cos(angle);
        float sinA = Mathf.Sin(angle);

        d0 = 0UL;
        d1 = 0UL;
        d2 = 0UL;
        d3 = 0UL;

        for (int i = 0; i < 256; i++)
        {
            int ax = Mathf.RoundToInt(BriefAx[i] * cosA - BriefAy[i] * sinA);
            int ay = Mathf.RoundToInt(BriefAx[i] * sinA + BriefAy[i] * cosA);
            int bx = Mathf.RoundToInt(BriefBx[i] * cosA - BriefBy[i] * sinA);
            int by = Mathf.RoundToInt(BriefBx[i] * sinA + BriefBy[i] * cosA);

            byte va = smoothed[(cy + ay) * w + (cx + ax)];
            byte vb = smoothed[(cy + by) * w + (cx + bx)];

            if (va < vb)
            {
                int word = i >> 6;
                int bit = i & 63;
                ulong mask = 1UL << bit;
                switch (word)
                {
                    case 0: d0 |= mask; break;
                    case 1: d1 |= mask; break;
                    case 2: d2 |= mask; break;
                    default: d3 |= mask; break;
                }
            }
        }
    }

    private static int HammingDistance(in Keypoint a, in Keypoint b)
    {
        return PopCount64(a.d0 ^ b.d0) +
               PopCount64(a.d1 ^ b.d1) +
               PopCount64(a.d2 ^ b.d2) +
               PopCount64(a.d3 ^ b.d3);
    }

    private static int PopCount64(ulong x)
    {
        x -= (x >> 1) & 0x5555555555555555UL;
        x = (x & 0x3333333333333333UL) + ((x >> 2) & 0x3333333333333333UL);
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FUL;
        return (int)((x * 0x0101010101010101UL) >> 56);
    }

    private static byte[] DownsampleGrayscale(byte[] src, int sw, int sh, int dw, int dh)
    {
        byte[] dst = new byte[dw * dh];
        float xRatio = (float)sw / dw;
        float yRatio = (float)sh / dh;

        for (int y = 0; y < dh; y++)
        {
            float syf = (y + 0.5f) * yRatio - 0.5f;
            int y0 = Mathf.Clamp((int)syf, 0, sh - 1);
            int y1 = Mathf.Min(y0 + 1, sh - 1);
            float fy = Mathf.Clamp01(syf - y0);

            int dstRow = y * dw;
            int srcRow0 = y0 * sw;
            int srcRow1 = y1 * sw;

            for (int x = 0; x < dw; x++)
            {
                float sxf = (x + 0.5f) * xRatio - 0.5f;
                int x0 = Mathf.Clamp((int)sxf, 0, sw - 1);
                int x1 = Mathf.Min(x0 + 1, sw - 1);
                float fx = Mathf.Clamp01(sxf - x0);

                float v00 = src[srcRow0 + x0];
                float v10 = src[srcRow0 + x1];
                float v01 = src[srcRow1 + x0];
                float v11 = src[srcRow1 + x1];

                float top = v00 + (v10 - v00) * fx;
                float bot = v01 + (v11 - v01) * fx;
                dst[dstRow + x] = (byte)Mathf.RoundToInt(top + (bot - top) * fy);
            }
        }

        return dst;
    }

    private static byte[] BoxBlur3x3(byte[] src, int w, int h)
    {
        byte[] dst = new byte[w * h];
        Array.Copy(src, dst, dst.Length);

        for (int y = 1; y < h - 1; y++)
        {
            int row = y * w;
            for (int x = 1; x < w - 1; x++)
            {
                int sum =
                    src[row - w + x - 1] + (src[row - w + x] << 1) + src[row - w + x + 1] +
                    (src[row + x - 1] << 1) + (src[row + x] << 2) + (src[row + x + 1] << 1) +
                    src[row + w + x - 1] + (src[row + w + x] << 1) + src[row + w + x + 1];
                dst[row + x] = (byte)(sum >> 4);
            }
        }

        return dst;
    }

    private static int EvaluateHomography(
        double[] H,
        float[] srcX,
        float[] srcY,
        float[] dstX,
        float[] dstY,
        int count,
        bool[] inlierMask)
    {
        const float threshSq = InlierThresholdNorm * InlierThresholdNorm;
        int inliers = 0;

        for (int i = 0; i < count; i++)
        {
            double x = srcX[i];
            double y = srcY[i];
            double w = H[6] * x + H[7] * y + H[8];
            if (Math.Abs(w) < 1e-6)
            {
                inlierMask[i] = false;
                continue;
            }

            double invW = 1.0 / w;
            float px = (float)((H[0] * x + H[1] * y + H[2]) * invW);
            float py = (float)((H[3] * x + H[4] * y + H[5]) * invW);

            float dx = px - dstX[i];
            float dy = py - dstY[i];
            if (dx * dx + dy * dy <= threshSq)
            {
                inlierMask[i] = true;
                inliers++;
            }
            else
            {
                inlierMask[i] = false;
            }
        }

        return inliers;
    }

    private static bool SolveHomography4Point(
        double[] x,
        double[] y,
        double[] u,
        double[] v,
        double[] H)
    {
        double[,] A = new double[8, 9];
        for (int i = 0; i < 4; i++)
        {
            int r0 = i * 2;
            int r1 = r0 + 1;

            A[r0, 0] = x[i];
            A[r0, 1] = y[i];
            A[r0, 2] = 1.0;
            A[r0, 6] = -u[i] * x[i];
            A[r0, 7] = -u[i] * y[i];
            A[r0, 8] = u[i];

            A[r1, 3] = x[i];
            A[r1, 4] = y[i];
            A[r1, 5] = 1.0;
            A[r1, 6] = -v[i] * x[i];
            A[r1, 7] = -v[i] * y[i];
            A[r1, 8] = v[i];
        }

        double[] sol = new double[8];
        if (!SolveLinearSystem8x8(A, sol))
            return false;

        for (int i = 0; i < 8; i++)
            H[i] = sol[i];
        H[8] = 1.0;
        return true;
    }

    private static bool RefineHomographyLeastSquares(
        float[] srcX,
        float[] srcY,
        float[] dstX,
        float[] dstY,
        bool[] inlierMask,
        int count,
        double[] H)
    {
        // Solve normal equations (J^T J) h = J^T b for 8 parameters with h8 = 1
        double[,] normal = new double[8, 9];
        double[] row0 = new double[9];
        double[] row1 = new double[9];
        int used = 0;

        for (int i = 0; i < count; i++)
        {
            if (!inlierMask[i])
                continue;

            used++;
            double x = srcX[i];
            double y = srcY[i];
            double u = dstX[i];
            double v = dstY[i];

            row0[0] = x; row0[1] = y; row0[2] = 1.0;
            row0[3] = 0.0; row0[4] = 0.0; row0[5] = 0.0;
            row0[6] = -u * x; row0[7] = -u * y; row0[8] = u;

            row1[0] = 0.0; row1[1] = 0.0; row1[2] = 0.0;
            row1[3] = x; row1[4] = y; row1[5] = 1.0;
            row1[6] = -v * x; row1[7] = -v * y; row1[8] = v;

            for (int r = 0; r < 8; r++)
            {
                for (int c = 0; c < 9; c++)
                    normal[r, c] += row0[r] * row0[c] + row1[r] * row1[c];
            }
        }

        if (used < 4)
            return false;

        double[] sol = new double[8];
        if (!SolveLinearSystem8x8(normal, sol))
            return false;

        for (int i = 0; i < 8; i++)
            H[i] = sol[i];
        H[8] = 1.0;
        return true;
    }

    private static bool SolveLinearSystem8x8(double[,] M, double[] sol)
    {
        for (int col = 0; col < 8; col++)
        {
            int pivot = col;
            double maxAbs = Math.Abs(M[col, col]);
            for (int r = col + 1; r < 8; r++)
            {
                double val = Math.Abs(M[r, col]);
                if (val > maxAbs)
                {
                    maxAbs = val;
                    pivot = r;
                }
            }

            if (maxAbs < 1e-10)
                return false;

            if (pivot != col)
            {
                for (int c = col; c < 9; c++)
                {
                    double tmp = M[col, c];
                    M[col, c] = M[pivot, c];
                    M[pivot, c] = tmp;
                }
            }

            double invPivot = 1.0 / M[col, col];
            for (int c = col; c < 9; c++)
                M[col, c] *= invPivot;

            for (int r = 0; r < 8; r++)
            {
                if (r == col)
                    continue;
                double factor = M[r, col];
                if (Math.Abs(factor) < 1e-12)
                    continue;
                for (int c = col; c < 9; c++)
                    M[r, c] -= factor * M[col, c];
            }
        }

        for (int i = 0; i < 8; i++)
            sol[i] = M[i, 8];
        return true;
    }

    private static bool IsValidPhotoHomography(double[] H)
    {
        double det = H[0] * (H[4] * H[8] - H[5] * H[7]) -
                     H[1] * (H[3] * H[8] - H[5] * H[6]) +
                     H[2] * (H[3] * H[7] - H[4] * H[6]);
        if (Math.Abs(det) < 1e-6)
            return false;

        Vector2 c0 = ProjectPoint(H, 0.0, 0.0);
        Vector2 c1 = ProjectPoint(H, 1.0, 0.0);
        Vector2 c2 = ProjectPoint(H, 1.0, 1.0);
        Vector2 c3 = ProjectPoint(H, 0.0, 1.0);
        return IsConvexValidQuad(c0, c1, c2, c3);
    }

    private static bool IsConvexValidQuad(Vector2[] q)
    {
        return q != null && q.Length == 4 && IsConvexValidQuad(q[0], q[1], q[2], q[3]);
    }

    private static bool IsConvexValidQuad(Vector2 c0, Vector2 c1, Vector2 c2, Vector2 c3)
    {
        // Reject wildly out-of-frame degenerate homographies
        if (!IsFiniteInBounds(c0) || !IsFiniteInBounds(c1) || !IsFiniteInBounds(c2) || !IsFiniteInBounds(c3))
            return false;

        float cross0 = Cross2D(c1 - c0, c2 - c1);
        float cross1 = Cross2D(c2 - c1, c3 - c2);
        float cross2 = Cross2D(c3 - c2, c0 - c3);
        float cross3 = Cross2D(c0 - c3, c1 - c0);

        // Enforce strictly positive counter-clockwise winding in bottom-up UV space (no mirrors/twists)
        if (cross0 <= 1e-4f || cross1 <= 1e-4f || cross2 <= 1e-4f || cross3 <= 1e-4f)
            return false;

        float area = 0.5f * Mathf.Abs(
            (c0.x * c1.y - c1.x * c0.y) +
            (c1.x * c2.y - c2.x * c1.y) +
            (c2.x * c3.y - c3.x * c2.y) +
            (c3.x * c0.y - c0.x * c3.y));

        if (area < 0.008f || area > 0.85f)
            return false;

        float wBottom = Vector2.Distance(c0, c1);
        float wTop = Vector2.Distance(c3, c2);
        float hLeft = Vector2.Distance(c0, c3);
        float hRight = Vector2.Distance(c1, c2);

        if (wBottom < 0.05f || wTop < 0.05f || hLeft < 0.05f || hRight < 0.05f)
            return false;

        float wRatio = Mathf.Max(wBottom, wTop) / Mathf.Min(wBottom, wTop);
        float hRatio = Mathf.Max(hLeft, hRight) / Mathf.Min(hLeft, hRight);
        return wRatio < 3.0f && hRatio < 3.0f;
    }

    private static Vector2 ProjectPoint(double[] H, double x, double y)
    {
        double w = H[6] * x + H[7] * y + H[8];
        if (Math.Abs(w) < 1e-6)
            return new Vector2(float.NaN, float.NaN);

        return new Vector2(
            (float)((H[0] * x + H[1] * y + H[2]) / w),
            (float)((H[3] * x + H[4] * y + H[5]) / w));
    }

    private static bool IsFiniteInBounds(Vector2 p)
    {
        return !float.IsNaN(p.x) && !float.IsInfinity(p.x) &&
               !float.IsNaN(p.y) && !float.IsInfinity(p.y) &&
               p.x >= -0.35f && p.x <= 1.35f &&
               p.y >= -0.35f && p.y <= 1.35f;
    }

    private static float Cross2D(Vector2 a, Vector2 b) => a.x * b.y - a.y * b.x;

    private static Vector2 QuadCenter(Vector2[] q)
    {
        if (q == null || q.Length < 4) return Vector2.zero;
        return (q[0] + q[1] + q[2] + q[3]) * 0.25f;
    }

    private static sbyte SampleClampedGaussian(System.Random rng, float sigma, int maxAbs)
    {
        // Box-Muller sample
        double u1 = Math.Max(1e-6, 1.0 - rng.NextDouble());
        double u2 = 1.0 - rng.NextDouble();
        double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        int v = Mathf.RoundToInt((float)(z * sigma));
        return (sbyte)Mathf.Clamp(v, -maxAbs, maxAbs);
    }
}
